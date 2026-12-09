"""Stress-test the frozen planar estimator and replay development camera frames."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import torch


RIDGE = np.diag([.00003,.003,.001])
K = np.array([[128.,0,127.5],[0,128.,71.5],[0,0,1.]])


def rotation(yaw, pitch=0, roll=0):
    y,p,r = np.radians([yaw,pitch,roll]); cy,cp,cr = np.cos([y,p,r]); sy,sp,sr = np.sin([y,p,r])
    return np.array([[cy,0,-sy],[0,1,0],[sy,0,cy]]) @ np.array([[1,0,0],[0,cp,-sp],[0,sp,cp]]) @ np.array([[cr,-sr,0],[sr,cr,0],[0,0,1]])


def fit(values, weights, ridge=1.):
    x,_,s,a,r = values[:,:5].T.astype(float)
    A = np.c_[a,r*x,r]
    w = weights.copy()
    for _ in range(3):
        gram = A.T @ (w[:,None]*A) + ridge*RIDGE
        k,C,D = np.linalg.solve(gram,A.T@(w*s))
        sv = np.linalg.svd(np.sqrt(w)[:,None]*A,compute_uv=False)
        w = weights * (.0035/np.maximum(abs(s-A@[k,C,D]),.0035))
    angle = np.degrees(np.arctan2(k-D,1+C)-np.arctan(k))
    rank = int(np.sum(sv>1e-7*sv[0]))
    return dict(angle=float(angle), rank=rank, cond=float(sv[0]/sv[-1]) if rank==3 else None,
                singular_values=sv.tolist(), reg_cond=float(np.linalg.cond(gram)),
                constraint_error=float(abs((1+C)**2+(k-D)**2-(1+k*k))))


def rays_rotation(a,b):
    a,b = np.c_[a,np.ones(len(a))],np.c_[b,np.ones(len(b))]
    a,b = a/np.linalg.norm(a,axis=1)[:,None],b/np.linalg.norm(b,axis=1)[:,None]
    u,_,v = np.linalg.svd(b.T@a)
    R = u @ np.diag([1,1,np.linalg.det(u@v)]) @ v
    return float(np.degrees(np.arctan2(R[2,0],R[2,2])))


def essential(a,b):
    if len(a)<8:
        return np.nan
    E,mask = cv2.findEssentialMat(a,b,K,method=cv2.RANSAC,prob=.999,threshold=1.)
    if E is None:
        return np.nan
    candidates = [cv2.recoverPose(e,a,b,K,mask=mask.copy()) for e in E.reshape(-1,3,3)]
    count,R,*_ = max(candidates,key=lambda x:x[0])
    return float(np.degrees(np.arctan2(R[2,0],R[2,2]))) if count>=8 else np.nan


def synth(net, original):
    rng = np.random.default_rng(1337)
    cases = {
        'forward_turn':(1.25,.08,0.,-.24,0.,0.,0.), 'low_forward_turn':(1.25,.08,0.,-.001,0.,0.,0.),
        'pure_yaw':(1.25,0.,0.,0.,0.,0.,0.), 'pure_lateral':(0.,.17,0.,0.,0.,0.,0.),
        'stationary':(0.,0.,0.,0.,0.,0.,0.), 'pitch_2deg':(1.25,.08,0.,-.24,2.,0.,0.),
        'roll_2deg':(1.25,.08,0.,-.24,0.,2.,0.), 'vertical_5cm':(1.25,.08,.05,-.24,0.,0.,0.),
        'outlier_20pct':(1.25,.08,0.,-.24,0.,0.,.2),
    }
    details = {}
    checked = 0
    for name,(angle,tx,ty,tz,pitch,roll,fraction) in cases.items():
        for noise in (0.,.25,1.):
            collected = []
            for trial in range(40):
                yaw = -angle if trial%2 else angle
                xy = np.c_[rng.uniform(-.65,.65,120),rng.choice([-1,1],120)*rng.uniform(.08,.45,120)]
                P = np.c_[xy,np.ones(120)]*rng.uniform(2,15,(120,1))
                Q = P@rotation(yaw,pitch,roll).T + [tx,ty,tz]
                p,q = xy+rng.normal(0,noise/128,xy.shape),Q[:,:2]/Q[:,2,None]+rng.normal(0,noise/128,xy.shape)
                n = round(len(q)*fraction)
                if n:
                    q[:n] += rng.normal(0,.045,(n,2))
                ratio=q[:,1]/p[:,1]
                rows=np.c_[p,q[:,0]-ratio*p[:,0],1-ratio,ratio,np.zeros((120,3)),q[:,0]-p[:,0],np.ones(120)]
                with torch.inference_mode():
                    raw=torch.tensor(rows,dtype=torch.float32)
                    weight=net.weights(raw)[0].numpy()
                    pred=float(net(raw))
                    original_value=float(original(raw,torch.ones(120)))
                plain=fit(rows,np.ones(120)); learned=fit(rows,weight)
                assert abs(np.clip(plain['angle'],-np.degrees(.14),np.degrees(.14))-original_value)<.001
                if noise==0 and pitch==roll==ty==fraction==0:
                    assert plain['rank']==(3 if tz else 2)
                    if name=='pure_yaw': assert abs(rays_rotation(p,q)-yaw)<1e-9
                checked+=1
                collected.append(dict(uniform_absolute=abs(original_value-yaw),learned_residual_absolute=abs(pred-yaw),
                    rotation_only_absolute=abs(rays_rotation(p,q)-yaw), rank=plain['rank'], weighted_cond=learned['cond'],
                    regularized_cond=learned['reg_cond'], constraint_error=learned['constraint_error'],
                    ridge_errors={str(k):abs(np.clip(fit(rows,weight,ridge=k)['angle'],-np.degrees(.14),np.degrees(.14))-yaw)
                                  for k in (.1,1.,10.)},
                    normalized_weight_error=abs(np.clip(fit(rows,weight/weight.mean())['angle'],-np.degrees(.14),np.degrees(.14))-yaw),
                    projected_clipped=abs(learned['angle'])>=np.degrees(.14),
                    outlier_minus_inlier_weight=float(weight[:n].mean()-weight[n:].mean()) if n else None))
            means = {k:float(np.mean([r[k] for r in collected])) for k in ('uniform_absolute','learned_residual_absolute',
                    'rotation_only_absolute','regularized_cond','constraint_error','normalized_weight_error')}
            cond=[r['weighted_cond'] for r in collected if r['weighted_cond'] is not None]
            means.update(n=len(collected), answered=len(collected), rank_counts={k:sum(r['rank']==k for r in collected) for k in (1,2,3)},
                         weighted_cond_median=float(np.median(cond)) if cond else None,
                         clipped=int(sum(r['projected_clipped'] for r in collected)),
                         ridge_errors={k:float(np.mean([r['ridge_errors'][k] for r in collected])) for k in ('0.1','1.0','10.0')},
                         outlier_minus_inlier_weight=float(np.mean([r['outlier_minus_inlier_weight'] for r in collected])) if n else None)
            details[f'{name}:{noise:g}']=means
    assert checked==1080
    return details


@torch.inference_mode()
def development(root,fast,net):
    from benchmark import load, metrics
    from fast_rnd import fast_stream, score_pool
    from neural_benchmark import CONDITIONS, sequences
    from sparse_yaw import Tracker
    from csv import DictReader

    data=list(load(root/'data/neural-test-capture').values())
    assert {e['site'] for e in data}=={12,13,14,15,16}
    y,t=map(np.array,zip(*[(e['labels'],e['truth']) for e in data]))
    with (root/'data/neural-results/predictions.csv').open(encoding='utf-8',newline='') as stream:
        sparse={(r['condition'],r['episode'],int(r['frame'])):float(r['yaw_deg']) for r in DictReader(stream) if r['method']=='learned_residual'}
    reset=SimpleNamespace(spatial=fast.spatial,memory=lambda x,h:fast.memory(x,None),out=fast.out)
    forward,lk=[],[]
    recurrent={}
    for c in CONDITIONS:
        streams=[sequences(e,c) for e in data]
        out=np.stack([fast_stream(s,fast)[0] for s in streams])
        forward.append(out)
        lk.append(np.array([[sparse[c,e['rows'][0]['episode'],i] for i in range(1,24)] for e in data]))
        if c in ('clean','hold'):
            fixed=np.stack([fast_stream(s,reset)[0] for s in streams])
            recurrent[c]={k:metrics(a,y,t,.35) for k,a in [('keep_state',out),('reset_every_fresh_frame',fixed)]}
            assert not np.allclose(out,fixed,equal_nan=True)
        print('development',c,flush=True)
    alpha={str(a):score_pool([np.where(np.isfinite(b),(1-a)*x+a*b,np.nan if a==1 else x)
                             for x,b in zip(forward,lk)],y,t) for a in (0,.15,.3,.45,.6,1.)}
    track=Tracker(); essential_angles=[]; rank=[]; failures=0; first_feature=None
    for ep in data:
        before=track.gray(ep['images'][0][0]); values=[]
        for pair in ep['images'][1:]:
            cur=track.gray(pair[0]); rows,a,b=track.extract(before,cur); before=cur
            assert rows.shape==(120,10) and len(a)==int(rows[:,9].sum())
            if len(a)>=8:
                np.testing.assert_allclose(rows[:len(a),8],(b[:,0]-a[:,0])/128,atol=1e-7)
                if first_feature is None: first_feature=rows[0].tolist()
                fitted=fit(rows,net.weights(torch.from_numpy(rows))[0].numpy()); fitted['tracks']=len(a); rank.append(fitted)
            else: failures+=1
            values.append(essential(a,b))
        essential_angles.append(values)
    assert len(rank)+failures==920 and first_feature is not None
    return dict(alpha_f1_E2_threshold=alpha, recurrence=recurrent,
                essential_clean_development=metrics(np.asarray(essential_angles),y,t,.35),
                rank_counts={str(k):sum(r['rank']==k for r in rank) for k in (1,2,3)}, no_track_solution=failures,
                condition_p50_p95=list(map(float,np.quantile([r['cond'] for r in rank if r['cond'] is not None],[.5,.95]))),
                regularized_gram_cond_p50_p95=list(map(float,np.quantile([r['reg_cond'] for r in rank],[.5,.95]))),
                rank_examples=rank, feature_row=first_feature)


def main(root,out):
    sys.path.insert(0,str(root))
    from benchmark import FlowNet
    from fast_rnd import load_weights
    from neural_benchmark import FastFlow,FastFlowNet
    from sparse_yaw import TrackNet,planar_fit,self_check
    cv2.setNumThreads(1); cv2.setRNGSeed(288); torch.set_num_threads(1)
    self_check()
    models=load_weights(root/'data/neural-results')
    fast=FastFlowNet().eval(); fast.load_state_dict(torch.load(root/'data/neural-final/fast_gru.pt',weights_only=True,map_location='cpu'))
    counts={k:sum(p.numel() for p in m.parameters() if p.requires_grad) for k,m in
            [('baseline',FlowNet(True)),('fast',fast),('sparse_no_residual',TrackNet()),('sparse_residual',models['learned_residual'])]}
    assert list(counts.values())==[14101,6203,465,482]
    dis=FastFlow().dis
    params={method:getattr(dis,method)() for method in ('getFinestScale','getGradientDescentIterations','getPatchSize','getPatchStride',
            'getVariationalRefinementIterations','getUseMeanNormalization','getUseSpatialPropagation')}
    with torch.inference_mode():
        from torch.nn import functional as F
        torch.manual_seed(771)
        a=torch.randn(1,4,18,32)
        for layer in (fast.spatial[0],fast.spatial[3]):
            unfolded=F.unfold(a,(3,3),padding=1)
            expected=(torch.einsum('oc,bcp->bop',layer.weight.flatten(1),unfolded)+layer.bias[None,:,None])
            expected=expected.reshape(1,-1,*a.shape[-2:]).relu()
            torch.testing.assert_close(expected,layer(a).relu(),atol=2e-6,rtol=2e-5)
            a=F.avg_pool2d(expected,2)
        x,h=torch.randn(1,1,32),torch.randn(1,1,12)
        gru=fast.memory
        ir,iz,inn=F.linear(x,gru.weight_ih_l0,gru.bias_ih_l0).chunk(3,dim=-1)
        hr,hz,hn=F.linear(h,gru.weight_hh_l0,gru.bias_hh_l0).chunk(3,dim=-1)
        reset,update=(ir+hr).sigmoid(),(iz+hz).sigmoid()
        expected=(1-update)*(inn+reset*hn).tanh()+update*h
        torch.testing.assert_close(expected,gru(x,h)[0],atol=2e-6,rtol=1e-5)
        synthetic=synth(models['learned_residual'],planar_fit)
    data=dict(synthetic=synthetic,development=development(root,fast,models['learned_residual']),parameter_counts=counts,dis=params)
    out.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,default=Path.cwd()); p.add_argument('--out',type=Path,required=True)
    arg=p.parse_args(); main(arg.root.resolve(),arg.out)
