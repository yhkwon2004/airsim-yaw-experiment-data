"""Train and measure depth-free sparse neural yaw against conventional baselines."""
import argparse
from collections import Counter
import csv
from hashlib import blake2b
import json
import os
from pathlib import Path
import platform
from time import perf_counter_ns

import cv2
import numpy as np
import torch
from torch import nn

from benchmark import FlowNet, flow_observation, load, metrics, paired_interval, states
from sparse_yaw import TrackNet, Tracker, prediction, self_check


CONDITIONS = ('clean','hold','glare','blur','mixed')
METHODS = ('dense_median','dense_cnn_gru','sparse_median','planar','learned_weights','learned_residual')
SEEDS = (771, 829)


class FastFlowNet(FlowNet):
    def __init__(self):
        super().__init__(True)
        self.spatial = nn.Sequential(nn.Conv2d(4,6,3,padding=1),nn.ReLU(),nn.AvgPool2d(2),
            nn.Conv2d(6,8,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((3,5)),
            nn.Flatten(),nn.Linear(120,32),nn.ReLU())
        self.memory = nn.GRU(32,12,batch_first=True)
        self.out = nn.Linear(12,1)


class FastFlow:
    def __init__(self):
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self.dis.setFinestScale(1)
        self.dis.setGradientDescentIterations(12)

    def __call__(self,a,b):
        flow = self.dis.calc(a,b,None)
        small = cv2.resize(flow,(32,18),interpolation=cv2.INTER_AREA)
        return 0., np.ascontiguousarray(np.concatenate((small,abs(small)),2).transpose(2,0,1)/4,dtype=np.float32)


def sequences(ep, condition):
    seed = int.from_bytes(blake2b(ep['rows'][0]['episode'].encode(),digest_size=4).digest(),'little')
    rng = np.random.default_rng(seed)
    onset, length = int(rng.integers(7,16)), int(rng.integers(1,4))
    grid_y, grid_x = np.ogrid[:144,:256]
    side, strength = int(rng.integers(15,110)),float(rng.uniform(110,175))
    images = []
    for t,pair in enumerate(ep['images']):
        im=pair[0]
        if condition in ('glare','mixed') and 4<=t<=20:
            blob=np.exp(-((grid_y-73)**2/880+(grid_x-side-5*t)**2/2150))
            im=np.clip((1.10+.26*np.sin(t*1.53))*im+strength*blob,0,255).astype(np.uint8)
        if condition in ('blur','mixed') and 4<=t<=20:
            size=(5,9,13)[(t+seed)%3]
            im=cv2.blur(im,(size,1))
        images.append(im)
    indexes=range(len(images))
    return [(images[j],int(ep['rows'][j]['left_time_ns'])) for j in
            (onset-1 if condition in ('hold','mixed') and onset<=t<onset+length else t for t in indexes)]


def features(ep, condition, tracker, dense_flow=flow_observation):
    stream = sequences(ep,condition)
    first, last_ts = stream[0]
    sparse_before = tracker.gray(first)
    labels, valid, point_sets, flow_sets = [], [], [], []
    previous = 0
    for t,(image,ts) in enumerate(stream[1:],1):
        fresh = ts>last_ts
        if fresh:
            sparse_after = tracker.gray(image)
            tracks,*_ = tracker.extract(sparse_before,sparse_after)
            _,dense = dense_flow(first,image)
            gap = t-previous
            labels.append(float(np.sum(ep['truth'][previous:t])))
            valid.append((int(tracks[:,9].sum())>=8,gap))
            first, sparse_before, last_ts, previous = image, sparse_after, ts, t
        else:
            tracks,dense = np.zeros((120,10),np.float32),np.zeros((4,18,32),np.float32)
            labels.append(0.)
            valid.append((False,0))
        point_sets.append(tracks)
        flow_sets.append(dense)
    return np.stack(point_sets),np.stack(flow_sets),np.array(labels,np.float32),np.asarray(valid)


def prepare(episodes, cond, dense_flow=flow_observation):
    tracker=Tracker()
    result=[]
    for c in cond:
        result.extend(features(e,c,tracker,dense_flow) for e in episodes)
        print('cached',c,len(episodes),flush=True)
    return [torch.from_numpy(np.stack(items)) for items in zip(*result)]


def fit(key, seed, train, val):
    torch.manual_seed(seed)
    dense = key in ('dense_cnn_gru','fast_gru')
    model = FastFlowNet() if key=='fast_gru' else FlowNet(True) if dense else TrackNet(key=='learned_residual')
    tx = train[1 if dense else 0]
    vx = val[1 if dense else 0]
    ty, vy = train[2], val[2]
    tg, vg = train[3][...,1], val[3][...,1]
    tm = tg>0 if dense else train[3][...,0]>0
    vm = vg>0 if dense else val[3][...,0]>0
    if not dense:
        tx,ty,tg=tx[tm],ty[tm],tg[tm]
        vx,vy,vg=vx[vm],vy[vm],vg[vm]
        tm,vm=torch.ones_like(ty,dtype=torch.bool),torch.ones_like(vy,dtype=torch.bool)
    small = tx.flip(-1).clone() if dense else tx.clone()
    if dense:
        small[...,0,:,:]*=-1
    else:
        small[...,[0,2,8]]*=-1
    tx,ty,tg,tm=[torch.cat((a,b),0) for a,b in ((tx,small),(ty,-ty),(tg,tg),(tm,tm))]
    opt = torch.optim.AdamW(model.parameters(),lr=.002 if dense else .003,weight_decay=.001)
    loss = nn.SmoothL1Loss(reduction='none',beta=.25)
    best_loss,best=np.inf,None
    for _ in range(32 if dense else 19):
        model.train()
        for idx in torch.randperm(len(ty)).split(12 if dense else 96):
            opt.zero_grad()
            gap=tg[idx].clamp_min(1)
            estimate=model(tx[idx]/gap[...,None,None,None] if dense else tx[idx])
            if not dense:
                estimate=estimate/gap
            target=ty[idx]/gap
            raw=loss(estimate,target)*(1+.7*(target.abs()>.35))
            mask=tm[idx]
            (raw[mask].mean()).backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.5)
            opt.step()
        model.eval()
        with torch.inference_mode():
            gap=vg.clamp_min(1)
            angles=model(vx/gap[...,None,None,None] if dense else vx)
            if not dense:
                angles=angles/gap
            err=float((angles-vy/gap).abs()[vm].mean())
        if err<best_loss:
            best_loss=err
            best={name: tensor.detach().clone() for name,tensor in model.state_dict().items()}
    model.load_state_dict(best)
    return best_loss,model


def stream(source, name, net, clock=True):
    sparse=name not in ('dense_median','dense_cnn_gru')
    tracker=Tracker() if sparse else None
    images,times=zip(*source)
    start=perf_counter_ns()
    before=tracker.gray(images[0]) if sparse else images[0]
    initial_ns=perf_counter_ns()-start
    last=0
    previous=np.nan
    hidden=None
    outputs=[]
    for t,(image,ts) in enumerate(source[1:],1):
        start=perf_counter_ns()
        if clock and ts<=times[t-1]:
            age=t-last
            value=previous*.90**age if age<=2 else np.nan
            reason='hold' if np.isfinite(value) else 'abstain'
            count=0
        else:
            gap=t-last
            if sparse:
                now=tracker.gray(image)
                rows,*_=tracker.extract(before,now)
                measured=prediction(rows,name,net)
                count=measured.count
                value=measured.angle/gap
                before=now
            else:
                value,flow=flow_observation(before,image)
                count=0
                if net is not None:
                    x=net.spatial(torch.from_numpy(flow)[None]/gap).unsqueeze(1)
                    y,hidden=net.memory(x,hidden if gap==1 else None)
                    value=net.out(y).item()
                else:
                    value/=gap
                before=image
            last,previous=t,value
            reason='observation' if np.isfinite(value) else 'abstain'
        elapsed=perf_counter_ns()-start
        outputs.append((float(value),elapsed,count,reason,gap if reason=='observation' else 0))
    return np.asarray([r[0] for r in outputs]),outputs,initial_ns


def group_eval(episodes, models, methods):
    groups = {}
    init = {name:[] for name in methods}
    for c in CONDITIONS:
        output={m:[] for m in methods}
        for i,episode in enumerate(episodes):
            sample=sequences(episode,c)
            offset=i%len(methods)
            for m in methods[offset:]+methods[:offset]:
                angles, rows, startup = stream(sample,m,models.get(m))
                output[m].append((angles,rows))
                init[m].append(startup)
        groups[c]=output
        print('evaluated',c,len(episodes),flush=True)
    return groups,init


def angles(groups, c, m):
    return np.stack([row[0] for row in groups[c][m]])


def mean_metric(results,key):
    return float(np.mean([m[key] for m in results]))


def interval_rows(groups, episodes, a,b, thresholds, y, true):
    by_site=np.array([e['site'] for e in episodes])
    diff=[]
    for c in CONDITIONS:
        pair=[]
        for m in (a,b):
            v=angles(groups,c,m)
            cost=np.where(np.isfinite(v),np.minimum(abs(v-true),2),2)
            pair.append(cost.mean(1))
        diff.append(pair[0]-pair[1])
    per_ep=np.mean(diff,axis=0)
    # Stratified clip bootstrap; keep the same test conditions together per clip.
    rng=np.random.default_rng(288)
    rows=np.concatenate([rng.choice(g,(1700,len(g)),replace=True) for s in np.unique(by_site)
                         for g in [np.flatnonzero(by_site==s)]],axis=1)
    conf={}
    for m in (a,b):
        for c in CONDITIONS:
            pred=states(angles(groups,c,m),thresholds[m])
            conf[m,c]=np.stack([np.bincount((yt*4+yp).ravel(),minlength=12).reshape(3,4)
                               for yt,yp in zip(y,pred)])
    def sample_score(m):
        tables=np.stack([conf[m,c][rows].sum(1) for c in CONDITIONS])
        numer=2*np.diagonal(tables[...,:3],axis1=-2,axis2=-1)
        return (numer/np.maximum(tables.sum(-1)+tables[...,:3].sum(-2),1)).mean(axis=(0,2))
    return dict(mae_delta=float(per_ep.mean()),mae_ci=paired_interval(per_ep,by_site),
                f1_ci=np.quantile(sample_score(b)-sample_score(a),[.025,.975]).tolist())


@torch.inference_mode()
def evaluate(data, model_store, cfg, out, capture):
    ys={key:np.array([e[key] for e in data]) for key in ('labels','truth')}
    y,t=ys['labels'],ys['truth']
    chosen=cfg['selected']
    for name in METHODS:
        stream(sequences(data[0],'clean'),name,model_store.get(name))
    groups,initial=group_eval(data,model_store,METHODS)
    thresholds=cfg['thresholds']
    report=dict(capture=json.loads((capture/'capture.json').read_text()),selection=cfg,conditions={},aggregate={},
                hardware=dict(cpu=os.getenv('PROCESSOR_IDENTIFIER',platform.processor()),python=platform.python_version(),
                              torch=torch.__version__,opencv=cv2.__version__,threads=1,unit='ms per input transition'))
    with (out/'predictions.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f)
        w.writerow(('condition','episode','site','motion','frame','method','true_deg','yaw_deg','true','prediction',
                    'latency_ns','tracks','source','gap'))
        for c in CONDITIONS:
            report['conditions'][c]={}
            for m in METHODS:
                a=angles(groups,c,m)
                p=states(a,thresholds[m])
                report['conditions'][c][m]=metrics(a,y,t,thresholds[m])
                for j,ep in enumerate(data):
                    for k,(value,elapsed,count,reason,gap) in enumerate(groups[c][m][j][1]):
                        w.writerow((c,ep['rows'][0]['episode'],ep['site'],ep['motion'],k+1,m,t[j,k],value,y[j,k],p[j,k],
                                    elapsed,count,reason,gap))
    for m in METHODS:
        cases=[report['conditions'][c][m] for c in CONDITIONS]
        times=np.array([r[1] for c in CONDITIONS for _,rs in groups[c][m] for r in rs])/1e6
        fresh=np.array([r[1] for _,rs in groups['clean'][m] for r in rs])/1e6
        report['aggregate'][m]={key:mean_metric(cases,key) for key in ('macro_f1','penalized_mae','coverage')}
        report['aggregate'][m].update(p50_ms=float(np.median(times)),p95_ms=float(np.quantile(times,.95)),
                clean_p50_ms=float(np.median(fresh)),clean_p95_ms=float(np.quantile(fresh,.95)),
                first_prepare_p50_ms=float(np.median(initial[m])/1e6),
                events=sum(c['events'] for c in cases),detected=sum(c['detected'] for c in cases),
                reasons=Counter(r[3] for c in CONDITIONS for _,rs in groups[c][m] for r in rs))
    report['paired_vs_cnn_gru']=interval_rows(groups,data,'dense_cnn_gru',chosen,thresholds,y,t)
    report['paired_vs_planar']=interval_rows(groups,data,'planar',chosen,thresholds,y,t)
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('AGGREGATE',report['aggregate'],flush=True)
    print('PAIRED',report['paired_vs_cnn_gru'], report['paired_vs_planar'],flush=True)


def main(original,capture,out,prepare_only=False):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    self_check()
    out.mkdir(parents=True,exist_ok=True)
    model_store={}
    learned=('dense_cnn_gru','learned_weights','learned_residual')
    selection_path=out/'selection.json'
    if selection_path.exists():
        cfg=json.loads(selection_path.read_text(encoding='utf-8'))
        for key in learned:
            model=FlowNet(True) if key=='dense_cnn_gru' else TrackNet(key=='learned_residual')
            model.load_state_dict(torch.load(out/f'{key}.pt',weights_only=True,map_location='cpu'))
            model_store[key]=model.eval()
    else:
        pool=load(original)
        train=[e for e in pool.values() if e['split']=='train']
        val=[e for e in pool.values() if e['split']=='validation']
        assert {e['site'] for e in train}=={1,2,3,4} and {e['site'] for e in val}=={5,6}
        xtr=prepare(train,('clean','glare','blur','mixed'))
        xval=prepare(val,('clean','glare','blur','mixed'))
        seeds={}
        for key in learned:
            scored=[]
            for seed in SEEDS:
                error,model=fit(key,seed,xtr,xval)
                scored.append((error,seed,model))
                print('fit',key,seed,error,flush=True)
            loss,seed,model=min(scored,key=lambda x:x[0])
            seeds[key]=dict(selected=seed,validation_mae=loss,episodes=len(train),parameters=sum(p.numel() for p in model.parameters()),
                            seeds={s:v for v,s,_ in scored})
            model_store[key]=model.eval()
            torch.save(model.state_dict(),out/f'{key}.pt')
        with torch.inference_mode():
            groups,_=group_eval(val,model_store,METHODS)
        y=np.asarray([e['labels'] for e in val]);t=np.asarray([e['truth'] for e in val])
        scores={}
        for m in METHODS:
            best=None
            for theta in (.27,.32,.37,.42,.48,.54,.62,.72):
                estimates=[metrics(angles(groups,c,m),y,t,theta) for c in CONDITIONS]
                result=(mean_metric(estimates,'macro_f1'),-mean_metric(estimates,'penalized_mae'),theta)
                if best is None or result>best:
                    best=result
            scores[m]=dict(macro_f1=best[0],penalized_mae=-best[1],threshold=best[2])
        chosen=max(('learned_weights','learned_residual'),key=lambda k:(scores[k]['macro_f1'],-scores[k]['penalized_mae']))
        cfg=dict(selected=chosen,model_runs=seeds,validation=scores,thresholds={m:s['threshold'] for m,s in scores.items()})
        selection_path.write_text(json.dumps(cfg,indent=2),encoding='utf-8')
        print('FROZEN',cfg,flush=True)
    if prepare_only:
        return
    test=list(load(capture).values())
    assert set(e['site'] for e in test)=={12,13,14,15,16} and all(e['split']=='neural_test' for e in test)
    evaluate(test,model_store,cfg,out,capture)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('original','capture','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--prepare-only',action='store_true')
    main(**vars(p.parse_args()))
