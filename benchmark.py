"""Measure RGB-only, recurrent, stereo, and guarded motion algorithms on new AirSim captures."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from input_protocol import SYNC_NS, stereo_indices
from stereo_motion import (
    BASELINE, FOCAL, HEIGHT, WIDTH, Trial, disparity, guarded, make_matcher, yaw_estimate,
)

CONDITIONS=("clean","right_delay","stereo_hold","glare","combined")
METHODS=("median_flow","cnn","cnn_gru","stereo_pnp","stereo_guard","proposed")
SEEDS=(917,929,941)


def load(source):
    group=defaultdict(list)
    with (source/"manifest.csv").open(encoding="utf-8",newline="") as f:
        for row in csv.DictReader(f):
            group[row["episode"]].append(row)
    data={}
    for name,rows in group.items():
        inputs=[]
        for row in rows:
            pair=[]
            for key in ("left","right"):
                raw=(source/row[key]).read_bytes()
                if sha256(raw).hexdigest()!=row[f"{key}_sha256"]:
                    raise ValueError(f"Input changed: {row[key]}")
                image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_GRAYSCALE)
                if image is None or image.shape!=(HEIGHT,WIDTH):
                    raise ValueError(f"Invalid frame: {row[key]}")
                pair.append(image)
            inputs.append(pair)
        truth=np.asarray([float(r["yaw_step_deg"]) for r in rows[1:]])
        expected=np.asarray([int(r["label"]) for r in rows[1:]])
        assert np.array_equal(states(truth,.35),expected)
        data[name]=dict(rows=rows,images=inputs,truth=truth,labels=expected,site=int(rows[0]["site"]),
                        split=rows[0]["split"],motion=rows[0]["motion"])
    return data


def apply_fault(episode,condition,i):
    left_i,right_i=stereo_indices(i,condition)
    left=episode["images"][left_i][0]
    right=episode["images"][right_i][1]
    if condition in ("glare","combined") and 5<=i<=18:
        def glare(im,shift):
            f=(1.28 if i%2==0 else .70)
            result=np.clip(im.astype(np.float32)*f+12,0,255).astype(np.uint8)
            x=40+(i*11)%98+shift
            result[58:124,x:x+67]=np.maximum(result[58:124,x:x+67],243)
            return result
        left,right=glare(left,0),glare(right,-4)
    ts_left=int(episode["rows"][left_i]["left_time_ns"])
    ts_right=int(episode["rows"][right_i]["right_time_ns"])
    return left,right,ts_left,ts_right


def flow_observation(left,current):
    flow=cv2.calcOpticalFlowFarneback(left,current,None,.5,3,17,4,7,1.5,0)
    roi=flow[29:129,25:231,0]
    median=-np.degrees(np.arctan(np.median(roi)/FOCAL))
    down=cv2.resize(flow,(32,18),interpolation=cv2.INTER_AREA)
    pack=np.concatenate((down,abs(down)),axis=2).transpose(2,0,1)/4
    return float(median),np.ascontiguousarray(pack,dtype=np.float32)


def features(episode,condition,matcher):
    frames=[apply_fault(episode,condition,i) for i in range(len(episode["images"]))]
    left,right,ts,rs=frames[0]
    old_disparity=disparity(matcher,left,right)
    old_pair=(abs(ts-rs)<=SYNC_NS)
    observation=[]
    for cur,other,new_ts,new_rs in frames[1:]:
        good_left=new_ts>ts
        new_pair=abs(new_ts-new_rs)<=SYNC_NS and good_left
        disp=disparity(matcher,cur,other)
        median,flow=flow_observation(left,cur)
        base=yaw_estimate(left,cur,old_disparity,check=False)
        f=yaw_estimate(left,cur,old_disparity,check=True) if old_pair and good_left else Trial()
        r=yaw_estimate(cur,left,disp,check=True) if new_pair else Trial()
        observation.append((median,flow,base.angle,(f,r,old_pair,new_pair,good_left)))
        left,ts,old_disparity,old_pair=cur,new_ts,disp,new_pair
    med,flow,stereo,trials=zip(*observation)
    return dict(median_flow=np.asarray(med),flow=np.asarray(flow),
                stereo_pnp=np.asarray(stereo),trials=trials)


class FlowNet(nn.Module):
    def __init__(self,recurrent):
        super().__init__()
        self.spatial=nn.Sequential(
            nn.Conv2d(4,12,3,padding=1),nn.ReLU(),nn.AvgPool2d(2),
            nn.Conv2d(12,16,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((3,5)),
            nn.Flatten(),nn.Linear(16*3*5,32),nn.ReLU(),
        )
        self.memory=nn.GRU(32,24,batch_first=True) if recurrent else None
        self.out=nn.Linear(24 if recurrent else 32,1)

    def forward(self,image):
        batch,time=image.shape[:2]
        x=self.spatial(image.flatten(0,1)).reshape(batch,time,32)
        if self.memory is not None:
            x,_=self.memory(x)
        return self.out(x)[...,0]


def train(train_x,train_y,val_x,val_y,recurrent,seed):
    torch.manual_seed(seed)
    model=FlowNet(recurrent)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
    objective=nn.SmoothL1Loss(reduction="none",beta=.3)
    best,best_loss=None,np.inf
    for _ in range(44):
        model.train()
        for inds in torch.randperm(len(train_x)).split(8):
            opt.zero_grad()
            y=train_y[inds]
            f=objective(model(train_x[inds]),y)
            w=1+.9*(abs(y)>.35)
            loss=(w*f).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1)
            opt.step()
        model.eval()
        with torch.inference_mode():
            loss=float(torch.abs(model(val_x)-val_y).mean())
        if loss<best_loss:
            best_loss=loss
            best={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best)
    return model,best_loss


def states(angles,theta):
    return np.where(~np.isfinite(angles),3,np.where(angles < -theta,1,np.where(angles>theta,2,0)))


def metrics(angles,y,truth,theta):
    pred=states(angles,theta)
    matrix=np.zeros((3,4),dtype=int)
    np.add.at(matrix,(y.ravel(),pred.ravel()),1)
    d=np.diag(matrix[:,:3])
    den=matrix.sum(1)+matrix[:,:3].sum(0)
    finite=np.isfinite(angles)
    error=abs(angles-truth)
    event=0;found=0;delay=[]
    for exact,p in zip(y,pred):
        starts=np.r_[0,np.flatnonzero(np.diff(exact))+1]
        ends=np.r_[starts[1:],len(exact)]
        for a,b in zip(starts,ends):
            if exact[a]:
                event+=1
                matched=np.flatnonzero(p[a:b]==exact[a])
                if len(matched):
                    found+=1
                    delay.append(int(matched[0]))
    return dict(frames=int(y.size),confusion=matrix.tolist(),macro_f1=float(np.mean(2*d/np.maximum(den,1))),
                coverage=float(finite.mean()),mae=float(np.mean(error[finite])) if finite.any() else None,
                penalized_mae=float(np.where(finite,np.minimum(error,2.),2.).mean()),
                false_turns=int(matrix[0,1:3].sum()),straight=int(matrix[0].sum()),
                events=event,detected=found,delay_median_frames=float(np.median(delay)) if delay else None)


def choose_threshold(sets,y,truth):
    candidates=[]
    for t in (.28,.35,.42,.50,.58,.66,.74,.82):
        values=[metrics(s,y,truth,t) for s in sets]
        candidates.append((np.mean([v["macro_f1"] for v in values]),
                           -sum(v["false_turns"] for v in values),t))
    return float(max(candidates)[-1])


def compute_guard(block,gru,settings,on):
    pairs=[guarded(v["trials"],angles,settings,on) for v,angles in zip(block,gru)]
    return np.asarray([u[0] for u in pairs]),[u[1] for u in pairs]


def average_f1_and_error(angles,y,truth,theta):
    m=[metrics(a,y,truth,theta) for a in angles]
    return float(np.mean([v["macro_f1"] for v in m])),float(np.mean([v["penalized_mae"] for v in m]))


def paired_interval(block,sites):
    rng=np.random.default_rng(288)
    groups=[np.flatnonzero(sites==u) for u in np.unique(sites)]
    choices=np.concatenate([rng.choice(g,(2500,len(g)),replace=True) for g in groups],axis=1)
    return np.quantile(block[choices].mean(1),[.025,.975]).tolist()


def main(source,out):
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True,exist_ok=True)
    meta=json.loads((source/"capture.json").read_text())
    assert abs(meta["baseline_m"]-BASELINE)<1e-6 and meta["fov_x_deg"]==90
    episodes=load(source)
    groups={split:[e for e in episodes.values() if e["split"]==split]
            for split in ("train","validation","test")}
    for i,left in enumerate(groups.values()):
        for right in list(groups.values())[i+1:]:
            assert {e["site"] for e in left}.isdisjoint({e["site"] for e in right})
    ys={s:np.asarray([e["labels"] for e in g]) for s,g in groups.items()}
    truth={s:np.asarray([e["truth"] for e in g]) for s,g in groups.items()}
    matcher=make_matcher()
    block={}
    for s in groups:
        for cond in CONDITIONS if s!="train" else ("clean",):
            block[s,cond]=[features(e,cond,matcher) for e in groups[s]]
            print("features",s,cond,len(groups[s]),flush=True)
    xt=lambda s,c:torch.tensor(np.array([m["flow"] for m in block[s,c]]),dtype=torch.float32)
    models={};trials={}
    for key,recurrent in (("cnn",False),("cnn_gru",True)):
        candidates=[]
        for seed in SEEDS:
            m,loss=train(xt("train","clean"),torch.tensor(truth["train"],dtype=torch.float32),
                         xt("validation","clean"),torch.tensor(truth["validation"],dtype=torch.float32),
                         recurrent,seed)
            candidates.append((loss,seed,m))
        loss,seed,m=min(candidates,key=lambda r:r[0])
        trials[key]=dict(selection="clean validation MAE",selected_seed=seed,
                         candidates=[dict(seed=s,validation_mae=v) for v,s,_ in candidates],
                         parameters=sum(p.numel() for p in m.parameters()))
        torch.save(m.state_dict(),out/f"{key}_weights.pt")
        models[key]=m
        print(key,trials[key],flush=True)
    pool={}
    with torch.inference_mode():
        for s in ("validation","test"):
            for c in CONDITIONS:
                row=pool[s,c]={}
                for k in ("median_flow","stereo_pnp"):
                    row[k]=np.asarray([a[k] for a in block[s,c]])
                for key,model in models.items():
                    row[key]=model(xt(s,c)).numpy()
    v_y,v_t=ys["validation"],truth["validation"]
    synth={}
    for settings in product((10,16),(0.38,0.56),(.35,.70),(1,2),(.38,.62)):
        outputs=[compute_guard(block["validation",c],pool["validation",c]["cnn_gru"],settings,True)[0]
                 for c in CONDITIONS]
        t=choose_threshold(outputs,v_y,v_t)
        score,error=average_f1_and_error(outputs,v_y,v_t,t)
        synth[settings]=(score,-error,t)
    cfg=max(synth,key=synth.get)
    guards={}
    for s in ("validation","test"):
        for c in CONDITIONS:
            for method,on in (("stereo_guard",False),("proposed",True)):
                predicted,reason=compute_guard(block[s,c],pool[s,c]["cnn_gru"],cfg,on)
                pool[s,c][method]=predicted
                guards[s,c,method]=reason
    thresholds={key:choose_threshold([pool["validation",c][key] for c in CONDITIONS],v_y,v_t)
                for key in METHODS}
    thresholds["stereo_guard"]=thresholds["proposed"]
    report=dict(capture=meta,episodes={s:len(g) for s,g in groups.items()},model_runs=trials,
                guard_settings=dict(zip(("min_inliers","min_ratio","symmetry_deg","max_state_frames",
                                         "gru_innovation_deg"),cfg)),
                thresholds_deg=thresholds,conditions={},validation={},aggregate={},by_motion={})
    print("Guard",report["guard_settings"],flush=True)
    y,t=ys["test"],truth["test"]
    test=groups["test"]
    sites=np.array([e["site"] for e in test])
    for key in METHODS:
        f1,error=average_f1_and_error([pool["validation",c][key] for c in CONDITIONS],v_y,v_t,thresholds[key])
        report["validation"][key]=dict(macro_f1=f1,penalized_mae=error)
    with (out/"predictions.csv").open("w",encoding="utf-8",newline="") as f:
        csvout=csv.writer(f)
        csvout.writerow(("condition","site","episode","motion","frame","method","actual_yaw_deg",
                         "estimated_yaw_deg","actual","predicted","decision_source"))
        for c in CONDITIONS:
            table=report["conditions"][c]={}
            for key in METHODS:
                angles=pool["test",c][key]
                threshold=thresholds[key]
                table[key]=metrics(angles,y,t,threshold)
                for e_i,ep in enumerate(test):
                    a=angles[e_i]
                    p=states(a,threshold)
                    reason=guards.get(("test",c,key),[[""]*len(a) for _ in test])[e_i]
                    for f_i,(true,pred,angle,gt) in enumerate(zip(ep["labels"],p,a,ep["truth"]),1):
                        csvout.writerow((c,ep["site"],ep["rows"][0]["episode"],ep["motion"],f_i,key,
                                         gt,angle,int(true),int(pred),reason[f_i-1]))
            print(c,[(m,round(v["macro_f1"],3),round(v["penalized_mae"],3),round(v["coverage"],3))
                     for m,v in table.items()],flush=True)
    for key in METHODS:
        f1,error=average_f1_and_error([pool["test",c][key] for c in CONDITIONS],y,t,thresholds[key])
        report["aggregate"][key]=dict(macro_f1=f1,penalized_mae=error,
                                     coverage=float(np.mean([report["conditions"][c][key]["coverage"]
                                                             for c in CONDITIONS])))
        if key in ("median_flow","stereo_pnp","proposed"):
            for name in sorted({e["motion"] for e in test}):
                indices=np.flatnonzero([e["motion"]==name for e in test])
                report["by_motion"].setdefault(name,{})[key]=metrics(
                    pool["test","clean"][key][indices],y[indices],t[indices],thresholds[key])
    baseline=max(METHODS[:4],key=lambda k:report["validation"][k]["macro_f1"])

    def penalties(key):
        out=[]
        for cond in CONDITIONS:
            a=pool["test",cond][key]
            out.append(np.where(np.isfinite(a),np.minimum(abs(a-t),2.),2.).mean(1))
        return np.mean(out,axis=0)
    paired=penalties(baseline)-penalties("proposed")
    report["comparison"]=dict(validation_selected_baseline=baseline,
                               baseline_minus_proposed_penalized_mae=float(paired.mean()),
                               ci95_episode_stratified=paired_interval(paired,sites),
                               site_values={int(s):float(paired[sites==s].mean()) for s in np.unique(sites)})
    with (out/"report.json").open("w",encoding="utf-8") as f:
        json.dump(report,f,indent=2)
    print("AGGREGATE",report["aggregate"],flush=True)
    print("PAIRED",report["comparison"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    main(a.capture,a.out)
