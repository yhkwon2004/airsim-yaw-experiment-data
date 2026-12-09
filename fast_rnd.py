"""Run a second, frozen test of fast flow and learned geometry fusion."""
import argparse
import csv
import json
import os
from pathlib import Path
import platform
from time import perf_counter_ns

import cv2
import numpy as np
import torch

from benchmark import FlowNet, load, metrics, states
from neural_benchmark import (CONDITIONS, FastFlow, FastFlowNet, angles, fit, interval_rows,
                              mean_metric, prepare, sequences, stream)
from sparse_yaw import TrackNet, Tracker, prediction


MODELS=('dense_median','dense_cnn_gru','sparse_median','planar','learned_weights','learned_residual','fast_gru','fusion')
THRESHOLDS=(.27,.32,.35,.38,.42,.46,.50,.54,.60,.66,.72)


def fast_stream(source, net, sparse=None, alpha=0.):
    tracker=Tracker() if sparse is not None else None
    dense=FastFlow()
    start=perf_counter_ns()
    before,last_time=source[0]
    img_sparse=tracker.gray(before) if tracker else None
    initial=perf_counter_ns()-start
    previous=np.nan
    last,hidden=0,None
    rows=[]
    for i,(image,ts) in enumerate(source[1:],1):
        start=perf_counter_ns()
        gap=i-last
        count=0
        if ts<=last_time:
            value=previous*.90**gap if gap<=2 else np.nan
            reason='hold' if np.isfinite(value) else 'abstain'
        else:
            _,flow=dense(before,image)
            x=net.spatial(torch.from_numpy(flow)[None]/gap).unsqueeze(1)
            y,hidden=net.memory(x,hidden if gap==1 else None)
            value=net.out(y).item()
            if tracker:
                new_sparse=tracker.gray(image)
                tracks,*_=tracker.extract(img_sparse,new_sparse)
                geom=prediction(tracks,'learned_residual',sparse)
                count=geom.count
                if np.isfinite(geom.angle):
                    value=(1-alpha)*value+alpha*geom.angle/gap
                img_sparse=new_sparse
            previous,before,last_time,last=value,image,ts,i
            reason='observation'
        rows.append((float(value),perf_counter_ns()-start,count,reason,gap if reason=='observation' else 0))
    return np.asarray([r[0] for r in rows]),rows,initial


def load_weights(source):
    models={}
    for name in ('dense_cnn_gru','learned_weights','learned_residual'):
        model=FlowNet(True) if name=='dense_cnn_gru' else TrackNet(name=='learned_residual')
        model.load_state_dict(torch.load(source/f'{name}.pt',weights_only=True,map_location='cpu'))
        models[name]=model.eval()
    return models


def score_pool(candidates,y,true):
    best=None
    for theta in THRESHOLDS:
        rows=[metrics(a,y,true,theta) for a in candidates]
        value=(mean_metric(rows,'macro_f1'),-mean_metric(rows,'penalized_mae'),-abs(theta-.35),theta)
        if best is None or value>best:
            best=value
    return best[0],-best[1],best[-1]


def freeze(original, development, trial, out):
    config=out/'selection.json'
    if config.exists():
        model=FastFlowNet().eval()
        model.load_state_dict(torch.load(out/'fast_gru.pt',weights_only=True,map_location='cpu'))
        return model,json.loads(config.read_text(encoding='utf-8'))
    original_data=load(original)
    train=[e for e in original_data.values() if e['split']=='train']
    dev_validation=[e for e in original_data.values() if e['split']=='validation']
    tracer=FastFlow()
    training=prepare(train,('clean','glare','blur','mixed'),tracer)
    validation=prepare(dev_validation,('clean','glare','blur','mixed'),tracer)
    error, model=fit('fast_gru',771,training,validation)
    model.eval()
    torch.save(model.state_dict(),out/'fast_gru.pt')
    print('FAST MODEL',error,sum(p.numel() for p in model.parameters()),flush=True)
    dev=list(load(development).values())
    assert {e['site'] for e in dev}=={12,13,14,15,16}
    by_key={}
    with (trial/'predictions.csv').open(encoding='utf-8',newline='') as f:
        for r in csv.DictReader(f):
            by_key[(r['condition'],r['method'],r['episode'],int(r['frame']))]=float(r['yaw_deg'])
    parts={m:[] for m in MODELS}
    for c in CONDITIONS:
        with torch.inference_mode():
            parts['fast_gru'].append(np.stack([fast_stream(sequences(e,c),model)[0] for e in dev]))
        for m in MODELS[:6]:
            parts[m].append(np.array([[by_key[c,m,e['rows'][0]['episode'],i] for i in range(1,24)] for e in dev]))
    labels=np.asarray([e['labels'] for e in dev]); truth=np.asarray([e['truth'] for e in dev])
    outcomes={m:score_pool(parts[m],labels,truth) for m in MODELS[:-1]}
    candidates=[]
    for alpha in (.15,.3,.45,.6):
        pool=[np.where(np.isfinite(b),(1-alpha)*a+alpha*b,a)
              for a,b in zip(parts['fast_gru'],parts['learned_residual'])]
        candidates.append((score_pool(pool,labels,truth),alpha))
    outcomes['fusion'],alpha=max(candidates,key=lambda pair:(pair[0][0],-pair[0][1]))
    chosen=max(('fast_gru','fusion'),key=lambda m:(outcomes[m][0],-outcomes[m][1]))
    summary=dict(selected=chosen,alpha=alpha,model_parameters=sum(p.numel() for p in model.parameters()),
                 held_development_sites=[12,13,14,15,16],comparison=outcomes,
                 thresholds={m:v[2] for m,v in outcomes.items()},clean_validation_mae=error)
    config.write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('FROZEN FINAL',summary,flush=True)
    return model,summary


@torch.inference_mode()
def evaluate(capture,out,model,cfg,baseline):
    data=list(load(capture).values())
    assert {e['site'] for e in data}=={17,18,19,20,21} and all(e['split']=='neural_external' for e in data)
    models=load_weights(baseline)
    chosen=cfg['selected']
    thresholds=cfg['thresholds']
    records={}
    def predict(source,name):
        if name=='fast_gru':
            return fast_stream(source,model)
        if name=='fusion':
            return fast_stream(source,model,models['learned_residual'],cfg['alpha'])
        return stream(source,name,models.get(name))
    base=sequences(data[0],'clean')
    for method in MODELS:
        predict(base,method)
    for c in CONDITIONS:
        records[c]={m:[] for m in MODELS}
        for i,e in enumerate(data):
            fixture=sequences(e,c)
            off=i%len(MODELS)
            for m in MODELS[off:]+MODELS[:off]:
                estimate, rows, init=predict(fixture,m)
                records[c][m].append((estimate,rows,init))
        print('external',c,len(data),flush=True)
    y=np.asarray([e['labels'] for e in data]); t=np.asarray([e['truth'] for e in data])
    result=dict(capture=json.loads((capture/'capture.json').read_text()),selection=cfg,conditions={},aggregate={},
                hardware=dict(cpu=os.getenv('PROCESSOR_IDENTIFIER',platform.processor()),python=platform.python_version(),
                              torch=torch.__version__,opencv=cv2.__version__,threads=1,unit='ms per input transition'))
    with (out/'predictions.csv').open('w',encoding='utf-8',newline='') as file:
        w=csv.writer(file)
        w.writerow(('condition','episode','site','motion','frame','method','true_deg','yaw_deg','true','prediction',
                    'latency_ns','tracks','source','gap'))
        for c in CONDITIONS:
            result['conditions'][c]={}
            for m in MODELS:
                a=angles(records,c,m)
                p=states(a,thresholds[m])
                result['conditions'][c][m]=metrics(a,y,t,thresholds[m])
                for j,e in enumerate(data):
                    for k,(v,ns,count,reason,gap) in enumerate(records[c][m][j][1]):
                        w.writerow((c,e['rows'][0]['episode'],e['site'],e['motion'],k+1,m,t[j,k],v,y[j,k],p[j,k],ns,count,reason,gap))
    for m in MODELS:
        cases=[result['conditions'][c][m] for c in CONDITIONS]
        all_ms=np.array([row[1] for c in CONDITIONS for _,rs,_ in records[c][m] for row in rs])/1e6
        clean_ms=np.array([row[1] for _,rs,_ in records['clean'][m] for row in rs])/1e6
        result['aggregate'][m]={key:mean_metric(cases,key) for key in ('macro_f1','penalized_mae','coverage')}
        result['aggregate'][m].update(p50_ms=float(np.median(all_ms)),p95_ms=float(np.quantile(all_ms,.95)),
             clean_p95_ms=float(np.quantile(clean_ms,.95)),
             fixed035_f1=mean_metric([metrics(angles(records,c,m),y,t,.35) for c in CONDITIONS],'macro_f1'),
             events=sum(row['events'] for row in cases),detected=sum(row['detected'] for row in cases))
    result['paired_vs_cnn_gru']=interval_rows(records,data,'dense_cnn_gru',chosen,thresholds,y,t)
    (out/'report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('EXTERNAL AGGREGATE',result['aggregate'],result['paired_vs_cnn_gru'],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('original','development','trial','capture','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True,exist_ok=True)
    model,cfg=freeze(args.original,args.development,args.trial,args.out)
    if not args.prepare_only:
        evaluate(args.capture,args.out,model,cfg,args.trial)


if __name__=='__main__':
    main()
