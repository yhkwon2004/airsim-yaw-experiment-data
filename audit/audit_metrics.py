"""Verify frozen AirSim captures and recompute evaluation from exported predictions."""
import argparse
import csv
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

import numpy as np


CAPTURES = ('stereo-capture', 'neural-test-capture', 'neural-external-capture')
CONDITIONS = ('clean', 'hold', 'glare', 'blur', 'mixed')


def read_csv(file):
    with file.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def quantiles(values):
    return dict(zip(('min', 'median', 'p95', 'p99', 'max'), map(float, np.quantile(values, [0, .5, .95, .99, 1]))))


def labels(a, threshold):
    return np.where(np.isfinite(a), np.where(a < -threshold, 1, np.where(a > threshold, 2, 0)), 3)


def confusion(y, p):
    return np.bincount((4*y+p).ravel(), minlength=12).reshape(3, 4)


def f1(matrix):
    tp = matrix[:, :3].diagonal()
    return 2*tp/np.maximum(matrix.sum(1)+matrix[:, :3].sum(0), 1)


def runs(sequence):
    begins = np.r_[0, np.flatnonzero(np.diff(sequence))+1]
    return [(int(a), int(b), int(sequence[a])) for a, b in zip(begins, np.r_[begins[1:], len(sequence)])
            if sequence[a] in (1, 2)]


def events(truth, predicted):
    total, detections, predictions, paired = 0, [], 0, []
    for y, p in zip(truth, predicted):
        observed = runs(p)
        predictions += len(observed)
        used = set()
        for a, b, direction in runs(y):
            total += 1
            matching = np.flatnonzero(p[a:b] == direction)
            if len(matching):
                detections.append(int(matching[0]))
            for i, (c, d, kind) in enumerate(observed):
                if i not in used and kind == direction and max(a, c) < min(b, d):
                    used.add(i)
                    paired.append(max(a, c)-a)
                    break
    return dict(true=total, original_detected=len(detections), original_delay_frames=quantiles(detections),
                one_to_one_tp=len(paired), one_to_one_fp=predictions-len(paired),
                one_to_one_fn=total-len(paired), one_to_one_delay_frames=quantiles(paired))


def capture_audit(data):
    from capture_stereo import difference, yaw
    from math import cos, sin, radians

    for a in (-90, -1.25, 1.25, 90, 179):
        assert abs(yaw(dict(x_val=0, y_val=0, z_val=sin(radians(a)/2), w_val=cos(radians(a)/2)))-a) < 1e-10
    assert difference(-179, 179) == 2 and difference(179, -179) == -2
    captures = {}
    image_uses = defaultdict(set)
    for folder in CAPTURES:
        base = data/folder
        clips = defaultdict(list)
        rows = read_csv(base/'manifest.csv')
        for r in rows:
            clips[r['episode']].append(r)
            for side in ('left', 'right'):
                path = (base/r[side]).resolve()
                assert path.is_relative_to(base.resolve())
                raw = path.read_bytes()
                assert raw[:8] == b'\x89PNG\r\n\x1a\n' and struct.unpack('>II', raw[16:24]) == (256, 144)
                digest = sha256(raw).hexdigest()
                assert digest == r[f'{side}_sha256']
                partition = 'development' if folder == 'neural-test-capture' else r['split']
                image_uses[digest].add(partition)
        relative_z, intervals, stereo_skew = defaultdict(list), [], []
        for rs in clips.values():
            assert [int(x['frame']) for x in rs] == list(range(24))
            for r in rs:
                stereo_skew.append(abs(int(r['left_time_ns'])-int(r['right_time_ns']))/1e6)
            for prev, nxt in zip(rs, rs[1:]):
                step = difference(float(nxt['yaw_deg']), float(prev['yaw_deg']))
                assert np.isclose(step, float(nxt['yaw_step_deg']), atol=1e-10)
                assert int(nxt['label']) == (1 if step < -.35 else 2 if step > .35 else 0)
                phi = radians(float(nxt['yaw_deg']))
                a = np.array([float(prev[k])-float(nxt[k]) for k in ('x_m', 'y_m')])
                relative_z[nxt['motion']].append(float(a @ [cos(phi), sin(phi)]))
                intervals.append((int(nxt['left_time_ns'])-int(prev['left_time_ns']))/1e6)
        assert min(intervals)>0
        captures[folder] = dict(pairs=len(rows), images=2*len(rows), clips=len(clips), sites=sorted({int(r['site']) for r in rows}),
                                timing_ms=quantiles(intervals), stereo_abs_skew_ms=quantiles(stereo_skew),
                                assumed_level_relative_tz_by_motion={k:quantiles(v) for k,v in relative_z.items()},
                                manifest_sha256=sha256((base/'manifest.csv').read_bytes()).hexdigest())
    cross_hashes = Counter(tuple(sorted(s)) for s in image_uses.values() if len(s)>1)
    assert sum(x['pairs'] for x in captures.values()) == 3456
    return dict(captures=captures, cross_split_exact_png_hashes={'/'.join(k):v for k,v in cross_hashes.items()})


def metric(a, p, y, true, times):
    table = confusion(y, p)
    tp = table[:, :3].diagonal()
    valid = np.isfinite(a)
    e = abs(a-true)
    v = e[valid]
    scores = (tp/np.maximum(table[:, :3].sum(0),1), tp/np.maximum(table.sum(1),1), f1(table), table.sum(1))
    return dict(n=int(a.size), answered=int(valid.sum()), abstain=int((~valid).sum()),
                coverage=float(valid.mean()), confusion=table.tolist(), macro_f1=float(f1(table).mean()),
                per_class=[dict(zip(('precision','recall','f1','support'),map(float,s))) for s in zip(*scores)],
                E2=float(np.where(valid, np.minimum(e, 2), 2).mean()),
                cap_cost={c:float(np.where(valid,np.minimum(e,c),c).mean()) for c in (1,2,5)},
                response_mae=float(v.mean()), response_rmse=float(np.sqrt(np.mean(v*v))),
                response_abs=quantiles(v), abs_ge_2=int((v>=2).sum()), abs_gt_2=int((v>2).sum()),
                false_turn_frames=int(table[0,1:3].sum()), cpu_ms=quantiles(times),
                cpu_gt_33_3=int((times>33.3).sum()))


def audit(root):
    sys.path.insert(0, str(root))
    from neural_benchmark import interval_rows

    data = root/'data'
    integrity = capture_audit(data)
    results = data/'neural-final'
    original = json.loads((results/'report.json').read_text(encoding='utf-8'))
    keys = original['selection']['thresholds']
    clips = defaultdict(list)
    for r in read_csv(data/'neural-external-capture/manifest.csv'):
        if int(r['frame']):
            clips[r['episode']].append(r)
    recorded = {}
    for r in read_csv(results/'predictions.csv'):
        key = r['condition'], r['method'], r['episode'], int(r['frame'])
        assert key not in recorded
        recorded[key] = r
    assert len(recorded) == 36800 and len(clips) == 40 and len(keys) == 8

    y = np.array([[int(r['label']) for r in block] for block in clips.values()])
    truth = np.array([[float(r['yaw_step_deg']) for r in block] for block in clips.values()])
    sites = [int(block[0]['site']) for block in clips.values()]
    assert np.bincount(y.ravel()).tolist() == [680,120,120]
    names = tuple(clips)
    groups = {c:{} for c in CONDITIONS}
    runs_by_method = {}
    for m, cut in keys.items():
        arrays, timings, states, sources, gaps, cases = [], [], [], [], [], {}
        for c in CONDITIONS:
            rows = [[recorded[c,m,ep,i] for i in range(1,24)] for ep in names]
            lookup = lambda col, typ: np.array([[typ(r[col]) for r in seq] for seq in rows])
            assert np.array_equal(lookup('true',int),y) and np.array_equal(lookup('true_deg',float),truth)
            a,p,t = lookup('yaw_deg',float),lookup('prediction',int),lookup('latency_ns',int)/1e6
            reason, gap = lookup('source',str),lookup('gap',int)
            assert np.array_equal(p, labels(a,cut)) and np.all(t>0)
            assert np.array_equal(gap>0,reason=='observation') and np.array_equal(p==3,reason=='abstain')
            groups[c][m] = [(seq,None) for seq in a]
            cases[c] = metric(a,p,y,truth,t)
            cases[c]['event'] = events(y,p)
            old = original['conditions'][c][m]
            assert np.isclose(cases[c]['E2'],old['penalized_mae']) and cases[c]['confusion']==old['confusion']
            assert cases[c]['event']['original_detected']==old['detected']
            arrays.append(a); states.append(p); timings.append(t); sources.append(reason); gaps.append(gap)
        a,p,t,reason,gap = map(np.asarray,(arrays,states,timings,sources,gaps))
        all_y, target = np.broadcast_to(y,a.shape), np.broadcast_to(truth,a.shape)
        aggregate = metric(a,p,all_y,target,t)
        aggregate['pooled_macro_f1'] = aggregate['macro_f1']
        aggregate['macro_f1'] = float(np.mean([x['macro_f1'] for x in cases.values()]))
        aggregate['fixed035_f1'] = float(np.mean([f1(confusion(y,labels(x,.35))).mean() for x in a]))
        orig = original['aggregate'][m]
        for field,current in [('macro_f1',aggregate['macro_f1']),('coverage',aggregate['coverage']),('penalized_mae',aggregate['E2']),
                              ('fixed035_f1',aggregate['fixed035_f1']),('p95_ms',aggregate['cpu_ms']['p95']),('clean_p95_ms',cases['clean']['cpu_ms']['p95'])]:
            assert np.isclose(orig[field],current,rtol=1e-10), (m,field)
        recovery = []
        for c,j,i in np.argwhere(gap>1):
            n = gap[c,j,i]
            recovery.append(abs(a[c,j,i]*n-truth[j,i-n+1:i+1].sum()))
        categories = {'fresh':gap==1, 'recovery':gap>1, 'hold':reason=='hold','abstain':reason=='abstain'}
        timelines = {}
        for name, mask in categories.items():
            v = abs(a[mask]-target[mask]); observed = v[np.isfinite(v)]
            timelines[name] = dict(n=int(mask.sum()), cpu_ms=quantiles(t[mask]),
                                   response_frame_mae=float(observed.mean()) if len(observed) else None,
                                   frame_E2=float(np.where(np.isfinite(v),np.minimum(v,2),2).mean()))
        timelines['recovery']['summed_interval_mae'] = float(np.mean(recovery))
        runs_by_method[m] = dict(conditions=cases, aggregate=aggregate, timeline=timelines)

    all_records = {m:np.stack([np.stack([v[0] for v in groups[c][m]]) for c in CONDITIONS]) for m in keys}
    common = np.logical_and.reduce([np.isfinite(x) for x in all_records.values()]); target = np.broadcast_to(truth,common.shape)
    for m,a in all_records.items():
        runs_by_method[m]['common_response_n'] = int(common.sum())
        runs_by_method[m]['common_response_mae'] = float(abs(a[common]-target[common]).mean())
    episode_list = [dict(site=k) for k in sites]
    paired = {m:interval_rows(groups,episode_list,m,'fusion',keys,y,truth)
              for m in ('dense_cnn_gru','fast_gru','learned_residual','planar')}
    for key,value in original['paired_vs_cnn_gru'].items():
        np.testing.assert_allclose(paired['dense_cnn_gru'][key],value,atol=1e-10,rtol=1e-10)
    def site_difference(mask):
        def values(m):
            a=all_records[m][:,mask]
            avg_f1=np.mean([f1(confusion(y[mask],labels(x,keys[m]))).mean() for x in a])
            e2=np.where(np.isfinite(a),np.minimum(abs(a-truth[mask]),2),2).mean()
            return avg_f1,e2
        baseline,proposed=map(values,('dense_cnn_gru','fusion'))
        return dict(f1_increase=float(proposed[0]-baseline[0]),E2_decrease=float(baseline[1]-proposed[1]))
    by_site = {i:dict(site_only=site_difference(np.asarray(sites)==i), leave_out=site_difference(np.asarray(sites)!=i))
               for i in sorted(set(sites))}
    sample = recorded['clean','fusion','s20_mixed_right',15]
    return dict(integrity=integrity, source=dict(predictions_sha256=sha256((results/'predictions.csv').read_bytes()).hexdigest(),
                n_records=len(recorded),clips=len(clips),conditions=len(CONDITIONS),class_counts=[680,120,120]),
                comparison=runs_by_method, paired_baseline_to_fusion=paired, site_sensitivity=by_site,sample_figure7=sample)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path.cwd())
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    output = audit(args.root.resolve())
    args.out.write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print('Verified',output['source']['n_records'],'predictions and all manifest images.')
