"""JJ26 alarm evaluation: held-out calibration, fixed equal union allocation."""
import sys
from pathlib import Path
import json
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import jj26_runner_20261015 as r

def limits(site):
    if site == 'PC302C': return .98, .85
    if site == 'FT350': return 38000., 10000.
    rows = json.loads(Path('/home/aicode/sherwin/dataset/JJ26/html/remaining8_summary.json').read_text())
    entry = next(x for x in rows if x['site'] == site)
    return float(entry['high']), float(entry['low'])

def truth(site, split, starts, k):
    a, ids = r.read_split(site, split)
    high, low = limits(site)
    y = a[:, -1]; oob = (y > high) | (y < low)
    confirmed = np.zeros(len(y), bool)
    first = np.full(len(y), len(y), dtype=np.int64)
    events = []
    # Validation calibration uses ONLY its second half, including event history.
    lo = len(y)//2 if split == 'val' else 0
    for aa, b in r.segments(ids):
        aa = max(aa, lo)
        if aa >= b: continue
        cs = np.r_[0, np.cumsum(oob[aa:b], dtype=np.int64)]
        end = np.arange(aa+k-1, b)
        confirmed[end] = cs[end-aa+1]-cs[end-aa+1-k] == k
        seg = confirmed[aa:b]
        ev = np.flatnonzero(seg & ~np.r_[False, seg[:-1]])+aa
        events.extend(ev.tolist())
        first[aa:b] = ev[0] if len(ev) else b
    origins = starts+r.L
    cs = np.r_[0, np.cumsum(oob, dtype=np.int64)]
    clean = cs[origins]-cs[origins-30] == 0
    ca = np.r_[0, np.cumsum(confirmed, dtype=np.int64)]
    positive = ca[origins+r.H]-ca[origins] > 0
    return dict(origins=origins, clean=clean, pos=positive & clean,
                neg=(~positive) & clean, neg_pre=clean & (origins+r.H-1 < first[origins]), events=events)

def score(pred, high, low):
    return np.maximum(pred-high, low-pred).max(axis=1)

def margin(scores, beta):
    n = len(scores)
    if not n: return None
    rank = int(np.ceil((n+1)*(1-beta)))
    if rank > n: return float('inf')
    return max(0., float(np.partition(scores, rank-1)[rank-1]))

def metrics(alarm, t):
    def rate(mask): return float(alarm[mask].mean()) if mask.any() else None
    reachable = detected = 0; leads = []
    origins = t['origins']
    for ev in t['events']:
        left = np.searchsorted(origins, ev-r.H+1)
        right = np.searchsorted(origins, ev, side='right')
        eligible = t['clean'][left:right]
        if eligible.any(): reachable += 1
        hits = np.flatnonzero(eligible & alarm[left:right])
        if len(hits):
            detected += 1; leads.append(int(ev-origins[left+hits[0]]+1))
    return dict(recall=rate(t['pos']), FAR_pre_onset=rate(t['neg_pre']),
        FAR_all_clean=rate(t['neg']), positive_windows=int(t['pos'].sum()),
        normal_windows=int(t['neg'].sum()), pre_onset_windows=int(t['neg_pre'].sum()),
        confirmed_events=len(t['events']), reachable_events=reachable, anticipated_events=detected,
        event_recall=detected/reachable if reachable else None,
        mean_lead_minutes=float(np.mean(leads)) if leads else None)

def evaluate(site, ratio, seed):
    paths = [r.OUT/f'{site}_r{ratio:g}_s{seed}_{view}' for view in ['raw','diff']]
    if not all((p/'complete.json').exists() for p in paths): return
    high, low = limits(site)
    starts = {}
    scores = {}
    for split in ['cal','test']:
        s = [np.load(p/f'{split}_pred_starts.npy') for p in paths]
        assert np.array_equal(*s)
        starts[split] = s[0]
        scores[split] = [score(np.load(p/f'{split}_pred.npy', mmap_mode='r'),high,low) for p in paths]
    report = dict(site=site, ratio=ratio, seed=seed, high=high, low=low,
        nominal_budget=.01, calibration_safety=.8, clean_minutes=30,
        allocation='fixed equal Bonferroni: 0.004 per member; single models 0.008',
        calibration_population='all clean windows without confirmed alarms in next 15 minutes',
        note='Empirical held-out FAR; no time-series independence guarantee. PDT111 limits are reference values.',
        results=[])
    for k in [3, 1, 9]:
        cal = truth(site,'val',starts['cal'],k)
        test = truth(site,'test',starts['test'],k)
        if not cal['neg'].any():
            report['results'].append(dict(on_delay_minutes=k,status='no healthy calibration windows'))
            continue
        for name, members in [('raw',[0]),('diff',[1]),('union',[0,1])]:
            ds = [margin(scores['cal'][i][cal['neg']], .008/len(members)) for i in members]
            alarms = np.any([scores['test'][i]>d for i,d in zip(members,ds)],axis=0)
            ca = np.any([scores['cal'][i]>d for i,d in zip(members,ds)],axis=0)
            report['results'].append(dict(method=name,on_delay_minutes=k,
                margins=[d if np.isfinite(d) else 'infinity' for d in ds],
                calibration_FAR=float(ca[cal['neg']].mean()), **metrics(alarms,test)))
    r.save_json(r.OUT/f'{site}_r{ratio:g}_s{seed}_alarm.json',report)
    print('EVALUATED',site,ratio,seed,flush=True)

if __name__ == '__main__':
    evaluate(sys.argv[1],float(sys.argv[2]),int(sys.argv[3]))
