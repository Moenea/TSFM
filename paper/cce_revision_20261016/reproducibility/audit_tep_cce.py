"""Read-only forecast audit plus CPU-only reference forecasts for CCE revision."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
ROOT=Path('/home/aicode/sherwin/TSFM'); sys.path.insert(0,str(ROOT))
from scripts import prognosis_budget_eval as e
cfg=yaml.safe_load((ROOT/'setting/bm_budget_v2.yaml').read_text())
p=dict(cfg['params']); lim=pd.read_csv(ROOT/p['limit_csv_path'],index_col=0)
p['high']=float(lim.loc[p['target']].iloc[1]); p['low']=float(lim.loc[p['target']].iloc[2])
cal=e.Split(cfg['cal'],p,5,10,3); test=e.Split(cfg['test'],p,5,10,3)
out=ROOT/'paper/cce_revision_20261016'; out.mkdir(exist_ok=True)
main=pd.read_csv(ROOT/'results/budget_v2/main.csv')
counts=[]; results=[]; comparisons={}; example_data={}
rng=np.random.default_rng(20261016); boot=rng.integers(0,12,(5000,12))
def evaluate(name,rt,pc,pt):
 sc=[e.exceedance(x,p['high'],p['low']) for x in pc]
 st=[e.exceedance(x,p['high'],p['low']) for x in pt]
 ds=e.allocate(sc,cal,.01,safety=.8)
 a=np.any([x>d for x,d in zip(st,ds)],axis=0)
 met=e.score_metrics(a,test,3.)
 met.update(method=name,ratio=rt,deltas=ds)
 per=[]
 for f in range(12):
  idx=test.fidx==f
  per.append([int((a & test.pos & idx).sum()),int((test.pos & idx).sum()),
              int((a & test.neg_pre & idx).sum()),int((test.neg_pre & idx).sum()),
              int((a & test.neg_all & idx).sum()),int((test.neg_all & idx).sum())])
 per=np.asarray(per); sums=per[boot].sum(axis=1)
 for j,key in [(0,'recall'),(2,'FAR'),(4,'FAR_allclean')]:
  ok=sums[:,j+1]>0; vals=sums[ok,j]/sums[ok,j+1]
  met[key+'_ci95']=np.quantile(vals,[.025,.975]).tolist()
  if key=='recall': comparisons[(name,rt)]=vals
 met['per_run_counts']=per.tolist()
 if len(pt)==1: met['MSE_H_x1e3']=float(np.square(pt[0]-test.true_H).mean()*1000)
 known=main[(main.mdl==name)&(main.rt==rt)]
 if len(known):
  for key in ['recall','FAR','FAR_allclean','lead_min']:
   assert np.isclose(met[key],float(known.iloc[0][key]),atol=1e-10),(name,rt,key)
 results.append(met)
 return a,ds
for m in cfg['methods']:
 name,rt=m['name'].split('||')
 if name not in ['union','raw','diff','diff2','Time-MoE','Sundial','STAConvBiLSTM','TCNTransformer','DiPCALSTM','CNNLSTM','LSTMGRU']: continue
 pc=[e.load_pred(ROOT/'results'/f'{d}_cal25',5) for d in m['members']]
 pt=[e.load_pred(ROOT/'results'/f'{d}_test12',5) for d in m['members']]
 a,ds=evaluate(name,rt,pc,pt)
 if rt=='r0p01' and name in ['raw','diff','union']:
  example_data[name]={'pred':pt,'alarm':a,'deltas':ds}
 print('checked',name,rt,flush=True)
def simple(sp,mode):
 anchor=sp.series[sp.ws-1]
 if mode=='Persistence': return np.repeat(anchor[:,None],5,axis=1)
 x=np.arange(10,dtype=float); x-=x.mean()
 history=sp.series[sp.ws[:,None]-10+np.arange(10)]
 slope=(history@x)/(x@x)
 return anchor[:,None]+slope[:,None]*np.arange(1,6)
for name in ['Persistence','LocalLinear10']:
 evaluate(name,'none',[simple(cal,name)],[simple(test,name)])
paired=[]
for rt in e.RATIOS:
 for base in ['raw','diff','Time-MoE','Sundial','STAConvBiLSTM','TCNTransformer','LocalLinear10']:
  d=comparisons['union',rt]-comparisons[base,'none' if base=='LocalLinear10' else rt]
  paired.append(dict(ratio=rt,baseline=base,recall_difference_ci95=np.quantile(d,[.025,.975]).tolist()))
examples=[]
for want in ['raw','diff']:
 other='diff' if want=='raw' else 'raw'
 # Use UNION member margins, not standalone margins, when choosing complementary cases.
 preds=example_data['union']['pred']; ds=example_data['union']['deltas']
 ar=e.exceedance(preds[0],p['high'],p['low'])>ds[0]
 ad=e.exceedance(preds[1],p['high'],p['low'])>ds[1]
 mask=test.pos & (ar & ~ad if want=='raw' else ad & ~ar)
 ix=np.flatnonzero(mask); gi=int(ix[0]); s=int(test.ws[gi]); f=int(test.fidx[gi])
 examples.append(dict(catcher=want,run=cfg['test'][f],origin_sample=int(s-test.off[f]),
     history=test.series[s-20:s].tolist(),truth=test.true_H[gi].tolist(),
     raw=preds[0][gi].tolist(),diff=preds[1][gi].tolist(),
     confirmed=test.alarm[s:s+5].astype(int).tolist(),deltas=ds))
report=dict(results=results,paired=paired,bootstrap=dict(replicates=5000,seed=20261016,unit='held-out run',fixed_models_and_calibration=True),
 high=p['high'],low=p['low'],cal_description=cal.describe(),test_description=test.describe(),examples=examples,
 trajectory=dict(run=cfg['test'][1],y=test.series[test.off[1]:test.off[2]].tolist(),alarm=test.alarm[test.off[1]:test.off[2]].astype(int).tolist()))
(out/'audit_results.json').write_text(json.dumps(report,indent=2,allow_nan=True))
print('SAVED',out/'audit_results.json')
