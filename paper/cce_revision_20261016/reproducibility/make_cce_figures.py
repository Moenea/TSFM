from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT=Path('cce_submission/figures'); OUT.mkdir(parents=True,exist_ok=True)
A=json.loads(Path('source/audit_results.json').read_text())
D=pd.read_csv('source/results/budget_v2/main.csv')
R=['r0p01','r0p05','r0p1','r0p25','r0p5','r1p0']; X=[1,5,10,25,50,100]
ST={'union':('Union','#174a8b','o'),'raw':('Timer-XL raw','#49825f','s'),
 'diff':('Timer-XL diff','#c66b27','^'),'diff2':('Timer-XL diff2','#8056a0','v'),
 'Time-MoE':('Time-MoE','#777777','D'),'Sundial':('Sundial','#a2926b','p'),
 'STAConvBiLSTM':('STA-ConvBiLSTM','#a55555','x'),'TCNTransformer':('TCN-Transformer','#4d929d','+')}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
 'axes.spines.right':False,'pdf.fonttype':42,'savefig.facecolor':'white'})
def save(fig,name):
 fig.savefig(OUT/f'{name}.png',dpi=300,bbox_inches='tight')
 fig.savefig(OUT/f'{name}.pdf',bbox_inches='tight'); plt.close(fig)
def curves(ax,metric,scale=1,keys=None):
 for k in keys or ST:
  lab,c,m=ST[k]; v=D[D.mdl==k].set_index('rt').loc[R,metric].values*scale
  ax.plot(X,v,label=lab,color=c,marker=m,lw=2 if k=='union' else 1.2,ms=5)
 ax.set_xscale('log'); ax.set_xticks(X,[str(x) for x in X]); ax.set_xlabel('Training windows used (%)')
 ax.grid(alpha=.2)
def box(ax,x,y,w,h,text,color='#edf2f7'):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.01',fc=color,ec='#3c4858',lw=.8))
 ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=9)
def arrow(ax,a,b): ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,lw=1,color='#3c4858'))
fig,ax=plt.subplots(figsize=(9,4.4));ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
box(ax,.02,.40,.18,.22,'Training runs 1–7\nNested subsets\n1–100% of windows')
box(ax,.30,.70,.25,.17,'Raw view\nIndependent Timer-XL\nadaptation')
box(ax,.30,.40,.25,.17,'First-difference view\nAdaptation +\nanchored summation')
box(ax,.30,.10,.25,.17,'Second-difference view\nDiagnostic ablation', '#f3f3f3')
for y in [.785,.485,.185]: arrow(ax,(.20,.51),(.29,y))
box(ax,.65,.66,.31,.22,'Calibration runs 11–17\nSelect margins under an empirical\npre-onset false-alarm budget')
arrow(ax,(.55,.785),(.64,.77));arrow(ax,(.55,.485),(.64,.70))
box(ax,.65,.25,.31,.23,'Held-out runs 9–10 and 18–27\nRaw OR diff alarm decision\nWindow recall; pre-onset FAR\nand all-clean FAR')
arrow(ax,(.805,.66),(.805,.49))
ax.text(.02,.94,'Same pretrained initialization; separate parameters for each view',fontsize=11,weight='bold')
ax.text(.02,.015,'Run 8 selects checkpoints. Test observations do not select alarm margins.',fontsize=9)
save(fig,'fig1_framework')

fig,ax=plt.subplots(figsize=(7.2,3.5));y=np.asarray(A['trajectory']['y']);t=np.arange(len(y))*3/60
ax.plot(t,y,color='#253b50',lw=.8);ax.axhspan(A['low'],A['high'],color='#6b9c70',alpha=.12)
for z in [A['low'],A['high']]:ax.axhline(z,color='#b74d45',ls='--',lw=1)
al=np.asarray(A['trajectory']['alarm']);j=np.flatnonzero(al)[0];ax.axvline(t[j],color='#174a8b',ls=':')
ax.annotate('First confirmed alarm',xy=(t[j],y[j]),xytext=(t[j]+5,.255),arrowprops={'arrowstyle':'->'},fontsize=9)
ax.set(xlabel='Time (h)',ylabel='XMEAS10 (source-data units)',title='Held-out Run 10, IDV13 at magnitude 25')
save(fig,'fig2_trajectory')

fig,axs=plt.subplots(1,2,figsize=(10,3.8))
for ax,z,tag in zip(axs,A['examples'],['(a)','(b)']):
 tx=np.arange(-19,1)*3;tf=np.arange(1,6)*3
 ax.plot(np.r_[tx,tf],z['history']+z['truth'],'k.-',label='Observed',lw=1.2)
 for v,k in [('raw',0),('diff',1)]:
  ax.plot(np.r_[0,tf],np.r_[z['history'][-1],z[v]],color=ST[v][1],marker=ST[v][2],label=ST[v][0])
  if z['deltas'][k]>0:ax.axhline(A['high']+z['deltas'][k],color=ST[v][1],ls=':',lw=1)
 ax.axhspan(A['low'],A['high'],color='#6b9c70',alpha=.10)
 for lim in [A['low'],A['high']]:ax.axhline(lim,color='#b74d45',ls='--',lw=.9)
 ax.axvline(0,color='#666',lw=.7)
 conf=np.flatnonzero(z['confirmed']);ax.scatter(tf[conf[0]],z['truth'][conf[0]],marker='*',s=100,c='#174a8b',label='Confirmed alarm')
 ax.set_title(f"{tag} {z['catcher']} alone triggers the union",fontsize=10)
 ax.set_xlabel('Minutes relative to decision time');ax.legend(fontsize=7,loc='best')
axs[0].set_ylabel('XMEAS10 (source-data units)');fig.tight_layout();save(fig,'fig3_examples')

fig,ax=plt.subplots(figsize=(7.2,4.3));curves(ax,'recall',100)
u=[next(z for z in A['results'] if z['method']=='union' and z['ratio']==r) for r in R]
ax.fill_between(X,[z['recall_ci95'][0]*100 for z in u],[z['recall_ci95'][1]*100 for z in u],alpha=.12,color='#174a8b')
ax.set_ylabel('Window recall (%)');ax.set_ylim(0,100);ax.legend(ncol=2,fontsize=8);fig.tight_layout();save(fig,'fig4_recall')

fig,axs=plt.subplots(1,2,figsize=(10,3.9))
for ax,key,title in zip(axs,['FAR','FAR_allclean'],['(a) Before the first confirmed alarm','(b) All clean negative windows']):
 curves(ax,key,100,keys=['union','raw','diff','diff2','Time-MoE','Sundial','STAConvBiLSTM'])
 ax.set_title(title,fontsize=10);ax.set_ylabel('False prognosis rate (%)')
axs[0].axhline(1,color='#b74d45',ls='--',lw=1,label='Nominal budget (1%)')
axs[0].legend(ncol=2,fontsize=7);axs[1].legend(ncol=2,fontsize=7);fig.tight_layout();save(fig,'fig5_false_alarms')

fig,ax=plt.subplots(figsize=(7.2,3.8));curves(ax,'lead_min');ax.set_ylabel('Mean lead to confirmed onset (min)')
ax.set_ylim(9,15.3);ax.axhline(15,color='#777',ls=':',lw=1);ax.legend(ncol=2,fontsize=8);fig.tight_layout();save(fig,'fig6_lead')

fig,axs=plt.subplots(1,2,figsize=(10,4))
for fn,label,c in [('beta0p5','0.5%','#6688b1'),('main','1%','#174a8b'),('beta2','2%','#c66b27'),('delta0','No margin','#777777')]:
 d=pd.read_csv(f'source/results/budget_v2/{fn}.csv');q=d[d.mdl=='union'].set_index('rt').loc[R]
 axs[0].plot(q.FAR*100,q.recall*100,'o-',label=label,color=c,ms=4)
axs[0].set(xlabel='Pre-onset FAR (%)',ylabel='Window recall (%)',title='(a) Calibration budget sensitivity')
axs[0].legend(fontsize=8);axs[0].grid(alpha=.2)
curves(axs[1],'MSE_H_x1e3',keys=['raw','diff','diff2','Time-MoE','Sundial','STAConvBiLSTM','TCNTransformer'])
axs[1].set_ylabel('Forecast MSE × 1000');axs[1].set_title('(b) Individual forecast accuracy',fontsize=10)
axs[1].legend(fontsize=7,ncol=2);fig.tight_layout();save(fig,'fig7_sensitivity_accuracy')
print('Generated 7 figures as PNG and vector PDF')
