"""Two site-partitioned GPU queues. Pilot precedes the full core sweep."""
import sys
import os
import subprocess
import shutil
import json
import time
import fcntl
from pathlib import Path

ROOT=Path('/home/aicode/sherwin/TSFM')
OUT=ROOT/'results/jj26_test365_96to15_20261015'
OUT.mkdir(parents=True,exist_ok=True)
gpu=int(sys.argv[1])
lock=open(OUT/f'gpu{gpu}.lock','w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONNOUSERSITE='1')
py='/home/aicode/miniconda3/envs/tsfm/bin/python'
sites=[['PC302C','PC302','TC201','TI222','TZT_104B'],['FT350','LCA201A','PDT111','TI111','TRA007']][gpu]
pilot=[(sites[0],ratio,2021) for ratio in [.01,.1,1.]]
sweep=[(s,ratio,seed) for seed in [2021,2022,2023] for ratio in [.01,.05,.1,.25,.5,1.] for s in sites]
jobs=list(dict.fromkeys(pilot+sweep))
for index,(site,ratio,seed) in enumerate(jobs):
    if shutil.disk_usage(ROOT).free < 60*1024**3:
        raise RuntimeError('Below 60 GiB free; queue stops without deleting anything')
    status=dict(gpu=gpu,pid=os.getpid(),pair=index+1,total_pairs=len(jobs),site=site,ratio=ratio,seed=seed,time=time.time())
    (OUT/f'queue_gpu{gpu}_status.json').write_text(json.dumps(status,indent=2))
    for view in ['raw','diff']:
        log=OUT/f'{site}_r{ratio:g}_s{seed}_{view}.log'
        with log.open('a') as f:
            subprocess.run([py,'-u',str(ROOT/'scripts/jj26_runner_20261015.py'),'--site',site,
                '--ratio',str(ratio),'--seed',str(seed),'--view',view],env=env,cwd=ROOT,
                stdout=f,stderr=subprocess.STDOUT,check=True)
    subprocess.run([py,'-u',str(ROOT/'scripts/jj26_evaluate_20261015.py'),site,str(ratio),str(seed)],
                   env=env,cwd=ROOT,check=True)
(OUT/f'queue_gpu{gpu}_done.json').write_text(json.dumps(dict(completed=time.time())))
