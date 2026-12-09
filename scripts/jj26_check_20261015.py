import sys
sys.path.insert(0, '/home/aicode/sherwin/TSFM/scripts')
import jj26_runner_20261015 as r
import numpy as np
import torch

torch.set_num_threads(4)
ids = np.r_[np.zeros(3100, dtype=int), np.ones(3000, dtype=int)]
small, rows, n = r.train_selection(ids, .01, 2021)
large, _, _ = r.train_selection(ids, .1, 2021)
assert set(small) <= set(large)
all_s = r.starts_between(ids)
assert np.all(ids[all_s] == ids[all_s+r.L+r.H-1])
v = r.starts_between(ids, 0, 3050)
c = r.starts_between(ids, 3050)
assert max(v)+r.L+r.H <= min(c)
arr = np.stack([np.arange(len(ids)), 2*np.arange(len(ids))], axis=1).astype('float32')
ds = r.Windows(arr, ids, small, 'diff', np.zeros(2), np.ones(2))
x,y,anchor = ds[0]
assert np.all(x[0] == 0)
np.testing.assert_allclose(np.cumsum(y)+anchor, arr[small[0]+96:small[0]+111,-1])
model = r.model_new('cuda:0')
for site in ['PC302C', 'FT350']:
    a, ids = r.read_split(site,'train')
    s, rows, n = r.train_selection(ids, .01, 2021)
    for view in ['raw','diff']:
        d = r.transform(a,ids,view)
        mean=d[rows].mean(0); std=d[rows].std(0); std[std<1e-8]=1
        ds=r.Windows(a,ids,s,view,mean,std)
        x,y,_=next(iter(r.loader(ds,2)))
        model.zero_grad(set_to_none=True)
        out=model(x.cuda(),None,None)[:,:15,-1]
        loss=(out-y.cuda()).square().mean()
        loss.backward()
        assert out.shape==(2,15) and torch.isfinite(loss)
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        print('PASS',site,view,'windows',len(s),'loss',loss.item(),flush=True)
print('ALL CHECKS PASSED',flush=True)
