"""Isolated JJ26 Timer-XL experiment; run from the TSFM repository root."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

ROOT = Path('/home/aicode/sherwin/TSFM')
DATA = Path('/home/aicode/sherwin/dataset/JJ26/JJ26_10sites_test365_cleaned_dataset')
OUT = ROOT / 'results/jj26_test365_96to15_20261015'
sys.path.insert(0, str(ROOT))
from models.timer_xl import Model

L, H = 96, 15

def save_json(path, value):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)

def segments(ids):
    edges = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
    return list(zip(edges[:-1], edges[1:]))

def starts_between(ids, lo=0, hi=None):
    hi = len(ids) if hi is None else hi
    parts = [np.arange(max(a, lo), min(b, hi)-L-H+1, dtype=np.int64)
             for a, b in segments(ids) if min(b, hi)-max(a, lo) >= L+H]
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)

def train_selection(ids, ratio, seed):
    # One fixed, permuted list of within-day window blocks; all ratios nested.
    blocks = []
    for a, b in segments(ids):
        for lo in range(int(a), int(b), 1440):
            hi = min(lo+1440, int(b))
            if hi-lo >= L+H:
                blocks.append(np.arange(lo, hi-L-H+1, dtype=np.int64))
    order = np.random.default_rng(seed).permutation(len(blocks))
    ranked = np.concatenate([blocks[i] for i in order])
    n = max(1, int(len(ranked)*ratio))
    starts = np.sort(ranked[:n])
    cover = np.zeros(len(ids)+1, dtype=np.int64)
    np.add.at(cover, starts, 1)
    np.add.at(cover, starts+L+H, -1)
    rows = np.flatnonzero(np.cumsum(cover[:-1]) > 0)
    return starts, rows, len(ranked)

def read_split(site, split):
    p = DATA / site
    a = np.load(p/f'{split}.npy', mmap_mode='r')
    ids = np.load(p/f'{split}_segment_ids.npy')
    assert len(a) == len(ids) and np.isfinite(a).all()
    # Timer covariate attention expects target last; source target is first.
    a = np.asarray(a[:, list(range(1, a.shape[1]))+[0]], dtype=np.float32)
    return a, ids

def transform(a, ids, view):
    if view == 'raw':
        return a.copy()
    d = np.zeros_like(a)
    d[1:] = a[1:]-a[:-1]
    d[1:][ids[1:] != ids[:-1]] = 0
    return d

class Windows(Dataset):
    def __init__(self, raw, ids, starts, view, mean, std):
        self.raw, self.starts, self.view = raw, starts, view
        self.x = (transform(raw, ids, view)-mean)/std
        self.mean, self.std = mean, std
    def __len__(self):
        return len(self.starts)
    def __getitem__(self, j):
        s = int(self.starts[j])
        x = self.x[s:s+L].copy()
        if self.view == 'diff':
            # Strict 96-point history: no difference referencing point s-1.
            x[0] = -self.mean/self.std
        return x, self.x[s+L:s+L+H, -1].copy(), self.raw[s+L-1, -1]

def loader(ds, batch, shuffle=False):
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=2,
                      pin_memory=True, persistent_workers=True)

def model_new(device):
    cfg = SimpleNamespace(input_token_len=96, output_token_len=96, d_model=1024,
        d_ff=2048, n_heads=8, e_layers=8, dropout=0.1, activation='relu',
        output_attention=False, covariate=True, flash_attention=False, use_norm=True)
    model = Model(cfg)
    state = torch.load(ROOT/'checkpoint.pth', map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device)

def valid_loss(model, dl, device):
    total = count = 0
    model.eval()
    with torch.no_grad():
        for x, y, _ in dl:
            p = model(x.to(device), None, None)[:, :H, -1]
            loss = (p-y.to(device)).square().sum().item()
            assert np.isfinite(loss)
            total += loss
            count += y.numel()
    return total/count

def predict(model, ds, device, batch, path):
    pred = np.lib.format.open_memmap(path, mode='w+', dtype='float32', shape=(len(ds), H))
    pos = 0
    model.eval()
    t = time.time()
    with torch.no_grad():
        for x, _, anchor in loader(ds, batch):
            p = model(x.to(device), None, None)[:, :H, -1].cpu().numpy()
            p = p*ds.std[-1]+ds.mean[-1]
            if ds.view == 'diff':
                p = np.cumsum(p, axis=1)+anchor.numpy()[:, None]
            assert np.isfinite(p).all()
            pred[pos:pos+len(p)] = p
            pos += len(p)
            if pos % (batch*200) == 0:
                print('inference', path.name, pos, '/', len(ds), flush=True)
    pred.flush()
    truth = ds.raw[ds.starts[:, None]+L+np.arange(H), -1]
    err = np.asarray(pred, dtype=np.float64)-truth
    metrics = dict(windows=len(ds), mae=float(np.abs(err).mean()),
                   rmse=float(np.sqrt(np.square(err).mean())), seconds=time.time()-t)
    np.save(path.with_name(path.stem+'_starts.npy'), ds.starts)
    del pred
    return metrics

def run(args):
    torch.set_num_threads(4)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    device = 'cuda:0'
    tag = f'{args.site}_r{args.ratio:g}_s{args.seed}_{args.view}'
    dest = OUT/tag
    dest.mkdir(parents=True, exist_ok=True)
    if (dest/'complete.json').exists():
        print('SKIP completed', tag, flush=True); return
    train, tids = read_split(args.site, 'train')
    starts, rows, full_n = train_selection(tids, args.ratio, args.seed)
    # Fit only the selected raw-row budget, including labels needed for training.
    values = transform(train, tids, args.view)
    if args.view == 'diff':
        allowed = np.zeros(len(train), bool); allowed[rows] = True
        fit_rows = rows[(rows > 0) & allowed[np.maximum(rows-1, 0)]]
        fit_rows = fit_rows[tids[fit_rows] == tids[fit_rows-1]]
    else:
        fit_rows = rows
    mean = values[fit_rows].mean(axis=0, dtype=np.float64).astype('float32')
    std = values[fit_rows].std(axis=0, dtype=np.float64).astype('float32')
    std[std < 1e-8] = 1
    del values
    val, vids = read_split(args.site, 'val')
    mid = len(val)//2
    vs = starts_between(vids, 0, mid)
    cs = starts_between(vids, mid, len(val))
    assert len(vs) and len(cs) and vs[-1]+L+H <= cs[0]
    train_ds = Windows(train, tids, starts, args.view, mean, std)
    val_ds = Windows(val, vids, vs, args.view, mean, std)
    manifest = dict(site=args.site, ratio=args.ratio, seed=args.seed, view=args.view,
        input_steps=L, forecast_steps=H, native_output_token=96, data=str(DATA),
        train_windows=len(starts), full_train_windows=full_n, accessed_train_rows=len(rows),
        validation_windows=len(vs), calibration_windows=len(cs), validation_split_row=mid,
        learning_rate=5e-6, epochs=args.epochs, patience=3, batch_size=args.batch,
        ratio_definition='nested valid windows inside daily blocks; all history, not fault-only',
        preprocessing='existing offline cleaned targets; no extra smoothing',
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    save_json(dest/'manifest.json', manifest)
    np.savez(dest/'selection_scaler.npz', starts=starts, scaler_rows=fit_rows, mean=mean, std=std)
    print('START', tag, manifest, flush=True)
    model = model_new(device)
    checkpoint = dest/'checkpoint.pth'
    if not (dest/'trained.json').exists():
        opt = torch.optim.Adam(model.parameters(), lr=5e-6)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-8)
        dl = loader(train_ds, args.batch, True)
        vd = loader(val_ds, args.batch)
        best = float('inf'); stale = 0; history = []
        for epoch in range(args.epochs):
            model.train(); sums = count = 0; t = time.time()
            for x, y, _ in dl:
                opt.zero_grad(set_to_none=True)
                p = model(x.to(device), None, None)[:, :H, -1]
                loss = torch.nn.functional.mse_loss(p, y.to(device))
                if not torch.isfinite(loss): raise RuntimeError('nonfinite training loss')
                loss.backward(); opt.step()
                sums += loss.item()*len(x); count += len(x)
            vl = valid_loss(model, vd, device)
            record = dict(epoch=epoch+1, train_mse=sums/count, validation_mse=vl, seconds=time.time()-t)
            history.append(record); print('EPOCH', record, flush=True)
            save_json(dest/'history.json', history)
            if vl < best:
                best = vl; stale = 0
                torch.save(model.state_dict(), dest/'checkpoint.tmp')
                (dest/'checkpoint.tmp').replace(checkpoint)
            else: stale += 1
            scheduler.step()
            if stale >= 3: break
        save_json(dest/'trained.json', dict(best_validation_mse=best, epochs=len(history)))
        del opt, dl, vd
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    metrics = {}
    for name, arr, ids, ss in [('cal', val, vids, cs)]:
        metrics[name] = predict(model, Windows(arr, ids, ss, args.view, mean, std), device, args.batch, dest/f'{name}_pred.npy')
    # First test access happens only after model selection has finished.
    test, testids = read_split(args.site, 'test')
    ts = starts_between(testids)
    metrics['test'] = predict(model, Windows(test, testids, ts, args.view, mean, std), device, args.batch, dest/'test_pred.npy')
    save_json(dest/'complete.json', metrics)
    print('COMPLETE', tag, metrics, flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--site', required=True)
    p.add_argument('--ratio', type=float, required=True)
    p.add_argument('--seed', type=int, default=2021)
    p.add_argument('--view', choices=['raw', 'diff'], required=True)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch', type=int, default=32)
    run(p.parse_args())
