import os, json, time, argparse
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import LogisticRegression
from iti_common import DATASETS, HERE, SEED, K_DEFAULT, TRAIN_VAL_RATIO, CV_FOLDS, models, windows, load_scan, head_cfg, correct_pool, hard_pool, probe_text, fold_of

def capture_heads(model, enc, layers, n_heads, head_dim):
    caps, hooks = ({}, [])
    for l in layers:
        attn = model.model.layers[l].self_attn

        def mk(li):

            def fn(module, args):
                x = args[0]
                caps[li] = x[0, -1, :].detach().float().cpu().view(n_heads, head_dim).clone()
                return None
            return fn
        hooks.append(attn.o_proj.register_forward_pre_hook(mk(l)))
    try:
        with torch.no_grad():
            model(**enc)
    finally:
        for h in hooks:
            h.remove()
    return caps

def collect_activations(model, tok, data, layers, n_heads, head_dim, dev):
    acts = {l: [] for l in layers}
    y = []
    for text, label in data:
        enc = tok(text, return_tensors='pt', add_special_tokens=True).to(dev)
        caps = capture_heads(model, enc, layers, n_heads, head_dim)
        for l in layers:
            acts[l].append(caps[l])
        y.append(label)
    A = {l: torch.stack(acts[l], dim=0) for l in layers}
    return (A, np.array(y))

def train_fold(model, tok, data, layers, n_heads, head_dim, dev, K, rng):
    A, y = collect_activations(model, tok, data, layers, n_heads, head_dim, dev)
    N = len(y)
    idx = rng.permutation(N)
    n_val = max(1, int(round(N / (TRAIN_VAL_RATIO + 1))))
    val_idx, tr_idx = (idx[:n_val], idx[n_val:])
    selected = []
    for l in layers:
        Al = A[l].numpy()
        for h in range(n_heads):
            Xtr = Al[tr_idx, h, :]
            Xva = Al[val_idx, h, :]
            ytr, yva = (y[tr_idx], y[val_idx])
            if len(np.unique(ytr)) < 2 or len(np.unique(yva)) < 2:
                continue
            clf = LogisticRegression(C=1.0, max_iter=1000)
            clf.fit(Xtr, ytr)
            acc = float(clf.score(Xva, yva))
            selected.append((l, h, acc, clf.coef_[0].astype(np.float32)))
    if not selected:
        raise RuntimeError('no valid (l,h) probe trained')
    selected.sort(key=lambda x: x[2], reverse=True)
    top = selected[:K]
    out_heads = []
    for l, h, acc, w in top:
        theta = w / (np.linalg.norm(w) + 1e-08)
        Al = A[l].numpy()
        proj = Al[tr_idx, h, :] @ theta
        sigma = float(np.std(proj))
        out_heads.append({'layer': int(l), 'head': int(h), 'val_acc': acc, 'theta': theta.tolist(), 'sigma': sigma})
    accs = [t[2] for t in top]
    return {'heads': out_heads, 'top_acc_mean': float(np.mean(accs)), 'top_acc_max': float(np.max(accs)), 'n_train': int(len(tr_idx)), 'n_val': int(len(val_idx)), 'n_heads_scanned': len(selected)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='cf', choices=list(DATASETS))
    ap.add_argument('--model', required=True)
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--K', type=int, default=K_DEFAULT)
    ap.add_argument('--max-probe', type=int, default=0, help='smoke：每类最多 N 条')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    ds = args.dataset
    dev = f'cuda:{args.gpu}'
    t0 = time.time()
    rng = np.random.RandomState(SEED)
    torch.manual_seed(SEED)
    if args.model not in models(ds):
        raise SystemExit(f'--model 必须属于 {ds}: {list(models(ds))}')
    scan = load_scan(ds, args.model)
    pos = correct_pool(ds, scan['records'])
    hard = hard_pool(ds, scan['records'])
    if args.max_probe:
        pos, hard = (pos[:args.max_probe], hard[:args.max_probe])
    data = [(probe_text(r, True), 1) for r in pos] + [(probe_text(r, False), 0) for r in hard]
    cids = [r['case_id'] for r in pos] + [r['case_id'] for r in hard]
    tok = AutoTokenizer.from_pretrained(models(ds)[args.model])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(models(ds)[args.model], torch_dtype=torch.float16, device_map={'': dev})
    model.eval()
    n_layers, n_heads, head_dim = head_cfg(model)
    layers = list(range(n_layers))
    print('=' * 100)
    print(f'ITI probe  ds={ds} model={args.model}  L={n_layers} heads={n_heads} head_dim={head_dim}  K={args.K}  probe n={len(data)} (pos={len(pos)}/neg={len(hard)})  folds={CV_FOLDS}')
    print('=' * 100)
    folds = [fold_of(cid) for cid in cids]
    metas = []
    for f in range(CV_FOLDS):
        tr_data = [d for d, ff in zip(data, folds) if ff != f]
        meta = train_fold(model, tok, tr_data, layers, n_heads, head_dim, dev, args.K, rng)
        meta['fold'] = f
        meta['n_train_pool'] = len(tr_data)
        out_pre = args.out or os.path.join(HERE, f'probe_{ds}_{args.model}_fold{f}')
        path = out_pre if out_pre.endswith('.json') else out_pre + '.json'
        json.dump({'dataset': DATASETS[ds]['name'], 'dataset_key': ds, 'model': args.model, 'n_layers': n_layers, 'n_heads': n_heads, 'head_dim': head_dim, 'K': args.K, 'cv_folds': CV_FOLDS, 'fold': f, **meta}, open(path, 'w'), indent=1, ensure_ascii=False)
        metas.append(meta)
        print(f'  [fold {f}] n_train={meta['n_train']} n_val={meta['n_val']}  top-acc mean={meta['top_acc_mean']:.3f} max={meta['top_acc_max']:.3f}  top heads={[(h['layer'], h['head']) for h in meta['heads'][:5]]}  Saved: {path}')
    meta_all = train_fold(model, tok, data, layers, n_heads, head_dim, dev, args.K, rng)
    meta_all['fold'] = -1
    meta_all['n_train_pool'] = len(data)
    out_pre = args.out or os.path.join(HERE, f'probe_{ds}_{args.model}_all')
    path = out_pre if out_pre.endswith('.json') else out_pre + '.json'
    json.dump({'dataset': DATASETS[ds]['name'], 'dataset_key': ds, 'model': args.model, 'n_layers': n_layers, 'n_heads': n_heads, 'head_dim': head_dim, 'K': args.K, 'cv_folds': CV_FOLDS, 'fold': -1, **meta_all}, open(path, 'w'), indent=1, ensure_ascii=False)
    print(f'  [all]  top-acc mean={meta_all['top_acc_mean']:.3f}  Saved: {path}')
    print(f'Total: {time.time() - t0:.0f}s')
if __name__ == '__main__':
    raise SystemExit(main() or 0)
