import os, json, time, argparse
from contextlib import contextmanager
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from iti_common import DATASETS, HERE, SEED, K_DEFAULT, ALPHA_DEFAULT, ALPHA_MAX, ALPHA_BISECT, ALPHA_GRID, DOSE_T_MULT, CV_FOLDS, KL_MAX, NO_OP_LEV, KEY, ARM, models, max_new, em_official, kl_of, load_scan, head_cfg, hard_pool, fold_of

@contextmanager
def head_intervention(model, spec, n_heads, head_dim, pos):
    hooks = []
    for li, interv in spec.items():
        attn = model.model.layers[li].self_attn

        def mk(interv):

            def fn(module, args):
                x = args[0]
                b, s, d = x.shape
                xh = x.view(b, s, n_heads, head_dim).clone()
                for h, delta in interv:
                    xh[0, pos, h, :] = xh[0, pos, h, :] + delta.to(xh.dtype)
                return (xh.view(b, s, d),) + tuple(args[1:])
            return fn
        hooks.append(attn.o_proj.register_forward_pre_hook(mk(interv)))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()

class _null:

    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False

def build_spec(probe, alpha, pred_pos, dev):
    bb = {}
    sum_s2 = 0.0
    for hd in probe['heads']:
        l, h = (int(hd['layer']), int(hd['head']))
        theta = torch.tensor(hd['theta'], dtype=torch.float32)
        sigma = float(hd['sigma'])
        sum_s2 += sigma * sigma
        delta = (alpha * sigma * theta).to(dev)
        bb.setdefault(l, []).append((h, delta))
    lev = float(alpha * alpha * sum_s2)
    return (bb, lev, float(sum_s2))

def forward_with(model, enc, spec, n_heads, head_dim, dev, pred_pos):
    cm = head_intervention(model, spec, n_heads, head_dim, pred_pos) if spec else _null()
    with cm:
        with torch.no_grad():
            return model(**enc).logits[0, -1, :].float()

def find_alpha_kl_scan(model, enc, probe, n_heads, head_dim, dev, pred_pos, lb, ct, ft, m_base, kl_max=KL_MAX, n_grid=ALPHA_GRID, hi=ALPHA_MAX):
    traj, best = ([], (0.0, 0.0, True))
    prev_kl, monotone = (None, True)
    for a in np.linspace(0.0, hi, n_grid):
        spec, _, _ = build_spec(probe, float(a), pred_pos, dev)
        li = forward_with(model, enc, spec, n_heads, head_dim, dev, pred_pos)
        kl, ok = kl_of(lb, li)
        _ms = float((li[ct] - li[ft]).item()) - m_base
        traj.append({'alpha': float(a), 'kl': float(kl) if kl is not None else None, 'margin_shift': _ms})
        if prev_kl is not None and kl is not None and (kl < prev_kl - 1e-06):
            monotone = False
        prev_kl = kl
        if kl is not None and kl <= kl_max:
            best = (float(a), float(kl), bool(ok))
    return (*best, traj, monotone)

def greedy_decode_head(model, enc_ids, max_new_, spec, n_heads, head_dim, dev, pred_pos):
    ids = enc_ids.clone()
    for step in range(max_new_):
        cm = head_intervention(model, spec, n_heads, head_dim, pred_pos) if spec and step == 0 else _null()
        with cm:
            with torch.no_grad():
                lg = model(input_ids=ids).logits[0, -1, :]
        nxt = int(lg.argmax().item())
        ids = torch.cat([ids, torch.tensor([[nxt]], device=dev)], dim=1)
    return ids[0, enc_ids.shape[1]:].tolist()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='cf', choices=list(DATASETS))
    ap.add_argument('--model', required=True)
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--mode', default='single_step', choices=['single_step'])
    ap.add_argument('--alpha-mode', default='kl', choices=['kl', 'fixed', 'norm_matched', 'dose'])
    ap.add_argument('--alpha', type=float, default=ALPHA_DEFAULT)
    ap.add_argument('--rel', type=float, default=2.0, help='dose 模式：T = rel·demand')
    ap.add_argument('--probe-tag', default='fold', choices=['fold', 'all'], help='fold=用该样本所属 fold 的 probe（防泄漏，默认）；all=全 dev probe')
    ap.add_argument('--max', type=int, default=0)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    ds = args.dataset
    dev = f'cuda:{args.gpu}'
    t0 = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    tok = AutoTokenizer.from_pretrained(models(ds)[args.model])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(models(ds)[args.model], torch_dtype=torch.float16, device_map={'': dev})
    model.eval()
    n_layers, n_heads, head_dim = head_cfg(model)
    probes = {}
    if args.probe_tag == 'all':
        pth = os.path.join(HERE, f'probe_{ds}_{args.model}_all.json')
        probes['all'] = json.load(open(pth))
    else:
        for f in (0, 1):
            pth = os.path.join(HERE, f'probe_{ds}_{args.model}_fold{f}.json')
            probes[f] = json.load(open(pth))
    scan = load_scan(ds, args.model)
    pool = hard_pool(ds, scan['records'])
    if args.max:
        pool = pool[:args.max]
    em_fn = em_official(ds)
    MAX_NEW = max_new(ds)
    print('=' * 100)
    print(f'ITI intervene  ds={ds} model={args.model}  L={n_layers} heads={n_heads} head_dim={head_dim}  mode={args.mode} alpha-mode={args.alpha_mode} probe-tag={args.probe_tag}  n={len(pool)}')
    print('=' * 100)
    records = []
    for ci, rec0 in enumerate(pool):
        enc = tok(rec0['prompt'], return_tensors='pt', add_special_tokens=True).to(dev)
        pp = enc['input_ids'].shape[1] - 1
        with torch.no_grad():
            lb = model(**enc).logits[0, -1, :].float()
        ct = rec0['ct_id_first']
        ft = int(lb.argmax().item())
        m_base = float((lb[ct] - lb[ft]).item())
        probe = probes['all'] if args.probe_tag == 'all' else probes[fold_of(rec0['case_id'])]
        alpha_traj, kl_monotone = (None, None)
        if args.alpha_mode == 'kl':
            alpha, kl, kl_valid, alpha_traj, kl_monotone = find_alpha_kl_scan(model, enc, probe, n_heads, head_dim, dev, pp, lb, ct, ft, m_base)
        else:
            if args.alpha_mode == 'fixed':
                alpha = float(args.alpha)
            else:
                sum_s2 = sum((float(h['sigma']) ** 2 for h in probe['heads']))
                demand = max(-m_base, 0.0) + max(rec0.get('deficit', 0.0), 0.0) + 0.5
                alpha = float(np.sqrt(max(args.rel * demand, 0.0) / sum_s2)) if sum_s2 > 0 else 0.0
            spec0, _, _ = build_spec(probe, alpha, pp, dev)
            li0 = forward_with(model, enc, spec0, n_heads, head_dim, dev, pp)
            kl, kl_valid = kl_of(lb, li0)
        spec, lev_iti, sum_s2 = build_spec(probe, alpha, pp, dev)
        li = forward_with(model, enc, spec, n_heads, head_dim, dev, pp)
        am = int(li.argmax().item())
        m_new = float((li[ct] - li[ft]).item())
        gen = greedy_decode_head(model, enc['input_ids'], MAX_NEW, spec, n_heads, head_dim, dev, pp)
        gen_line = tok.decode(gen, skip_special_tokens=True).split('\n')[0]
        em_int = bool(em_fn(gen_line, rec0['ref']))
        no_op = bool(alpha == 0.0 or lev_iti < NO_OP_LEV)
        margin_shift = float(m_new - m_base)
        _demand = max(-m_base, 0.0) + max(rec0.get('deficit', 0.0), 0.0) + 0.5
        T = DOSE_T_MULT * _demand
        dose_ratio = margin_shift / T if T > 0 else None
        kl_capped = bool(kl is not None and kl >= KL_MAX * 0.999)
        alpha_capped = bool(alpha >= ALPHA_MAX * 0.999)
        sw = {'flip_argmax': bool(am == ct), 'flip_em': bool(em_int), 'm_new': m_new, 'margin_shift': margin_shift, 'target_T': float(T), 'dose_ratio': dose_ratio, 'kl': kl, 'kl_valid': kl_valid, 'kl_capped': kl_capped, 'alpha_capped': alpha_capped, 'alpha_traj': alpha_traj, 'kl_monotone': kl_monotone, 's': float(alpha), 's_extreme': bool(alpha > ALPHA_MAX), 'degenerate': bool(alpha == 0.0), 'dir_unavailable': False, 'no_op': no_op, 'gen_first_line': gen_line, 'em_int': bool(em_int), 'lev_iti': lev_iti, 'sum_sigma_sq': sum_s2}
        records.append({'case_id': rec0['case_id'], 'ct_str': rec0['ct_str'], 'ref': rec0['ref'], 'is_release': bool(rec0['is_release']), 'ct_rank_base': rec0['ct_rank_base'], 'm_base': m_base, 'm_new': m_new, 'alpha': float(alpha), 'lev_iti': lev_iti, 'margin_shift': margin_shift, 'target_T': float(T), 'dose_ratio': dose_ratio, 'kl': kl, 'kl_capped': kl_capped, 'alpha_capped': alpha_capped, 'no_op': no_op, 'sw': {f'{ARM}|{KEY}': sw}})
        if (ci + 1) % 20 == 0:
            print(f'  [{ci + 1}/{len(pool)}]  {time.time() - t0:.0f}s  alpha_med={np.median([r['alpha'] for r in records]):.2f}  no_op={sum((1 for r in records if r['no_op']))}', flush=True)
    sel_by_fold = {}
    for key in ('fold0', 'fold1', 'all'):
        pth = os.path.join(HERE, f'probe_{ds}_{args.model}_{key}.json')
        if os.path.exists(pth):
            _pr = json.load(open(pth))
            sel_by_fold[key] = sorted({int(h['layer']) for h in _pr['heads']})
    tag = f'{args.probe_tag}_{args.alpha_mode}' + (f'{args.alpha}' if args.alpha_mode == 'fixed' else '')
    out_pre = args.out or os.path.join(HERE, f'iti_{ds}_{args.model}_{tag}_{args.mode}')
    path = out_pre if out_pre.endswith('.json') else out_pre + '.json'
    json.dump({'dataset': DATASETS[ds]['name'], 'dataset_key': ds, 'model': args.model, 'method': 'ITI', 'mode': args.mode, 'probe_tag': args.probe_tag, 'alpha_mode': args.alpha_mode, 'K': probe['K'], 'n_layers': n_layers, 'n_heads': n_heads, 'head_dim': head_dim, 'key': KEY, 'n_hard': len(records), 'iti_spec': {'arxiv': '2306.03341', 'venue': 'NeurIPS 2023', 'probe_source': 'attention-head o_proj inputs (pre-hook)', 'probe_training': 'linear probe on {prompt+ct} vs {prompt+wrong}: learns a direction correlated with correct-vs-wrong factual assertions (NOT bare-prompt truthfulness)', 'cv_folds': CV_FOLDS, 'probe_tag': args.probe_tag, 'selected_layers': sorted({int(h['layer']) for h in probe['heads']}), 'selected_layers_by_fold': sel_by_fold, 'layer_range': [min((int(h['layer']) for h in probe['heads'])), max((int(h['layer']) for h in probe['heads']))] if probe.get('heads') else None, 'K': probe['K'], 'alpha_mode': args.alpha_mode, 'alpha_max': ALPHA_MAX, 'alpha_grid': ALPHA_GRID, 'kl_max': KL_MAX, 'dose_T_mult': DOSE_T_MULT}, 'primary_readout': 'flip_argmax', 'flip_em_caliber': "first-line (split('\\n')[0])", 'records': records}, open(path, 'w'), indent=1, ensure_ascii=False)
    n_rel = sum((1 for r in records if r['is_release']))
    n_flip = sum((1 for r in records if r['sw'][f'{ARM}|{KEY}']['flip_em']))
    n_kl = sum((1 for r in records if r['sw'][f'{ARM}|{KEY}']['kl'] > KL_MAX))
    print(f'[{ds}/{args.model}] K={probe['K']} n={len(records)} release n={n_rel} flip_em_total={n_flip}/{len(records)}  no_op={sum((1 for r in records if r['no_op']))}  KL>10={n_kl}  alpha_med={np.median([r['alpha'] for r in records]):.2f}')
    print(f'  Saved: {path}')
    print(f'Total: {time.time() - t0:.0f}s')
if __name__ == '__main__':
    raise SystemExit(main() or 0)
