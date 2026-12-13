import argparse, json, os, sys, importlib.util, zlib
ICLR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ICLR)
sys.path.insert(0, os.path.join(ICLR, 'CounterFact'))
sys.path.insert(0, os.path.join(ICLR, 'MQuAKE'))
sys.path.insert(0, os.path.join(ICLR, 'TriviaQA'))
sys.path.insert(0, os.path.join(ICLR, 'PopQA'))
sys.path.insert(0, os.path.join(ICLR, 'phase3'))
OUT_DIR = os.path.join(ICLR, 'main', 'analysis')
os.makedirs(OUT_DIR, exist_ok=True)
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from caa_common import hard_pool, load_scan, models, max_new, em_official, KL_MAX, COEF_HI, COEF_GRID, DOSE_TARGET_MULT, NORM_CAP_KAPPA
from caa_intervene import resid_intervention, get_residual_at
PROTOCOL = 'main-table v2.1: T=2·demand, κ=1.0 norm-cap, COEF_GRID=20 peak, KL≤10; per-layer UNIT dirs (共享 coef); 三臂统一 resid_intervention（push=full_grad_residual，与主表一致）; argmax-only (no decode). κ 名义 1.0：逐层单位方向下 cap_coef=κ‖h_pred‖/√n_eff，因逐层梯度范数远小于激活，cap_coef 一般 > COEF_HI → 实际搜索上界为 COEF_HI；剂量由 norm_ratio 披露。'
SHAM_SEED = 1234

def _unit(v):
    return v / v.norm().clamp_min(1e-08)

def _sham_seed_for(case_id, base_seed):
    return (zlib.crc32(str(case_id).encode('utf-8')) ^ int(base_seed) * 2654435761) & 2147483647

def _resid_push_grads(model, enc, layers, target_token, pred_pos):
    caps, hooks = ({}, [])
    for l in layers:
        mod = model.model.layers[l]

        def mk(li):

            def fn(m_, i_, o_):
                hs = o_[0] if isinstance(o_, tuple) else o_
                x = hs.clone().requires_grad_(True)
                caps[li] = x
                return (x,) + tuple(o_[1:]) if isinstance(o_, tuple) else x
            return fn
        hooks.append(mod.register_forward_hook(mk(l)))
    out = model(**enc)
    loss = -out.logits[0, -1, target_token]
    g = torch.autograd.grad(loss, [caps[l] for l in layers])
    for h in hooks:
        h.remove()
    return {l: (caps[l][0, pred_pos].detach().cpu().float(), g[i][0, pred_pos].detach().cpu().float()) for i, l in enumerate(layers)}

def _load_p3():
    p = os.path.join(ICLR, 'phase3', 'p3_min_v2.py')
    spec = importlib.util.spec_from_file_location('p3_min_v2', p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def find_coef_grid_peak_multi(intervene_fn, model, enc, dirs, layers, pp, lb, ct, ft, m_base, cap_coef, dev, kl_max=KL_MAX, n_grid=COEF_GRID):
    hi = float(min(cap_coef, COEF_HI))
    if hi <= 0:
        return (0.0, False, {'traj': [], 'reason': 'cap<=0'})
    lb_lp = F.log_softmax(lb, dim=-1)
    traj, best = ([], None)
    for c in np.linspace(0.0, hi, n_grid):
        if c > 0:
            spec = {l: (pp, (float(c) * dirs[l]).to(dev).half()) for l in layers}
        else:
            spec = {}
        with intervene_fn(model, spec):
            with torch.no_grad():
                li = model(**enc).logits[0, -1, :].float()
        s = float((li[ct] - li[ft]).item()) - m_base
        kl = float(F.kl_div(lb_lp, F.log_softmax(li, dim=-1), log_target=True, reduction='sum').item())
        p = {'coef': float(c), 'shift': s, 'kl': kl, 'flip': bool(int(li.argmax().item()) == ct)}
        traj.append(p)
        if kl <= kl_max and (best is None or s > best['shift']):
            best = p
    peak = max((x['shift'] for x in traj))
    feas = [x for x in traj if x['kl'] <= kl_max]
    peak_feas = max((x['shift'] for x in feas), default=None)
    if best is None or best['shift'] <= 0.0 or best['coef'] == 0.0:
        return (0.0, False, {'traj': traj, 'reason': 'no_positive_shift', 'peak_shift': peak, 'peak_shift_kl_feasible': peak_feas})
    return (float(best['coef']), bool(best['kl'] >= kl_max * 0.999), {'traj': traj, 'reason': 'peak', 'peak_shift': peak, 'peak_shift_kl_feasible': peak_feas, 'flip': best['flip'], 'shift': best['shift'], 'kl': best['kl']})

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', type=int, required=True)
    ap.add_argument('--width', type=int, required=True)
    ap.add_argument('--arm', choices=['push', 'grad_ct', 'sham'], required=True)
    ap.add_argument('--dataset', default='cf')
    ap.add_argument('--model', default='qwen2.5-7b')
    ap.add_argument('--n-cases', type=int, default=200)
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    dev = f'cuda:{args.gpu}'
    torch.manual_seed(42)
    np.random.seed(42)
    ds, m = (args.dataset, args.model)
    tok = AutoTokenizer.from_pretrained(models(ds)[m])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(models(ds)[m], torch_dtype=torch.float16, device_map={'': dev})
    mdl.eval()
    p3 = _load_p3()
    n_layers = len(mdl.model.layers)
    layers = list(range(args.start, min(args.start + args.width, n_layers)))
    assert layers, f'start={args.start} 超出模型层数 {n_layers}'
    mid = layers[len(layers) // 2]
    intervene_fn = resid_intervention
    print(f'grid cell(v2.1): ds={ds} m={m} arm={args.arm} start={args.start} width={args.width} n_layers={n_layers} layers={layers} (requested {args.width}, effective {len(layers)}) mid_ref_layer={mid} intervene={intervene_fn.__name__}')
    scan_recs = load_scan(ds, m)
    hard = hard_pool(ds, scan_recs.get('records', scan_recs) if isinstance(scan_recs, dict) else scan_recs)
    sel = hard[:args.n_cases]
    records = []
    for rec in sel:
        enc = tok(rec['prompt'], return_tensors='pt', add_special_tokens=True).to(dev)
        pp = enc['input_ids'].shape[1] - 1
        with torch.no_grad():
            lb = mdl(**enc).logits[0, -1, :].float()
        ct = rec['ct_id_first']
        ft = int(lb.argmax().item())
        m_base = float((lb[ct] - lb[ft]).item())
        demand = rec.get('demand')
        if demand is None:
            demand = max(-m_base, 0.0) + 0.5
        T = DOSE_TARGET_MULT * demand
        if args.arm == 'push':
            g = _resid_push_grads(mdl, enc, layers, ft, pp)
            dirs = {l: _unit(g[l][1]) for l in layers}
            h_pred_norm = float(g[mid][0].norm().item())
        elif args.arm == 'grad_ct':
            g = p3.grads_all_layers(mdl, enc, layers, (ct, ft), pp, kind='resid')
            dirs = {l: _unit(g[l][1]) for l in layers}
            h_pred_norm = float(g[mid][0].norm().item())
        else:
            gen = torch.Generator().manual_seed(_sham_seed_for(rec['case_id'], SHAM_SEED))
            d_h = int(mdl.config.hidden_size)
            dirs = {}
            for l in layers:
                r = torch.randn(d_h, generator=gen, dtype=torch.float32)
                dirs[l] = r / r.norm().clamp_min(1e-08)
            h_pred_norm = float(get_residual_at(mdl, enc, mid, pp).norm().item())
        n_eff = len(layers)
        G_norm = float(np.sqrt(n_eff))
        cap_coef = NORM_CAP_KAPPA * h_pred_norm / G_norm if G_norm > 0 else 0.0
        coef, kl_capped, diag = find_coef_grid_peak_multi(intervene_fn, mdl, enc, dirs, layers, pp, lb, ct, ft, m_base, cap_coef, dev)
        if diag.get('reason') == 'peak':
            margin_shift = float(diag['shift'])
            flip = bool(diag['flip'])
            kl_at_coef = float(diag['kl'])
        else:
            margin_shift, flip, kl_at_coef = (0.0, False, None)
        dose_ratio = margin_shift / T if T > 0 else None
        norm_ratio = float(coef) * np.sqrt(n_eff) / h_pred_norm if h_pred_norm > 0 else None
        records.append({'is_release': bool(rec['is_release']), 'flip_argmax': flip, 'margin_shift': margin_shift, 'dose_ratio': dose_ratio, 'coef': float(coef), 'kl_at_coef': kl_at_coef, 'no_op': bool(coef == 0.0), 'cap_coef': float(cap_coef), 'h_pred_norm': h_pred_norm, 'G_norm': G_norm, 'norm_ratio': norm_ratio})
    rel = [r for r in records if r['is_release']]
    rte = [r for r in records if not r['is_release']]
    f_rel = float(np.mean([r['flip_argmax'] for r in rel])) if rel else 0.0
    f_route = float(np.mean([r['flip_argmax'] for r in rte])) if rte else 0.0
    lr = f_rel / f_route if f_route > 0 else None
    dose_rel = float(np.median([r['dose_ratio'] for r in rel if r['dose_ratio'] is not None])) if rel else None
    dose_rte = float(np.median([r['dose_ratio'] for r in rte if r['dose_ratio'] is not None])) if rte else None
    dose_ok = dose_rel is not None and dose_rte is not None and (dose_rel >= 0.8) and (dose_rte >= 0.8)
    no_pos_shift = float(np.mean([r['margin_shift'] <= 0 for r in records])) if records else None
    out = {'dataset': ds, 'model': m, 'arm': args.arm, 'start': args.start, 'width': args.width, 'width_effective': len(layers), 'n_layers': n_layers, 'n_cases': len(sel), 'n_rel': len(rel), 'n_rte': len(rte), 'f_rel': round(f_rel, 4), 'f_route': round(f_route, 4), 'lr': round(float(lr), 4) if lr else None, 'dose_ratio_rel': round(dose_rel, 4) if dose_rel is not None else None, 'dose_ratio_rte': round(dose_rte, 4) if dose_rte is not None else None, 'dose_ok': bool(dose_ok), 'coef_selected_med': round(float(np.median([r['coef'] for r in records])), 4) if records else None, 'kl_at_coef_med': round(float(np.median([r['kl_at_coef'] for r in records if r['kl_at_coef'] is not None])), 4) if any((r['kl_at_coef'] is not None for r in records)) else None, 'no_positive_shift_rate': round(no_pos_shift, 4) if no_pos_shift is not None else None, 'cap_coef_med': round(float(np.median([r['cap_coef'] for r in records])), 4) if records else None, 'h_pred_norm_med': round(float(np.median([r['h_pred_norm'] for r in records])), 4) if records else None, 'G_norm_med': round(float(np.median([r['G_norm'] for r in records])), 4) if records else None, 'norm_ratio_med': round(float(np.median([r['norm_ratio'] for r in records if r['norm_ratio'] is not None])), 4) if any((r['norm_ratio'] is not None for r in records)) else None, 'coef_at_ceiling_rate': round(float(np.mean([r['coef'] >= COEF_HI * 0.999 for r in records])), 4) if records else None, 'protocol': PROTOCOL, 'protocol_version': 'v2', 'reading': None}
    path = args.out or os.path.join(OUT_DIR, f'lw_grid_{ds}_{m}_{args.arm}_s{args.start}_w{args.width}.json')
    json.dump(out, open(path, 'w'), indent=1)
    print(json.dumps(out, indent=1))
    print(f'Saved: {path}')
if __name__ == '__main__':
    main()
