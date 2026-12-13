import os, json, time, argparse
from contextlib import contextmanager
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from caa_common import DATASETS, SEED, KL_MAX, COEF_HI, COEF_BISECT, COEF_GRID, S_CLAMP, DOSE_TARGET_MULT, NORM_CAP_KAPPA, LEV_INEFF_T, LEV_EPS, KEY, ARM, HERE, common, models, windows, max_new, em_official, load_scan, caa_layer, hard_pool, build_contrast_pair

@contextmanager
def resid_intervention(model, spec):
    hooks = []
    for li, (pos, delta) in spec.items():
        mod = model.model.layers[li]
        d = delta.to(next(model.parameters()).device)

        def mk(p, dd):

            def fn(m, i, o):
                hs = o[0] if isinstance(o, tuple) else o
                x = hs.clone()
                x[0, p, :] += dd
                return (x,) + tuple(o[1:]) if isinstance(o, tuple) else x
            return fn
        hooks.append(mod.register_forward_hook(mk(pos, d)))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()

def get_residual_at(model, enc, layer, pos):
    cap = {}
    mod = model.model.layers[layer]

    def fn(m, i, o):
        hs = o[0] if isinstance(o, tuple) else o
        cap['h'] = hs.detach()
        return o
    h = mod.register_forward_hook(fn)
    try:
        with torch.no_grad():
            model(**enc)
    finally:
        h.remove()
    return cap['h'][0, pos, :].float().cpu()

def find_coef_grid_peak(model, enc, sv_h, layer, pred_pos, lb, ct, ft, m_base, T, cap_coef, kl_max=KL_MAX, n_grid=COEF_GRID):
    hi = float(min(cap_coef, COEF_HI))
    if hi <= 0:
        return (0.0, False, {'traj': [], 'reason': 'cap<=0'})
    lb_lp = F.log_softmax(lb, dim=-1)
    traj, best = ([], None)
    for c in np.linspace(0.0, hi, n_grid):
        spec = {layer: (pred_pos, float(c) * sv_h)} if c > 0 else {}
        with resid_intervention(model, spec):
            with torch.no_grad():
                li = model(**enc).logits[0, -1, :].float()
        s = float((li[ct] - li[ft]).item()) - m_base
        kl = F.kl_div(lb_lp, F.log_softmax(li, dim=-1), log_target=True, reduction='sum').item()
        traj.append({'coef': float(c), 'shift': s, 'kl': float(kl)})
        if kl <= kl_max and (best is None or s > best['shift']):
            best = traj[-1]
    peak = max((p['shift'] for p in traj))
    feasible = [p for p in traj if p['kl'] <= kl_max]
    peak_feasible = max((p['shift'] for p in feasible), default=None)
    if best is None or best['shift'] <= 0.0 or best['coef'] == 0.0:
        return (0.0, False, {'traj': traj, 'reason': 'no_positive_shift', 'peak_shift': peak, 'peak_shift_kl_feasible': peak_feasible, 'shift_at_cap': traj[-1]['shift']})
    return (float(best['coef']), bool(best['kl'] >= kl_max * 0.999), {'traj': traj, 'reason': 'peak', 'peak_shift': peak, 'peak_shift_kl_feasible': peak_feasible, 'shift_at_cap': traj[-1]['shift']})

def _find_coef_for_target_margin_bisect_DEAD(model, enc, sv_h, layer, pred_pos, lb, ct, ft, m_base, T, kl_max=KL_MAX, iters=COEF_BISECT, hi=COEF_HI):
    lo = 0.0
    lb_lp = F.log_softmax(lb, dim=-1)
    for _ in range(iters):
        mid = (lo + hi) / 2.0
        spec = {layer: (pred_pos, mid * sv_h)} if mid > 0 else {}
        with resid_intervention(model, spec):
            with torch.no_grad():
                li = model(**enc).logits[0, -1, :].float()
        shift = float((li[ct] - li[ft]).item()) - m_base
        kl = F.kl_div(lb_lp, F.log_softmax(li, dim=-1), log_target=True, reduction='sum').item()
        if kl > kl_max:
            hi = mid
        elif shift > T:
            hi = mid
        else:
            lo = mid
    kl_capped = False
    if lo > 0:
        with resid_intervention(model, {layer: (pred_pos, lo * sv_h)}):
            with torch.no_grad():
                li_lo = model(**enc).logits[0, -1, :].float()
        kl_lo = F.kl_div(lb_lp, F.log_softmax(li_lo, dim=-1), log_target=True, reduction='sum').item()
        kl_capped = bool(kl_lo >= kl_max * 0.999)
    return (lo, kl_capped)

class _null:

    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False

def greedy_decode(model, enc_ids, max_new_, spec, dev):
    ids = enc_ids.clone()
    for step in range(max_new_):
        cm = resid_intervention(model, spec) if spec and step == 0 else _null()
        with cm:
            with torch.no_grad():
                logits_step = model(input_ids=ids).logits[0, -1, :]
        nxt = int(logits_step.argmax().item())
        ids = torch.cat([ids, torch.tensor([[nxt]], device=dev)], dim=1)
    return ids[0, enc_ids.shape[1]:].tolist()

def dry_run(args):
    print('=' * 100)
    print('CAA 对比对构造自检（dry-run，零 GPU）')
    print('=' * 100)
    dss = list(DATASETS) if args.dataset == 'all' else [args.dataset]
    ok = True
    for ds in dss:
        model = list(models(ds))[0]
        scan = load_scan(ds, model)
        hp = hard_pool(ds, scan['records'])
        assert hp, f'{ds}: HARD 池为空'
        rec = hp[0]
        rng = np.random.RandomState(SEED)
        p_plus, p_minus, neg, degen, zero_vec = build_contrast_pair(ds, rec, hp, rng)
        cond = bool(p_plus) and bool(p_minus) and (p_plus != p_minus)
        cond_neg = neg is not None
        ok = ok and cond
        print(f'\n--- {ds} ({DATASETS[ds]['name']}, scheme={DATASETS[ds]['scheme']}, model={model}, n_hard={len(hp)}) ---')
        print(f'  ct_str  = {rec['ct_str']!r}')
        print(f'  ft_str  = {rec.get('ft_str')!r}   scan_ref={rec.get('ref')!r}')
        print(f'  p_plus  = {p_plus!r}')
        print(f'  p_minus = {p_minus!r}')
        print(f'  neg_str = {neg!r}   pair_degenerate={degen}   pair_zero_vec={zero_vec}')
        print(f'  ASSERT p_plus != p_minus and both non-empty -> {cond}')
        if not cond:
            print('  !! FAIL')
    print('\n' + '=' * 100)
    print(f'DRY-RUN {('PASS' if ok else 'FAIL')}（4 数据集构造全部通过拼接、非空、且 p+!=p-）')
    print('=' * 100)
    return ok

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='all', choices=['all'] + list(DATASETS))
    ap.add_argument('--model', default=None, help='choices 见 caa_common.MODELS；dry-run 时可省略')
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--window', default='late', choices=['early', 'late'])
    ap.add_argument('--max', type=int, default=0, help='smoke：HARD 池只处理前 N 条')
    ap.add_argument('--out', default=None, help='输出前缀（smoke 用 /tmp/... 防覆盖全量）')
    ap.add_argument('--norm-kappa', type=float, default=NORM_CAP_KAPPA, help='注入范数上界系数：||coef·sv|| <= kappa·||h_pred||（默认 %(default)s）')
    ap.add_argument('--dry-run', action='store_true', help='零 GPU 构造自检（4 数据集各 1 条）')
    args = ap.parse_args()
    if args.dry_run:
        return main_dry(args)
    if args.model is None:
        ap.error('--model 必填（非 dry-run）')
    if args.dataset == 'all':
        ap.error('非 dry-run 必须指定单一 --dataset')
    ds = args.dataset
    MODELS, WINDOWS = (models(ds), windows(ds))
    if args.model not in MODELS:
        ap.error(f'--model 必须属于 {ds}: {list(MODELS)}')
    return main_run(args, ds)

def main_dry(args):
    ok = dry_run(args)
    raise SystemExit(0 if ok else 1)

def main_run(args, ds):
    dev = f'cuda:{args.gpu}'
    t0 = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    layer, layers = caa_layer(ds, args.model, args.window)
    scan = load_scan(ds, args.model)
    pool_full = hard_pool(ds, scan['records'])
    hp = pool_full[:args.max] if args.max else pool_full
    rng = np.random.RandomState(SEED)
    tok = AutoTokenizer.from_pretrained(models(ds)[args.model])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(models(ds)[args.model], torch_dtype=torch.float16, device_map={'': dev})
    model.eval()
    MAX_NEW = max_new(ds)
    print('=' * 100)
    print(f'CAA intervene  ds={ds} ({DATASETS[ds]['name']})  model={args.model}  window={args.window}  layer={layer}  HARD n={len(hp)}  KL_MAX={KL_MAX}  S_CLAMP={S_CLAMP}')
    print('=' * 100)
    records = []
    for ci, rec0 in enumerate(hp):
        enc = tok(rec0['prompt'], return_tensors='pt', add_special_tokens=True).to(dev)
        pp = enc['input_ids'].shape[1] - 1
        with torch.no_grad():
            lb = model(**enc).logits[0, -1, :].float()
        ct = rec0['ct_id_first']
        ft = int(lb.argmax().item())
        m_base = float((lb[ct] - lb[ft]).item())
        lb_lp = F.log_softmax(lb, dim=-1)
        ft_str_scan = rec0.get('ft_str')
        ft_str_eff = tok.decode([ft]).strip() or (ft_str_scan or '')
        rec_eff = dict(rec0)
        rec_eff['ft_str'] = ft_str_eff
        p_plus, p_minus, neg_str, pair_degen, pair_zero_vec = build_contrast_pair(ds, rec_eff, pool_full, rng)
        enc_p = tok(p_plus, return_tensors='pt', add_special_tokens=True).to(dev)
        enc_m = tok(p_minus, return_tensors='pt', add_special_tokens=True).to(dev)
        h_plus = get_residual_at(model, enc_p, layer, enc_p['input_ids'].shape[1] - 1)
        h_minus = get_residual_at(model, enc_m, layer, enc_m['input_ids'].shape[1] - 1)
        sv = h_plus - h_minus
        lev_caa = float((sv * sv).sum().item())
        sv_h = sv.half().to(dev)
        demand = rec0.get('demand')
        if demand is None:
            demand = max(-m_base, 0.0) + 0.5
        T = DOSE_TARGET_MULT * demand
        lev_norm = float(np.sqrt(lev_caa))
        h_pred = get_residual_at(model, enc, layer, pp)
        h_pred_norm = float(h_pred.norm().item())
        coef_norm_cap = args.norm_kappa * h_pred_norm / lev_norm if lev_norm > 0 else 0.0
        if lev_caa < LEV_EPS:
            coef, kl_capped, grid_diag = (0.0, False, {'traj': [], 'reason': 'lev_eps'})
        else:
            coef, kl_capped, grid_diag = find_coef_grid_peak(model, enc, sv_h, layer, pp, lb, ct, ft, m_base, T, coef_norm_cap)
        norm_capped = bool(coef > 0 and coef >= coef_norm_cap * 0.999)
        spec = {layer: (pp, coef * sv_h)} if coef > 0 else {}
        with resid_intervention(model, spec):
            with torch.no_grad():
                li = model(**enc).logits[0, -1, :].float()
        gen = greedy_decode(model, enc['input_ids'], MAX_NEW, spec, dev)
        gen_line = tok.decode(gen, skip_special_tokens=True).split('\n')[0]
        am = int(li.argmax().item())
        m_new = float((li[ct] - li[ft]).item())
        kl_t = F.kl_div(lb_lp, F.log_softmax(li, dim=-1), log_target=True, reduction='sum')
        kl_t = torch.nan_to_num(kl_t, posinf=1000000.0, neginf=0.0)
        kl_finite = bool(torch.isfinite(kl_t).item())
        kl = float(kl_t.item()) if kl_finite else float('nan')
        em_int = bool(em_official(ds)(gen_line, rec0['ref']))
        degenerate = bool(lev_caa <= LEV_EPS)
        margin_shift = float(m_new - m_base)
        dose_ratio = float(margin_shift / T) if T > 0 else None
        no_op = bool(degenerate or coef == 0.0 or pair_zero_vec)
        lev_ineff = bool(0.0 < lev_caa < LEV_INEFF_T)
        coef_capped = bool(coef >= COEF_HI * 0.999)
        sw = {'flip_argmax': bool(am == ct), 'flip_em': bool(em_int), 'm_new': m_new, 'margin_shift': margin_shift, 'target_T': float(T), 'dose_ratio': dose_ratio, 'kl_capped': bool(kl_capped), 'norm_capped': norm_capped, 'inj_norm': float(coef * lev_norm), 'h_pred_norm': h_pred_norm, 'norm_ratio': float(coef * lev_norm / h_pred_norm) if h_pred_norm > 0 else None, 'norm_kappa': float(args.norm_kappa), 'grid_reason': grid_diag.get('reason'), 'shift_peak': grid_diag.get('peak_shift'), 'shift_peak_unconstrained': grid_diag.get('peak_shift'), 'shift_peak_kl_feasible': grid_diag.get('peak_shift_kl_feasible'), 'used_shift': margin_shift, 'used_coef': float(coef), 'shift_peak_over_T': grid_diag['peak_shift'] / T if grid_diag.get('peak_shift') is not None and T else None, 'used_dose_ratio': dose_ratio, 'shift_at_cap': grid_diag.get('shift_at_cap'), 'shift_traj': [{'coef': round(p['coef'], 4), 'shift': round(p['shift'], 4), 'kl': round(p['kl'], 4)} for p in grid_diag.get('traj', [])], 'kl': kl, 'kl_valid': kl_finite, 's': float(coef), 's_extreme': bool(coef > S_CLAMP), 'coef_capped': coef_capped, 'degenerate': degenerate, 'dir_unavailable': False, 'no_op': no_op, 'gen_first_line': gen_line, 'em_int': bool(em_int)}
        plen = int(enc['input_ids'].shape[1])
        clen_p = int(enc_p['input_ids'].shape[1]) - plen
        clen_m = int(enc_m['input_ids'].shape[1]) - plen
        rec = {'case_id': rec0['case_id'], 'ct_str': rec0['ct_str'], 'ft_str': ft_str_scan, 'ft_str_eff': ft_str_eff, 'ft_id_computed': ft, 'neg_str': neg_str, 'pair_degenerate': pair_degen, 'pair_zero_vec': pair_zero_vec, 'ref': rec0['ref'], 'is_release': rec0['is_release'], 'ct_rank_base': rec0['ct_rank_base'], 'demand': rec0.get('demand'), 'target_T': float(T), 'dose_ratio': dose_ratio, 'm_base': m_base, 'm_new': m_new, 'margin_shift': margin_shift, 'steering_norm_sq': lev_caa, 'coef': float(coef), 'kl': kl, 'kl_capped': bool(kl_capped), 'norm_capped': norm_capped, 'inj_norm': float(coef * lev_norm), 'h_pred_norm': h_pred_norm, 'norm_ratio': float(coef * lev_norm / h_pred_norm) if h_pred_norm > 0 else None, 'norm_kappa': float(args.norm_kappa), 'grid_reason': grid_diag.get('reason'), 'shift_peak': grid_diag.get('peak_shift'), 'shift_peak_unconstrained': grid_diag.get('peak_shift'), 'shift_peak_kl_feasible': grid_diag.get('peak_shift_kl_feasible'), 'used_shift': margin_shift, 'used_coef': float(coef), 'shift_peak_over_T': grid_diag['peak_shift'] / T if grid_diag.get('peak_shift') is not None and T else None, 'used_dose_ratio': dose_ratio, 'shift_at_cap': grid_diag.get('shift_at_cap'), 'no_op': no_op, 'lev_ineff': lev_ineff, 'degenerate': degenerate, 'dir_unavailable': False, 's': float(coef), 's_extreme': bool(coef > S_CLAMP), 'coef_capped': coef_capped, 'ct_len_p': clen_p, 'ct_len_m': clen_m, 'len_delta': clen_p - clen_m, 'sw': {f'{ARM}|{KEY}': sw}}
        records.append(rec)
        if (ci + 1) % 20 == 0:
            print(f'  [{ci + 1}/{len(hp)}]  {time.time() - t0:.0f}s  lev~{np.median([r['steering_norm_sq'] for r in records]):.2f}  coef~{np.median([r['coef'] for r in records]):.2f}', flush=True)
    out_pre = args.out or os.path.join(HERE, f'caa_{ds}_{args.model}_{args.window}')
    if out_pre.endswith('.json'):
        path = out_pre
    else:
        path = out_pre + '.json'
    json.dump({'dataset': DATASETS[ds]['name'], 'dataset_key': ds, 'model': args.model, 'method': 'CAA', 'window': args.window, 'layer': layer, 'layers': layers, 'split': 'dev', 'mode': 'hard', 'key': KEY, 'n_hard': len(records), 'records': records}, open(path, 'w'), indent=1, ensure_ascii=False)
    n_rel = sum((1 for r in records if r['is_release']))
    n_flip = sum((1 for r in records if r['sw'][f'{ARM}|{KEY}']['flip_em']))
    _drs = [r['dose_ratio'] for r in records if r.get('dose_ratio') is not None]
    dose_med = float(np.median(_drs)) if _drs else float('nan')
    _nrs = [r['norm_ratio'] for r in records if r.get('norm_ratio') is not None]
    nrm_med = float(np.median(_nrs)) if _nrs else float('nan')
    print(f'[{ds}/{args.model}@{args.window}] n_hard={len(records)} release n={n_rel} flip_em_total={n_flip}/{len(records)}  no_op={sum((1 for r in records if r['no_op']))}  pair_degen={sum((1 for r in records if r['pair_degenerate']))}  pair_zero={sum((1 for r in records if r.get('pair_zero_vec')))}  lev_ineff={sum((1 for r in records if r['lev_ineff']))}  coef_capped={sum((1 for r in records if r['coef_capped']))}  kl_capped={sum((1 for r in records if r.get('kl_capped')))}  norm_capped={sum((1 for r in records if r.get('norm_capped')))}  dose_ratio_med={dose_med:.3f}  norm_ratio_med={nrm_med:.3f}  KL>10={sum((1 for r in records if r['kl'] == r['kl'] and r['kl'] > KL_MAX))}')
    print(f'  Saved: {path}')
    print(f'Total: {time.time() - t0:.0f}s')
    return 0
if __name__ == '__main__':
    raise SystemExit(main() or 0)
