import os, json, time, glob, argparse
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from caa_common import DATASETS, SEED, COEF_GRID, DOSE_TARGET_MULT, DOSE_OK_T, NORM_CAP_KAPPA, LEV_EPS, STOP_KAPPA, STOP_DOSE_RATIO, HERE, models, max_new, em_official, load_scan, caa_layer, hard_pool, build_contrast_pair
from caa_intervene import resid_intervention, get_residual_at, find_coef_grid_peak, greedy_decode, _null
GRIDS = (10, 20, 40)
KAPPAS = (1.0, 2.0)
APCS = (0.0, 0.1)
N_CASES = 400
SENS_TAG = 'sens400'
CELLS = [('cf', 'qwen2.5-7b'), ('mq', 'qwen2.5-7b'), ('mq', 'mistral-7b'), ('cf', 'qwen2.5-instruct')]

def select_cases(hp, n, seed=SEED):
    rng = np.random.RandomState(seed)
    rel = [r for r in hp if r['is_release']]
    rte = [r for r in hp if not r['is_release']]
    rng.shuffle(rel)
    rng.shuffle(rte)
    half = n // 2
    take_rel = min(half, len(rel))
    take_rte = min(n - take_rel, len(rte))
    if take_rel + take_rte < n:
        take_rel = min(len(rel), n - take_rte)
    if take_rel + take_rte < n:
        take_rte = min(len(rte), n - take_rel)
    return rel[:take_rel] + rte[:take_rte]

def cases_from_ids(hp, case_ids):
    by_id = {r['case_id']: r for r in hp}
    return [by_id[c] for c in case_ids if c in by_id]

def _used_shift(diag, coef):
    if coef == 0.0:
        return 0.0
    v = diag.get('peak_shift_kl_feasible')
    return float(v) if v is not None else None

def _used_kl(diag, coef):
    for p in diag.get('traj', []):
        if abs(p['coef'] - coef) < 1e-09:
            return float(p['kl'])
    return None

def _apc_argmax(logits, base_logits, apc):
    if apc <= 0:
        return int(logits.argmax().item())
    pb = F.softmax(base_logits, dim=-1)
    keep = pb >= apc * pb.max()
    return int(logits.masked_fill(~keep, float('-inf')).argmax().item())

def greedy_decode_apc(model, enc_ids, max_new_, spec, dev, apc=0.0):
    ids = enc_ids.clone()
    for step in range(max_new_):
        if spec and step == 0:
            with torch.no_grad():
                base = model(input_ids=ids).logits[0, -1, :].float()
            with resid_intervention(model, spec):
                with torch.no_grad():
                    li = model(input_ids=ids).logits[0, -1, :].float()
        else:
            with torch.no_grad():
                li = model(input_ids=ids).logits[0, -1, :].float()
            base = li
        nxt = _apc_argmax(li, base, apc)
        ids = torch.cat([ids, torch.tensor([[nxt]], device=dev)], dim=1)
    return ids[0, enc_ids.shape[1]:].tolist()

def run_case(model, tok, ds, rec0, layer, dev, max_new_, pool=None, kappa_list=KAPPAS, grid_list=GRIDS, apc_list=(0.0,), do_gen=True):
    enc = tok(rec0['prompt'], return_tensors='pt', add_special_tokens=True).to(dev)
    pp = enc['input_ids'].shape[1] - 1
    with torch.no_grad():
        lb = model(**enc).logits[0, -1, :].float()
    ct = rec0['ct_id_first']
    ft = int(lb.argmax().item())
    m_base = float((lb[ct] - lb[ft]).item())
    ft_str_scan = rec0.get('ft_str')
    ft_str_eff = tok.decode([ft]).strip() or (ft_str_scan or '')
    rec_eff = dict(rec0)
    rec_eff['ft_str'] = ft_str_eff
    rng = np.random.RandomState(SEED)
    p_plus, p_minus, neg_str, _, _ = build_contrast_pair(ds, rec_eff, pool or [rec0], rng)
    enc_p = tok(p_plus, return_tensors='pt', add_special_tokens=True).to(dev)
    enc_m = tok(p_minus, return_tensors='pt', add_special_tokens=True).to(dev)
    h_plus = get_residual_at(model, enc_p, layer, enc_p['input_ids'].shape[1] - 1)
    h_minus = get_residual_at(model, enc_m, layer, enc_m['input_ids'].shape[1] - 1)
    sv = h_plus - h_minus
    lev_caa = float((sv * sv).sum().item())
    sv_h = sv.half().to(dev)
    lev_norm = float(np.sqrt(lev_caa))
    h_pred_norm = float(get_residual_at(model, enc, layer, pp).norm().item())
    demand = rec0.get('demand')
    if demand is None:
        demand = max(-m_base, 0.0) + 0.5
    T = DOSE_TARGET_MULT * demand
    out = {'case_id': rec0['case_id'], 'is_release': bool(rec0['is_release']), 'T': float(T), 'lev_caa': lev_caa, 'h_pred_norm': h_pred_norm, 'grid': {}, 'kappa': {}}
    if lev_caa < LEV_EPS:
        return out
    cap1 = NORM_CAP_KAPPA * h_pred_norm / lev_norm
    for g in grid_list:
        coef, kl_capped, diag = find_coef_grid_peak(model, enc, sv_h, layer, pp, lb, ct, ft, m_base, T, cap1, n_grid=g)
        us = _used_shift(diag, coef)
        out['grid'][str(g)] = {'coef': float(coef), 'used_shift': us, 'used_dose_ratio': float(us / T) if us is not None and T > 0 else None, 'kl': _used_kl(diag, coef), 'kl_capped': bool(kl_capped), 'reason': diag.get('reason'), 'peak_uncon': diag.get('peak_shift'), 'peak_feasible': diag.get('peak_shift_kl_feasible'), 'norm_ratio': float(coef * lev_norm / h_pred_norm) if h_pred_norm > 0 else None}
    for kap in kappa_list:
        cap = kap * h_pred_norm / lev_norm
        coef, kl_capped, diag = find_coef_grid_peak(model, enc, sv_h, layer, pp, lb, ct, ft, m_base, T, cap, n_grid=COEF_GRID)
        us = _used_shift(diag, coef)
        base = {'coef': float(coef), 'used_shift': us, 'used_dose_ratio': float(us / T) if us is not None and T > 0 else None, 'kl': _used_kl(diag, coef), 'kl_capped': bool(kl_capped), 'reason': diag.get('reason'), 'norm_capped': bool(coef > 0 and coef >= cap * 0.999), 'norm_ratio': float(coef * lev_norm / h_pred_norm) if h_pred_norm > 0 else None, 'kappa': float(kap)}
        for apc in apc_list:
            rec = dict(base)
            rec['apc'] = float(apc)
            if do_gen:
                spec = {layer: (pp, coef * sv_h)} if coef > 0 else {}
                with resid_intervention(model, spec):
                    with torch.no_grad():
                        li = model(**enc).logits[0, -1, :].float()
                am_pre = int(li.argmax().item())
                am_apc = _apc_argmax(li, lb, apc)
                gen = greedy_decode_apc(model, enc['input_ids'], max_new_, spec, dev, apc)
                gen_line = tok.decode(gen, skip_special_tokens=True).split('\n')[0]
                rec['flip_argmax_preapc'] = bool(am_pre == ct)
                rec['flip_argmax'] = bool(am_apc == ct)
                rec['argmax_identity'] = 'ct' if am_apc == ct else 'ft' if am_apc == ft else 'other'
                rec['flip_em'] = bool(em_official(ds)(gen_line, rec0['ref']))
                rec['gen_empty'] = bool(len(gen) == 0 or not gen_line.strip())
                rec['gen_first_line'] = gen_line
            key = str(kap) if apc == 0 else f'{kap}|{apc}'
            out['kappa'][key] = rec
    return out

def _median(vals):
    vals = [v for v in vals if v is not None]
    return float(np.median(vals)) if vals else None

def _rate(vals):
    vals = [v for v in vals if v is not None]
    return sum((1 for v in vals if v)) / len(vals) if vals else None

def _config_stats(recs, rel, rte, key):

    def g(bucket, k):
        return [r['kappa'].get(key, {}).get(k) for r in bucket]
    f_rel = _rate(g(rel, 'flip_argmax'))
    f_route = _rate(g(rte, 'flip_argmax'))
    nf_rel = sum((1 for r in rel if r['kappa'].get(key, {}).get('flip_argmax')))
    nf_rte = sum((1 for r in rte if r['kappa'].get(key, {}).get('flip_argmax')))
    lr_guard = 'N/A' if nf_rel < 10 or nf_rte < 10 else '⚠' if nf_rte == 10 else 'ok'
    _dr_rel = _median(g(rel, 'used_dose_ratio'))
    _dr_rte = _median(g(rte, 'used_dose_ratio'))
    return {'dr_med_rel': _dr_rel, 'dr_med_rte': _dr_rte, 'dr_med_all': _median(g(recs, 'used_dose_ratio')), 'dose_ok': bool(_dr_rel is not None and _dr_rte is not None and (_dr_rel >= 0.8) and (_dr_rte >= 0.8)), 'used_shift_med': _median([r['kappa'].get(key, {}).get('used_shift') for r in recs]), 'kl_med': _median([r['kappa'].get(key, {}).get('kl') for r in recs]), 'norm_ratio_med': _median([r['kappa'].get(key, {}).get('norm_ratio') for r in recs]), 'flip_argmax_rate': _rate(g(recs, 'flip_argmax')), 'flip_em_rate': _rate(g(recs, 'flip_em')), 'empty_rate': _rate(g(recs, 'gen_empty')), 'f_rel': f_rel, 'f_route': f_route, 'nf_rel': nf_rel, 'nf_rte': nf_rte, 'lr': f_rel / f_route if f_rel is not None and f_route else None, 'lr_guard': lr_guard, 'ct_rate': _rate([r['kappa'].get(key, {}).get('argmax_identity') == 'ct' for r in recs]), 'ft_rate': _rate([r['kappa'].get(key, {}).get('argmax_identity') == 'ft' for r in recs]), 'other_rate': _rate([r['kappa'].get(key, {}).get('argmax_identity') == 'other' for r in recs])}

def summarize_one(d):
    recs = d['records']
    rel = [r for r in recs if r['is_release']]
    rte = [r for r in recs if not r['is_release']]
    S = {'dataset': d['dataset_key'], 'model': d['model'], 'n': len(recs), 'n_rel': len(rel), 'n_rte': len(rte), 'grid': {}, 'kappa': {}, 'config': {}}
    for g in [str(x) for x in GRIDS]:

        def sub(bucket, k):
            return [r['grid'].get(g, {}).get(k) for r in bucket]
        S['grid'][g] = {'dr_med_rel': _median(sub(rel, 'used_dose_ratio')), 'dr_med_rte': _median(sub(rte, 'used_dose_ratio')), 'dr_med_all': _median([r['grid'].get(g, {}).get('used_dose_ratio') for r in recs]), 'used_shift_med': _median([r['grid'].get(g, {}).get('used_shift') for r in recs]), 'kl_med': _median([r['grid'].get(g, {}).get('kl') for r in recs]), 'nops_rate': _rate([(r['grid'].get(g, {}).get('used_shift') or 0) <= 0 for r in recs])}
    keys = sorted({k for r in recs for k in r.get('kappa', {})})
    for key in keys:
        st = _config_stats(recs, rel, rte, key)
        S['config'][key] = st
        if '|' not in key:
            S['kappa'][key] = st
    g20 = S['grid'].get('20', {}).get('dr_med_all')
    g40 = S['grid'].get('40', {}).get('dr_med_all')
    S['R1_grid20_vs_40_rel_diff'] = abs(g20 - g40) / g40 if g20 and g40 else None
    S['R1_freeze_grid20'] = bool(S['R1_grid20_vs_40_rel_diff'] is not None and S['R1_grid20_vs_40_rel_diff'] < 0.05)
    k1, k2 = (S['kappa'].get('1.0', {}), S['kappa'].get(str(STOP_KAPPA), {}))
    S['R2a_kappa2_rte_below_stop'] = bool(k2.get('dr_med_rte') is not None and k2['dr_med_rte'] < STOP_DOSE_RATIO)
    fa1, fa2 = (k1.get('flip_argmax_rate'), k2.get('flip_argmax_rate'))
    S['R2b_kappa2_flip_drop'] = bool(fa1 and fa2 is not None and (fa2 < 0.9 * fa1))
    S['R2b_flip_rel_drop'] = (fa2 - fa1) / fa1 if fa1 and fa2 is not None else None
    o1, o2 = (k1.get('other_rate'), k2.get('other_rate'))
    S['R2c_kappa2_other_up'] = bool(o1 is not None and o2 is not None and (o2 > o1 + 1e-09))
    S['R2_trigger'] = bool(S['R2a_kappa2_rte_below_stop'] or S['R2b_kappa2_flip_drop'] or S['R2c_kappa2_other_up'])
    S['R2_kappa2_rte_below_stop'] = S['R2a_kappa2_rte_below_stop']
    e1 = k1.get('empty_rate')
    e2 = k2.get('empty_rate')
    S['R3_kappa2_collapse'] = bool(e1 is not None and e2 is not None and (e2 - e1 > 0.05))
    if k1.get('f_route') and k2.get('f_route'):
        d_rel = (k2['f_rel'] - k1['f_rel']) / k1['f_rel'] if k1.get('f_rel') else None
        d_rte = (k2['f_route'] - k1['f_route']) / k1['f_route']
        S['C2_flip_drop_rel'] = d_rel
        S['C2_flip_drop_rte'] = d_rte
        S['C2_routing_hit_harder'] = bool(d_rte is not None and d_rel is not None and (d_rte < d_rel))
        S['C2_lr_up'] = bool(k1.get('lr') and k2.get('lr') and (k2['lr'] > k1['lr']))
        S['C2_lr_change'] = (k2['lr'] - k1['lr']) / k1['lr'] if k1.get('lr') and k2.get('lr') else None
    S['sv_degenerate_rate'] = _rate([r.get('lev_caa') is not None and r['lev_caa'] < 1e-08 for r in recs])

    def _k_for(key):
        d1, d2 = (k1.get(key), k2.get(key))
        if d1 is None or d2 is None or d2 <= d1:
            return None
        return 1.0 + (DOSE_OK_T - d1) / (d2 - d1) * (STOP_KAPPA - 1.0)
    S['kappa_for_dose08_rel'] = _k_for('dr_med_rel')
    S['kappa_for_dose08_rte'] = _k_for('dr_med_rte')
    if S['kappa_for_dose08_rel'] and S['kappa_for_dose08_rte']:
        S['kappa_gap_ratio'] = S['kappa_for_dose08_rte'] / S['kappa_for_dose08_rel']
    return S

def main_run(args):
    ds, model = (args.dataset, args.model)
    dev = f'cuda:{args.gpu}'
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    layer, layers = caa_layer(ds, model, args.window)
    scan = load_scan(ds, model)
    hp = hard_pool(ds, scan['records'])
    if args.case_ids_file:
        src = json.load(open(args.case_ids_file if os.path.isabs(args.case_ids_file) else os.path.join(HERE, args.case_ids_file)))
        sel = cases_from_ids(hp, src['case_ids'])
        print(f'[case-ids] 复用 {os.path.basename(args.case_ids_file)} 的 {len(src['case_ids'])} ids → 命中 {len(sel)}')
    else:
        sel = select_cases(hp, args.n, SEED)
    apc_list = tuple((float(x) for x in str(args.apc).split(',') if x.strip() != ''))
    print('=' * 100)
    print(f'CAA sensitivity  {ds}/{model}  window={args.window}  layer={layer}  tag={args.tag}  HARD n={len(hp)} → 抽 {len(sel)}（rel {sum((1 for r in sel if r['is_release']))} / rte {sum((1 for r in sel if not r['is_release']))}）  GRIDS={GRIDS}  KAPPAS={KAPPAS}  APC={apc_list}')
    print('=' * 100)
    tok = AutoTokenizer.from_pretrained(models(ds)[model])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(models(ds)[model], torch_dtype=torch.float16, device_map={'': dev})
    mdl.eval()
    max_new_ = max_new(ds)
    t0 = time.time()
    records = []
    for i, rec0 in enumerate(sel):
        records.append(run_case(mdl, tok, ds, rec0, layer, dev, max_new_, pool=hp, apc_list=apc_list))
        if (i + 1) % 20 == 0:
            print(f'  [{i + 1}/{len(sel)}] {time.time() - t0:.0f}s', flush=True)
    out = {'dataset': DATASETS[ds]['name'], 'dataset_key': ds, 'model': model, 'window': args.window, 'layer': layer, 'n': len(sel), 'seed': SEED, 'grids': list(GRIDS), 'kappas': list(KAPPAS), 'apcs': list(apc_list), 'tag': args.tag, 'case_ids': [r['case_id'] for r in sel], 'records': records}
    path = args.out or os.path.join(HERE, f'caa_{args.tag}_{ds}_{model}.json')
    if not path.endswith('.json'):
        path += '.json'
    json.dump(out, open(path, 'w'), indent=1, ensure_ascii=False)
    S = summarize_one(out)
    json.dump(S, open(path[:-5] + '_summary.json', 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(S, indent=1, ensure_ascii=False))
    print(f'Saved: {path} (+ _summary.json)  Total {time.time() - t0:.0f}s')
    return 0

def rewrite_summaries(args):
    n = 0
    for p in sorted(glob.glob(os.path.join(HERE, f'caa_{args.tag}_*_summary.json'))):
        dpath = p[:-len('_summary.json')] + '.json'
        if not os.path.exists(dpath):
            continue
        S = summarize_one(json.load(open(dpath)))
        json.dump(S, open(p, 'w'), indent=1, ensure_ascii=False)
        n += 1
    print(f'rewrote {n} summaries (tag={args.tag})')
    return 0

def summarize(args):
    Ss = []
    for p in sorted(glob.glob(os.path.join(HERE, f'caa_{args.tag}_*_summary.json'))):
        Ss.append(json.load(open(p)))
    print('=' * 100)
    print(f'CAA sensitivity 汇总（tag={args.tag}，{len(Ss)} 格）')
    print('=' * 100)
    for S in Ss:
        print(f'\n--- {S['dataset']}/{S['model']}  n={S['n']} (rel {S['n_rel']}/rte {S['n_rte']}) ---')
        for g in [str(x) for x in GRIDS]:
            v = S['grid'].get(g, {})
            print(f'  grid={g:>2}: dose_med rel {v.get('dr_med_rel')} / rte {v.get('dr_med_rte')} / all {v.get('dr_med_all')}   used_shift {v.get('used_shift_med')}  kl {v.get('kl_med')}')
        for key in sorted(S.get('config', {})):
            v = S['config'][key]
            print(f'  cfg {key:>7}: dose_med rel {v.get('dr_med_rel')} / rte {v.get('dr_med_rte')}   flip_am {v.get('flip_argmax_rate')}  flip_em {v.get('flip_em_rate')}  empty {v.get('empty_rate')}  other {v.get('other_rate')}  ft {v.get('ft_rate')}  f_rel {v.get('f_rel')} / f_route {v.get('f_route')} → LR {v.get('lr')}')
        print(f'  R1 freeze grid=20: {S.get('R1_freeze_grid20')} (diff={S.get('R1_grid20_vs_40_rel_diff')})')
        print(f'  R2 trigger: {S.get('R2_trigger')}  [a={S.get('R2a_kappa2_rte_below_stop')} b={S.get('R2b_kappa2_flip_drop')} c={S.get('R2c_kappa2_other_up')}]  flip_drop={S.get('R2b_flip_rel_drop')}')
        print(f'  R3 κ=2 collapse: {S.get('R3_kappa2_collapse')}   C2 routing_hit_harder={S.get('C2_routing_hit_harder')} lr_up={S.get('C2_lr_up')}')
    return 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default=None, choices=list(DATASETS))
    ap.add_argument('--model', default=None)
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--window', default='late', choices=['early', 'late'])
    ap.add_argument('--n', type=int, default=N_CASES)
    ap.add_argument('--out', default=None)
    ap.add_argument('--tag', default=SENS_TAG, help='产物前缀（sens400 / apc2x2）')
    ap.add_argument('--apc', default='0', help='APC 系数列表，逗号分隔（如 0,0.1）')
    ap.add_argument('--case-ids-file', default=None, help='复用某 JSON 的 case_ids（C1）')
    ap.add_argument('--summarize', action='store_true', help='零 GPU：汇总已有结果')
    ap.add_argument('--rewrite-summaries', action='store_true', help='零 GPU：按当前 summarize_one 重写 _summary.json（回填新字段）')
    args = ap.parse_args()
    if args.rewrite_summaries:
        return rewrite_summaries(args)
    if args.summarize:
        return summarize(args)
    if not args.dataset or not args.model:
        ap.error('非 --summarize 必须指定 --dataset 与 --model')
    if args.model not in models(args.dataset):
        ap.error(f'--model 必须属于 {args.dataset}: {list(models(args.dataset))}')
    return main_run(args)
if __name__ == '__main__':
    raise SystemExit(main() or 0)
