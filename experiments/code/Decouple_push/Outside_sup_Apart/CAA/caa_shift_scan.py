import os, json, time, argparse
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from caa_common import DATASETS, SEED, KL_MAX, NORM_CAP_KAPPA, KEY, ARM, HERE, common, models, windows, max_new, em_official, load_scan, caa_layer, hard_pool, build_contrast_pair
from caa_intervene import resid_intervention, get_residual_at
GRID_IN_CAP = 10
EXTRA_BEYOND = 2
MONO_TOL = 0.001

def scan_one(model, tok, enc, layer, pp, sv_h, sv_norm, lb, ct, ft, m_base, cap_coef, dev):
    grid = list(np.linspace(0.0, cap_coef, GRID_IN_CAP))
    for k in range(1, EXTRA_BEYOND + 1):
        grid.append(cap_coef * (1.0 + k))
    lb_lp = F.log_softmax(lb, dim=-1)
    out = []
    for coef in grid:
        spec = {layer: (pp, coef * sv_h)} if coef > 0 else {}
        with resid_intervention(model, spec):
            with torch.no_grad():
                li = model(**enc).logits[0, -1, :].float()
        m_new = float((li[ct] - li[ft]).item())
        kl = F.kl_div(lb_lp, F.log_softmax(li, dim=-1), log_target=True, reduction='sum').item()
        out.append({'coef': float(coef), 'shift': float(m_new - m_base), 'm_new': m_new, 'kl': float(kl)})
    return out

def classify(traj, cap_coef, T):
    in_cap = [p for p in traj if p['coef'] <= cap_coef * 1.0001]
    shifts = np.array([p['shift'] for p in in_cap], dtype=float)
    mx = float(shifts.max()) if shifts.size else 0.0
    diffs = np.diff(shifts) if shifts.size > 1 else np.array([0.0])
    monotone = bool((diffs >= -MONO_TOL).all())
    argmax_i = int(np.argmax(shifts)) if shifts.size else 0
    beyond = [p for p in traj if p['coef'] > cap_coef * 1.0001]
    if mx <= 0.0:
        lab = 'DIRECTION'
    elif monotone:
        lab = 'MONOTONE_SLOW'
    else:
        lab = 'NON_MONOTONE'
    ev = {'max_shift_in_cap': mx, 'monotone_in_cap': monotone, 'argmax_idx': argmax_i, 'argmax_coef': float(in_cap[argmax_i]['coef']) if in_cap else None, 'T': float(T), 'max_over_T': mx / T if T else None, 'shift_at_cap': float(shifts[-1]) if shifts.size else None, 'beyond_cap_max_shift': max((p['shift'] for p in beyond)) if beyond else None, 'peak_inside_cap': bool(argmax_i < len(shifts) - 1) if shifts.size else False}
    return (lab, ev)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='cf', choices=list(DATASETS))
    ap.add_argument('--model', required=True)
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--window', default='late', choices=['early', 'late'])
    ap.add_argument('--n', type=int, default=20, help='每类（负 shift / 达标）取多少条')
    ap.add_argument('--src', default=None, help='已跑 JSON（默认 HERE/caa_{ds}_{model}_{window}.json）')
    args = ap.parse_args()
    ds, m = (args.dataset, args.model)
    dev = f'cuda:{args.gpu}'
    t0 = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    layer, layers = caa_layer(ds, m, args.window)
    src = args.src or os.path.join(HERE, f'caa_{ds}_{m}_{args.window}.json')
    prev = json.load(open(src))['records']
    pool_full = hard_pool(ds, load_scan(ds, m)['records'])
    rng = np.random.RandomState(SEED)
    neg = [r for r in prev if r.get('margin_shift') is not None and r['margin_shift'] < 0][:args.n]
    pos = [r for r in prev if r.get('margin_shift') is not None and r['margin_shift'] > 0][:args.n]
    sel = [('neg', r) for r in neg] + [('pos', r) for r in pos]
    tok = AutoTokenizer.from_pretrained(models(ds)[m])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(models(ds)[m], torch_dtype=torch.float16, device_map={'': dev})
    model.eval()
    print('=' * 96)
    print(f'shift(coef) 轨迹扫描  ds={ds} model={m} window={args.window} layer={layer}  n_neg={len(neg)} n_pos={len(pos)}  kappa={NORM_CAP_KAPPA}')
    print('=' * 96)
    rows = []
    for tag, r0 in sel:
        rec = next((x for x in pool_full if x['case_id'] == r0['case_id']), None)
        if rec is None:
            continue
        enc = tok(rec['prompt'], return_tensors='pt', add_special_tokens=True).to(dev)
        pp = enc['input_ids'].shape[1] - 1
        with torch.no_grad():
            lb = model(**enc).logits[0, -1, :].float()
        ct = rec['ct_id_first']
        ft = int(lb.argmax().item())
        m_base = float((lb[ct] - lb[ft]).item())
        ft_eff = tok.decode([ft]).strip() or (rec.get('ft_str') or '')
        rec_eff = dict(rec)
        rec_eff['ft_str'] = ft_eff
        p_plus, p_minus, _, _, _ = build_contrast_pair(ds, rec_eff, pool_full, rng)
        ep = tok(p_plus, return_tensors='pt', add_special_tokens=True).to(dev)
        em = tok(p_minus, return_tensors='pt', add_special_tokens=True).to(dev)
        h_plus = get_residual_at(model, ep, layer, ep['input_ids'].shape[1] - 1)
        h_minus = get_residual_at(model, em, layer, em['input_ids'].shape[1] - 1)
        sv = h_plus - h_minus
        sv_norm = float(sv.norm().item())
        sv_h = sv.half().to(dev)
        h_pred = get_residual_at(model, enc, layer, pp)
        h_norm = float(h_pred.norm().item())
        cap = NORM_CAP_KAPPA * h_norm / sv_norm if sv_norm > 0 else 0.0
        demand = rec.get('demand')
        T = 2.0 * demand if demand is not None else float('nan')
        traj = scan_one(model, tok, enc, layer, pp, sv_h, sv_norm, lb, ct, ft, m_base, cap, dev)
        lab, ev = classify(traj, cap, T)
        rows.append({'case_id': rec['case_id'], 'group': tag, 'is_release': rec['is_release'], 'ct_rank_base': rec['ct_rank_base'], 'demand': demand, 'T': T, 'm_base': m_base, 'sv_norm': sv_norm, 'h_pred_norm': h_norm, 'cap_coef': cap, 'prev_margin_shift': r0.get('margin_shift'), 'prev_dose_ratio': r0.get('dose_ratio'), 'label': lab, 'evidence': ev, 'traj': traj})
        print(f'  [{tag}] {rec['case_id'][:26]:26s} T={T:6.2f} cap={cap:6.3f} maxshift={ev['max_shift_in_cap']:+7.3f} ({ev['max_over_T']:.2f}T) mono={str(ev['monotone_in_cap'])[:1]} peak_in={str(ev['peak_inside_cap'])[:1]} -> {lab}', flush=True)
    from collections import Counter
    cnt = Counter((r['label'] for r in rows))
    print('\n' + '=' * 96)
    print(f'判读汇总（{len(rows)} 条）: ' + ', '.join((f'{k}={v}' for k, v in cnt.most_common())))
    print('  DIRECTION      = 方向不对齐 -> 修 sv（对比对/末 token/归一化）')
    print('  NON_MONOTONE   = 非单调有峰 -> 改网格搜索取峰（二分失效）')
    print('  MONOTONE_SLOW  = 单调但太慢 -> 提效率（多对平均降 ‖sv‖ / 放宽 κ）')
    print('=' * 96)
    out = os.path.join(HERE, f'caa_shift_scan_{ds}_{m}.json')
    json.dump({'dataset': ds, 'model': m, 'window': args.window, 'layer': layer, 'kappa': NORM_CAP_KAPPA, 'grid_in_cap': GRID_IN_CAP, 'extra_beyond': EXTRA_BEYOND, 'n': len(rows), 'label_counts': dict(cnt), 'records': rows}, open(out, 'w'), indent=1, ensure_ascii=False)
    print(f'Saved: {out}   Total: {time.time() - t0:.0f}s')
    return 0
if __name__ == '__main__':
    raise SystemExit(main() or 0)
