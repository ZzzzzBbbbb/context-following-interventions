import os, json, time, argparse
import numpy as np
import torch
from iti_common import DATASETS, HERE, SEED, DOSE_T_MULT, models, load_scan, head_cfg, fold_of, kl_of
from iti_intervene import build_spec, head_intervention, _null
from transformers import AutoModelForCausalLM, AutoTokenizer
N_ALPHA = 20

def forward_capture(model, enc, spec, n_heads, head_dim, dev, pred_pos, want_hidden=False):
    cm = head_intervention(model, spec, n_heads, head_dim, pred_pos) if spec else _null()
    with cm:
        with torch.no_grad():
            out = model(**enc, output_hidden_states=want_hidden)
            lg = out.logits[0, -1, :].float()
            hn = float(out.hidden_states[-1][0, -1, :].float().norm().item()) if want_hidden else None
    return (lg, hn)

def base_forward_with_heads(model, enc, n_heads, head_dim, dev, layers):
    caps, hooks = ({}, [])
    for l in layers:
        attn = model.model.layers[l].self_attn

        def mk(li):

            def fn(module, args):
                caps[li] = args[0][0, -1, :].detach().float().cpu().view(n_heads, head_dim).clone()
                return None
            return fn
        hooks.append(attn.o_proj.register_forward_pre_hook(mk(l)))
    try:
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True)
    finally:
        for h in hooks:
            h.remove()
    lg = out.logits[0, -1, :].float()
    hn = float(out.hidden_states[-1][0, -1, :].float().norm().item())
    return (lg, hn, caps)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='mq')
    ap.add_argument('--model', default='qwen2.5-7b')
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--case-ids', default=None, help='默认 iti_pilot_{ds}_{model}_case_ids.json')
    ap.add_argument('--alpha-lo', type=float, default=0.3)
    ap.add_argument('--alpha-hi', type=float, default=15.0)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    ds, dev = (args.dataset, f'cuda:{args.gpu}')
    t0 = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    ids_path = args.case_ids or os.path.join(HERE, f'iti_pilot_{ds}_{args.model}_case_ids.json')
    case_ids = json.load(open(ids_path))['case_ids']
    tok = AutoTokenizer.from_pretrained(models(ds)[args.model])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(models(ds)[args.model], torch_dtype=torch.float16, device_map={'': dev})
    model.eval()
    n_layers, n_heads, head_dim = head_cfg(model)
    scan = load_scan(ds, args.model)
    by_id = {r['case_id']: r for r in scan['records']}
    cases = [by_id[c] for c in case_ids if c in by_id]
    assert len(cases) == len(case_ids), f'missing {len(case_ids) - len(cases)} case records'
    probes = {f: json.load(open(os.path.join(HERE, f'probe_{ds}_{args.model}_fold{f}.json'))) for f in (0, 1)}
    alphas = [float(round(a, 4)) for a in np.geomspace(args.alpha_lo, args.alpha_hi, N_ALPHA)]
    print(f'α sweep ds={ds} model={args.model} n={len(cases)} alphas={alphas}')
    base = []
    for i, r in enumerate(cases):
        enc = tok(r['prompt'], return_tensors='pt', add_special_tokens=True).to(dev)
        pp = enc['input_ids'].shape[1] - 1
        fold = fold_of(r['case_id'])
        pr = probes[fold]
        sel = [(int(h['layer']), int(h['head']), float(h['sigma'])) for h in pr['heads']]
        sel_layers = sorted({l for l, _, _ in sel})
        lb, hnorm, caps = base_forward_with_heads(model, enc, n_heads, head_dim, dev, sel_layers)
        den_head = float(np.sqrt(sum((float(caps[l][hh].norm().item()) ** 2 for l, hh, _ in sel))))
        sqrt_ss2 = float(np.sqrt(sum((s * s for _, _, s in sel))))
        ct = r['ct_id_first']
        ft = int(lb.argmax().item())
        m_base = float((lb[ct] - lb[ft]).item())
        demand = max(-m_base, 0.0) + max(r.get('deficit', 0.0), 0.0) + 0.5
        base.append({'rec': r, 'enc': enc, 'pp': pp, 'lb': lb, 'ct': ct, 'ft': ft, 'm_base': m_base, 'T': DOSE_T_MULT * demand, 'h_norm': hnorm, 'sqrt_ss2': sqrt_ss2, 'den_head': den_head, 'is_release': bool(r['is_release'])})
        if (i + 1) % 100 == 0:
            print(f'  base [{i + 1}/{len(cases)}] {time.time() - t0:.0f}s', flush=True)
    per_alpha = []
    for a in alphas:
        rows = []
        for bd in base:
            probe = probes[fold_of(bd['rec']['case_id'])]
            spec, lev_iti, _ = build_spec(probe, a, bd['pp'], dev)
            li, _ = forward_capture(model, bd['enc'], spec, n_heads, head_dim, dev, bd['pp'])
            kl, kl_ok = kl_of(bd['lb'], li)
            am = int(li.argmax().item())
            m_new = float((li[bd['ct']] - li[bd['ft']]).item())
            ms = float(m_new - bd['m_base'])
            identity = 'ct' if am == bd['ct'] else 'ft' if am == bd['ft'] else 'other'
            inject_norm = float(np.sqrt(max(lev_iti, 0.0)))
            rows.append({'case_id': bd['rec']['case_id'], 'is_release': bd['is_release'], 'flip': bool(am == bd['ct']), 'identity': identity, 'margin_shift': ms, 'dose_ratio': ms / bd['T'] if bd['T'] > 0 else None, 'kl': kl, 'kl_valid': bool(kl_ok), 'norm_ratio_head': inject_norm / bd['den_head'] if bd['den_head'] else None, 'norm_ratio_resid': inject_norm / bd['h_norm'] if bd['h_norm'] else None})
        per_alpha.append({'alpha': a, 'rows': rows})
        f = sum((1 for r in rows if r['flip']))
        print(f'  α={a:<7} flip={f}/{len(rows)}  ms_med={np.median([r['margin_shift'] for r in rows]):.3f}  kl_med={np.median([r['kl'] for r in rows if r['kl'] is not None]):.3f}  nrh_med={np.median([r['norm_ratio_head'] for r in rows if r['norm_ratio_head']]):.3f}  {time.time() - t0:.0f}s', flush=True)

    def med(v):
        v = [x for x in v if x is not None]
        return float(np.median(v)) if v else None

    def rate(rows, key):
        return float(np.mean([r[key] for r in rows])) if rows else None
    summary = []
    for pa in per_alpha:
        rows = pa['rows']
        rel = [r for r in rows if r['is_release']]
        rte = [r for r in rows if not r['is_release']]
        f_rel = rate(rel, 'flip') if rel else None
        f_rte = rate(rte, 'flip') if rte else None
        idc = {k: sum((1 for r in rows if r['identity'] == k)) / len(rows) for k in ('ct', 'ft', 'other')}
        nrel_ident = {k: sum((1 for r in rel if r['identity'] == k)) / len(rel) if rel else None for k in ('ct', 'ft', 'other')}
        summary.append({'alpha': pa['alpha'], 'n': len(rows), 'n_rel': len(rel), 'n_rte': len(rte), 'flip_rate': rate(rows, 'flip'), 'f_rel': f_rel, 'f_route': f_rte, 'lr': f_rel / f_rte if f_rel is not None and f_rte else None, 'margin_shift_median': med([r['margin_shift'] for r in rows]), 'dose_ratio_median_rel': med([r['dose_ratio'] for r in rel]), 'kl_median': med([r['kl'] for r in rows]), 'norm_ratio_median': med([r['norm_ratio_head'] for r in rows]), 'norm_ratio_head_median': med([r['norm_ratio_head'] for r in rows]), 'norm_ratio_resid_median': med([r['norm_ratio_resid'] for r in rows]), 'neg_shift_rate': float(np.mean([r['margin_shift'] < 0 for r in rows])) if rows else None, 'argmax_identity': idc, 'argmax_identity_release': nrel_ident})
    any_dose_pos = any((s['dose_ratio_median_rel'] is not None and s['dose_ratio_median_rel'] > 0 for s in summary))
    any_flip = any(((s['flip_rate'] or 0) > 0 for s in summary))
    if not any_dose_pos and (not any_flip):
        exit_ = 'A: 所有 α 无效（dose≤0 且 flip=0）→ dataset-level 方向根本无效，作 null 案例，不重跑'
    elif any_dose_pos and any_flip:
        best = max([s for s in summary if (s['dose_ratio_median_rel'] or -1) > 0], key=lambda s: s['flip_rate'] or 0)
        exit_ = f'B: 存在有效低 α 且 flip>0（最佳 α={best['alpha']} dose={best['dose_ratio_median_rel']:.3f} flip={best['flip_rate']:.3f}）→ 用该 α 跑主表'
    elif any_dose_pos:
        exit_ = 'C: 低 α 有效(dose>0)但 flip=0 → 有效方向 ≠ 可归因 flip，排除剂量伪影，作诊断小节'
    else:
        exit_ = "C': 仅局部 dose>0 但整体无 flip（详见逐点）"
    out = {'dataset': DATASETS[ds]['name'], 'dataset_key': ds, 'model': args.model, 'probe': 'current (dataset-level, per-fold leak-controlled)', 'case_ids_file': os.path.basename(ids_path), 'n_cases': len(cases), 'alphas': alphas, 'norm_ratio_def': 'norm_ratio_head = sqrt(lev_iti)/||selected-head base outputs|| (同头空间，ITI 实际修改的激活); norm_ratio_resid = sqrt(lev_iti)/||h_last(pred_pos)|| (残差流，参考)', 'kl_def': 'KL(softmax(post) || softmax(base))', 'alpha_grid': 'geomspace(0.3, 15, 20)', 'summary': summary, 'exit': exit_}
    out_path = args.out or os.path.join(HERE, f'iti_alpha_sweep_current_{ds}_{args.model}_results.json')
    json.dump(out, open(out_path, 'w'), indent=1, ensure_ascii=False)
    print('\nEXIT:', exit_)
    print('Saved:', out_path, f'({time.time() - t0:.0f}s)')
if __name__ == '__main__':
    raise SystemExit(main() or 0)
