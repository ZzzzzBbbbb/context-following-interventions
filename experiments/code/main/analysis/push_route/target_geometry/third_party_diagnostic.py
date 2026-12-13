import json
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp1_tb import HERE, MODELS, DS_ORDER, merge_cell, mean_block

def classify_release(cases):
    counts = {'ft': 0, 'ct': 0, 'runner_up': 0, 'other': 0}
    third_reasons = {'rose': 0, 'ft_fell_more': 0, 'other': 0, 'not_in_topk': 0}
    third_rows = []
    n = 0
    for c in cases:
        if not c['is_release']:
            continue
        am = c.get('peak_argmax')
        if am is None:
            continue
        n += 1
        rk2 = c['rk2']
        if am == c['ft']:
            counts['ft'] += 1
        elif am == c['ct']:
            counts['ct'] += 1
        elif am == rk2:
            counts['runner_up'] += 1
        else:
            counts['other'] += 1
            dg = c.get('peak_dlogit')
            if dg is None or am not in c['topk_ids']:
                third_reasons['not_in_topk'] += 1
                third_rows.append({'case_id': c['case_id'], 'reason': 'not_in_topk'})
                continue
            idx = c['topk_ids'].index(am)
            d_cap = dg[idx]
            d_ft = dg[0]
            if d_cap > 0:
                reason = 'rose'
            elif d_ft < 0 and abs(d_ft) > abs(d_cap):
                reason = 'ft_fell_more'
            else:
                reason = 'other'
            third_reasons[reason] += 1
            third_rows.append({'case_id': c['case_id'], 'reason': reason, 'dlogit_captured': float(d_cap), 'dlogit_ft': float(d_ft)})
    third = counts['other']
    f_third = third / n if n else None
    return {'n_release': n, 'counts': counts, 'f_third_rel': f_third, 'third_reasons': third_reasons, 'n_third': third, 'third_rows': third_rows}

def main():
    per_cell = {}
    per_ds_pool = {ds: {'counts': {'ft': 0, 'ct': 0, 'runner_up': 0, 'other': 0}, 'third_reasons': {'rose': 0, 'ft_fell_more': 0, 'other': 0, 'not_in_topk': 0}, 'n_release': 0, 'n_third': 0} for ds in DS_ORDER}
    for ds in DS_ORDER:
        for model in MODELS:
            cases, _ = merge_cell(ds, model)
            res = classify_release(cases)
            per_cell[f'{ds}|{model}'] = {'dataset': ds, 'model': model, 'n_release': res['n_release'], 'counts': res['counts'], 'f_third_rel': res['f_third_rel'], 'n_third': res['n_third'], 'third_reasons': res['third_reasons'], 'third_reason_frac': {k: v / res['n_third'] if res['n_third'] else None for k, v in res['third_reasons'].items()}}
            agg = per_ds_pool[ds]
            agg['n_release'] += res['n_release']
            agg['n_third'] += res['n_third']
            for k in agg['counts']:
                agg['counts'][k] += res['counts'][k]
            for k in agg['third_reasons']:
                agg['third_reasons'][k] += res['third_reasons'][k]
    per_ds = {}
    for ds, a in per_ds_pool.items():
        n = a['n_release']
        third = a['n_third']
        per_ds[ds] = {'n_release': n, 'counts': a['counts'], 'n_third': third, 'f_third_rel': third / n if n else None, 'f_third_rel_ci': mean_block([1.0] * third + [0.0] * (n - third))['ci'] if n else None, 'third_reasons': a['third_reasons'], 'third_reason_frac': {k: v / third if third else None for k, v in a['third_reasons'].items()}}
    out = {'meta': {'experiment': 'third-party capture diagnostic (release bucket, peak coef)', 'design': 'main/analysis/push_route/target_geometry/re1.md §2.6', 'categories': '{ft, ct, runner-up=topk_ids[1], other}', 'f_third_rel': 'P(argmax_post not in {ft, ct, runner-up}) on the release bucket', 'reason': "for third captures: 'rose' (dlogit_captured>0) vs 'ft_fell_more' (|dlogit_ft|>|dlogit_captured|, ft<0) vs 'other' / 'not_in_topk'", 'naming': 'descriptive diagnostic; NOT identification evidence', 'lr_note': 'No likelihood-ratio fields are computed or reported anywhere.'}, 'per_dataset': per_ds, 'per_cell': per_cell}
    with open(os.path.join(HERE, 'third_party_diagnostic.json'), 'w') as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    write_md(out)
    print('wrote third_party_diagnostic.json + third_party_diagnostic.md')
    for ds in DS_ORDER:
        print(f'  {ds}: f_third_rel={per_ds[ds]['f_third_rel']:.3f} (n_third={per_ds[ds]['n_third']}/{per_ds[ds]['n_release']}) reasons={per_ds[ds]['third_reason_frac']}')

def _num(x, nd=3):
    return '—' if x is None else f'{x:.{nd}f}'

def write_md(out):
    L = []
    L.append('# Third-party capture diagnostic (release bucket)\n')
    L.append("> Zero GPU. Design: `re1.md` §2.6. Classifies the post-intervention argmax at the main-table peak coef on the release bucket into {ft, ct, runner-up, other}, and for third-party captures asks whether the captured token **rose** (`dlogit > 0`) or whether **ft fell more**. Directly addresses the review's `f_third_rel` source-indeterminacy.\n")
    L.append('> Descriptive diagnostic (appendix-level), **not identification evidence**. No LR.\n')
    L.append('\n## 1. f_third_rel per dataset (release bucket, peak coef)\n')
    L.append('| dataset | n_release | f_third_rel | 95% CI | n_third |')
    L.append('|---|---:|---|---:|---:|')
    for ds in DS_ORDER:
        d = out['per_dataset'][ds]
        ci = d.get('f_third_rel_ci')
        L.append(f'| {ds} | {d['n_release']} | {_num(d['f_third_rel'])} | {('—' if not ci else f'[{ci[0]:.3f}, {ci[1]:.3f}]')} | {d['n_third']} |')
    L.append('')
    L.append('> **Not a uniform ~50%**: the value is strongly dataset-dependent (CF is low), so it must be reported per dataset.\n')
    L.append('\n## 2. Argmax composition per dataset (release bucket)\n')
    L.append('| dataset | ft | ct | runner-up | other |')
    L.append('|---|---:|---:|---:|---:|')
    for ds in DS_ORDER:
        c = out['per_dataset'][ds]['counts']
        n = out['per_dataset'][ds]['n_release'] or 1
        L.append(f'| {ds} | {c['ft'] / n:.3f} | {c['ct'] / n:.3f} | {c['runner_up'] / n:.3f} | {c['other'] / n:.3f} |')
    L.append('')
    L.append('> In release, `ct == runner-up`, so the `ct` and `runner-up` columns coincide by construction.\n')
    L.append('\n## 3. Third-party capture: why did it win? (fractions over third captures)\n')
    L.append('| dataset | n_third | rose (Δ>0) | ft fell more | other | not in top-K |')
    L.append('|---|---:|---:|---:|---:|---:|')
    for ds in DS_ORDER:
        d = out['per_dataset'][ds]
        fr = d['third_reason_frac']
        L.append(f'| {ds} | {d['n_third']} | {_num(fr['rose'])} | {_num(fr['ft_fell_more'])} | {_num(fr['other'])} | {_num(fr['not_in_topk'])} |')
    L.append('')
    L.append("> `rose` = the capturing token's own logit increased; `ft_fell_more` = the capturing token did not rise, but `ft` fell further (so it took the top by default); `not_in_topk` = the capturing token was not in the baseline top-K (its Δ is unknown).\n")
    fr = [out['per_dataset'][ds]['third_reason_frac']['ft_fell_more'] for ds in DS_ORDER]
    fr = [x for x in fr if x is not None]
    lo, hi = (min(fr), max(fr)) if fr else (None, None)
    L.append(f'> **Interpretation:** {_num(lo * 100 if lo is not None else None, 0)}–{_num(hi * 100 if hi is not None else None, 0)}% of third-party captures are **`ft_fell_more`** — the capturing token does **not** itself rise; it takes the top because the incumbent `ft` is suppressed further than it is. So the capture is a **relative / displacement effect** (push suppresses `ft`, and whichever token is least co-suppressed takes over), **not** an active third token gaining mass. This supports a geometric/relative reading of the release-bucket flips and, together with the low CF rate, explains why `f_third_rel` is not a uniform ~50%.\n')
    L.append('\n## 4. Per-cell f_third_rel\n')
    L.append('| dataset | model | n_release | f_third_rel | n_third |')
    L.append('|---|---|---:|---|---:|')
    for k, v in out['per_cell'].items():
        L.append(f'| {v['dataset']} | {v['model']} | {v['n_release']} | {_num(v['f_third_rel'])} | {v['n_third']} |')
    L.append('\n## 5. Discipline notes\n')
    L.append('- Appendix-level descriptive diagnostic; **not** identification evidence (design §1.8).')
    L.append('- `dlogit` values are single-sample fresh-forward (ct-blind peak coef); the 4 qwen2.5-instruct cells with pre-existing peak discrepancies are used as self-consistent values (main table not regenerated).')
    with open(os.path.join(HERE, 'third_party_diagnostic.md'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')
if __name__ == '__main__':
    main()
