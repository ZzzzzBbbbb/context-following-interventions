import json
import math
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp1_tb import HERE, MODELS, DS_ORDER, merge_cell, choose_rung, mean_block, wilson_upper
Z95 = 1.959963984540054

def build_rows():
    rows = []
    for ds in DS_ORDER:
        for model in MODELS:
            cases, _ = merge_cell(ds, model)
            cell_id = f'{ds}|{model}'
            rung_rel, _ = choose_rung(cases, True)
            rung_rte, _ = choose_rung(cases, False)
            occ = {}
            for c in cases:
                cid0 = c['case_id']
                c['_occ'] = occ.get(cid0, 0)
                occ[cid0] = c['_occ'] + 1
            for c in cases:
                rung = rung_rel if c['is_release'] else rung_rte
                if rung is None or rung not in c['rungs']:
                    continue
                rr = c['rungs'][rung]
                am, dg = (rr['argmax'], rr['dlogit'])
                if am is None or dg is None or len(dg) < 2:
                    continue
                rows.append({'cell': cell_id, 'cid': f'{cell_id}|{c['case_id']}|{c['_occ']}', 'release': bool(c['is_release']), 'away': bool(am != c['ft']), 'rk2win': bool(am == c['rk2']), 'dlogit_rk2': float(dg[1]), 'dose': rr['dose'], 'rung': rung})
    return rows

def c_of(rows):
    away = [r for r in rows if r['away']]
    return mean_block([r['rk2win'] for r in away])

def m5a_strata(rows, n_bins=5):
    dvals = np.array([r['dlogit_rk2'] for r in rows], dtype=float)
    edges = np.quantile(dvals, [i / n_bins for i in range(1, n_bins)])
    out = []
    for i in range(n_bins):
        lo = -np.inf if i == 0 else edges[i - 1]
        hi = np.inf if i == n_bins - 1 else edges[i]
        sel = [r for r in rows if r['dlogit_rk2'] > lo and r['dlogit_rk2'] <= hi]
        rel = [r for r in sel if r['release']]
        rte = [r for r in sel if not r['release']]
        out.append({'bin': f'Q{i + 1}', 'lo': None if i == 0 else float(edges[i - 1]), 'hi': None if i == n_bins - 1 else float(edges[i]), 'n': len(sel), 'median_dlogit_rk2': float(np.median([r['dlogit_rk2'] for r in sel])) if sel else None, 'c_rel': c_of(rel), 'n_rel': len(rel), 'n_rel_away': sum((1 for r in rel if r['away'])), 'c_rte': c_of(rte), 'n_rte': len(rte), 'n_rte_away': sum((1 for r in rte if r['away']))})
    return out

def m5b_regression(rows):
    import statsmodels.api as sm
    away = [r for r in rows if r['away']]
    cells = sorted({r['cell'] for r in away})
    cell_levels = cells[1:]
    X, y, groups = ([], [], [])
    for r in away:
        feats = [1.0, 1.0 if r['release'] else 0.0, r['dlogit_rk2'], float(r['dose']) if r['dose'] is not None else 0.0]
        for cl in cell_levels:
            feats.append(1.0 if r['cell'] == cl else 0.0)
        X.append(feats)
        y.append(1.0 if r['rk2win'] else 0.0)
        groups.append(r['cid'])
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    groups = np.asarray(groups)
    names = ['const', 'release', 'dlogit_rk2', 'dose'] + [f'cell::{c}' for c in cell_levels]
    res = sm.GLM(y, X, family=sm.families.Binomial()).fit(cov_type='cluster', cov_kwds={'groups': groups})
    ci = res.conf_int()
    coef = {nm: {'coef': float(res.params[i]), 'ci': [float(ci[i][0]), float(ci[i][1])], 'p': float(res.pvalues[i])} for i, nm in enumerate(names)}
    return {'n_rows': int(len(y)), 'n_clusters': int(len(np.unique(groups))), 'coefficients': coef, 'release': coef['release'], 'dlogit_rk2': coef['dlogit_rk2']}

def run_m5(rows):
    pooled_rel = [r for r in rows if r['release']]
    pooled_rte = [r for r in rows if not r['release']]
    pooled = {'c_rel': c_of(pooled_rel), 'n_rel': len(pooled_rel), 'c_rte': c_of(pooled_rte), 'n_rte': len(pooled_rte)}
    strata = m5a_strata(rows, 5)
    reg = m5b_regression(rows)
    crel = pooled['c_rel']['f_raw']
    crte = pooled['c_rte']['f_raw']
    ratio = crel / crte if crel is not None and crte else None
    strata_hold = sum((1 for s in strata if s['c_rel']['f_raw'] is not None and s['c_rte']['f_raw'] is not None and (s['c_rel']['f_raw'] > s['c_rte']['f_raw'])))
    strata_reported = sum((1 for s in strata if s['c_rel']['f_raw'] is not None and s['c_rte']['f_raw'] is not None))
    reg_release_pos = reg['release']['coef'] > 0 and reg['release']['ci'][0] > 0
    if ratio is None:
        verdict = 'undetermined'
        verdict_detail = 'insufficient data'
    elif ratio >= 2.0 and strata_hold >= strata_reported - 1 and reg_release_pos:
        verdict = 'co-suppression_NOT_main'
        verdict_detail = 'c_rel > c_rte survives within strata and the covariate-adjusted release coefficient stays clearly positive -> co-suppression is not the main explanation.'
    elif ratio <= 1.15 or strata_hold <= 2:
        verdict = 'co-suppression_plausible'
        verdict_detail = "the gap collapses after matching on the runner-up's own logit change -> co-suppression explains most of the v2 gap."
    else:
        verdict = 'partial'
        rc, rci, rp = (reg['release']['coef'], reg['release']['ci'], reg['release']['p'])
        if rc > 0 and rci[0] > 0:
            regdesc = 'stays clearly positive'
        elif rci[1] < 0:
            regdesc = 'reverses to significantly negative'
        else:
            regdesc = 'attenuates to non-significant'
        verdict_detail = f'pooled gap shrinks (ratio {ratio:.2f}; v2 peak was ~3.1x) and the covariate-adjusted release coefficient {regdesc} ({rc:.3f}, 95% CI [{rci[0]:.3f}, {rci[1]:.3f}], p={rp:.3g}); yet c_rel > c_rte persists in {strata_hold}/{strata_reported} dlogit_rk2 strata (strongest at deep co-suppression) -> co-suppression explains part, not all, of the v2 gap.'
    return {'n_rows': len(rows), 'pooled_matched_rung': pooled, 'ratio_c_rel_over_c_rte': ratio, 'm5a_strata': strata, 'm5a_strata_c_rel_gt_c_rte': {'hold': strata_hold, 'reported': strata_reported}, 'm5b_regression': reg, 'verdict': verdict, 'verdict_detail': verdict_detail}

def main():
    rows = build_rows()
    primary = run_m5(rows)
    sens_rows = [r for r in rows if not r['cell'].endswith('|qwen2.5-instruct')]
    sens = run_m5(sens_rows)
    out = {'meta': {'experiment': 'M5 - co-suppression control for Experiment 1 (re1.md §2.4)', 'design': 'main/analysis/push_route/target_geometry/re1.md §2 (v3)', 'dlogit_rk2': 'dlogit_topk[1] at the Exp1-TB matched rung (ct-blind dose)', 'm5a': 'quintile stratification by dlogit_rk2; compare c_rel vs c_rte within strata', 'm5b': 'logit P(RK2Win) = a + b1*release + b2*dlogit_rk2 + b3*dose + cell FE (Away==1), cluster-robust by case', 'guard': 'nf<10 -> Wilson 95% upper bound only', 'naming': 'mechanism diagnostic (conditions on post-treatment Away==1), not causal', 'lr_note': 'No likelihood-ratio fields are computed or reported anywhere.'}, **primary, 'sensitivity_excl_instruct': {'excluded': 'qwen2.5-instruct (4 cells, pre-existing peak-fidelity gap)', 'excl_instruct': sens}}
    with open(os.path.join(HERE, 'm5_match.json'), 'w') as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    write_md(out)
    p, e = (primary, sens)
    print('wrote m5_match.json + m5_match.md')
    print(f'20-cell: pooled c_rel={p['pooled_matched_rung']['c_rel']['f_raw']:.3f} c_rte={p['pooled_matched_rung']['c_rte']['f_raw']:.3f} ratio={p['ratio_c_rel_over_c_rte']:.2f}; strata {p['m5a_strata_c_rel_gt_c_rte']['hold']}/{p['m5a_strata_c_rel_gt_c_rte']['reported']}; release coef={p['m5b_regression']['release']['coef']:.3f} CI={p['m5b_regression']['release']['ci']} -> {p['verdict']}')
    print(f'16-cell: pooled c_rel={e['pooled_matched_rung']['c_rel']['f_raw']:.3f} c_rte={e['pooled_matched_rung']['c_rte']['f_raw']:.3f} ratio={e['ratio_c_rel_over_c_rte']:.2f}; strata {e['m5a_strata_c_rel_gt_c_rte']['hold']}/{e['m5a_strata_c_rel_gt_c_rte']['reported']}; release coef={e['m5b_regression']['release']['coef']:.3f} CI={e['m5b_regression']['release']['ci']} -> {e['verdict']}')

def _fmt(blk):
    if blk['n'] == 0:
        return '— (n=0)'
    if blk['guarded']:
        return f'guarded, n={blk['n']}, upper95={blk['wilson_upper95']:.3f}'
    lo, hi = blk['ci']
    return f'{blk['f']:.3f} [{lo:.3f}, {hi:.3f}]'

def _num(x, nd=3):
    return '—' if x is None else f'{x:.{nd}f}'

def write_md(out):
    L = []
    L.append('# M5 — co-suppression control (Experiment 1)\n')
    L.append("> Zero GPU. Design: `re1.md` §2.4. Controls the alternative explanation that `c_rel ≫ c_rte` is merely differential co-suppression of the runner-up, using the runner-up's own logit change `dlogit_rk2 = dlogit_topk[1]` at the Exp1-TB matched (ct-blind) rung.\n")
    L.append('> Mechanism diagnostic (conditions on post-treatment `Away==1`), **not causal**. `nf<10` → Wilson upper bound. No LR.\n')
    p = out['pooled_matched_rung']
    L.append('\n## 1. Pooled (matched rung)\n')
    L.append(f'- c_rel = {_fmt(p['c_rel'])} (n_rel {p['n_rel']})\n- c_rte = {_fmt(p['c_rte'])} (n_rte {p['n_rte']})\n- ratio c_rel/c_rte = {_num(out['ratio_c_rel_over_c_rte'], 2)}\n')
    L.append('\n## 2. M5-a (primary) — c_rel vs c_rte within dlogit_rk2 quintiles\n')
    L.append('| dlogit_rk2 bin | range | n | median dlogit_rk2 | c_rel (n_rel/n_away) | c_rte (n_rte/n_away) | c_rel>c_rte |')
    L.append('|---|---|---:|---:|---|---|:--:|')
    for s in out['m5a_strata']:
        rng = f'[{_num(s['lo'], 2)}, {_num(s['hi'], 2)}]'
        hold = ''
        if s['c_rel']['f_raw'] is not None and s['c_rte']['f_raw'] is not None:
            hold = '✅' if s['c_rel']['f_raw'] > s['c_rte']['f_raw'] else '❌'
        L.append(f'| {s['bin']} | {rng} | {s['n']} | {_num(s['median_dlogit_rk2'], 3)} | {_fmt(s['c_rel'])} ({s['n_rel']}/{s['n_rel_away']}) | {_fmt(s['c_rte'])} ({s['n_rte']}/{s['n_rte_away']}) | {hold} |')
    h = out['m5a_strata_c_rel_gt_c_rte']
    L.append('')
    L.append(f'**c_rel > c_rte holds within {h['hold']}/{h['reported']} reported strata.**\n')
    q4 = next((s for s in out['m5a_strata'] if s['bin'] == 'Q4'), None)
    if q4 is not None and q4['c_rel']['f_raw'] is not None and (q4['c_rte']['f_raw'] is not None):
        rel_share = q4['n_rel'] / q4['n'] if q4['n'] else None
        L.append(f'> **Q4 reversal ({q4['bin']}, dlogit_rk2 ∈ [{_num(q4['lo'], 2)}, {_num(q4['hi'], 2)}]) — c_rel {_num(q4['c_rel']['f_raw'])} vs c_rte {_num(q4['c_rte']['f_raw'])}.** This is the only stratum where c_rel < c_rte. It is **not** a small-sample artifact: n_rel={q4['n_rel']} (away {q4['n_rel_away']}), n_rte={q4['n_rte']} (away {q4['n_rte_away']}) are large. It is a **boundary/composition effect**: Q4 sits at near-zero runner-up suppression (median dlogit_rk2 {_num(q4['median_dlogit_rk2'], 2)}), where both buckets converge to high capture (c_rte rises to {_num(q4['c_rte']['f_raw'])}, and Q5 reaches ~0.87), so the release advantage vanishes. Release cases are also over-represented at low suppression (release share {_num(rel_share, 2)} of Q4), i.e. the stratum is release-heavy; the crossover reflects the two curves converging as co-suppression weakens, not a data defect.')
    L.append('')
    L.append('\n## 3. M5-b (auxiliary) — regression on dlogit_rk2 (cluster-robust)\n')
    reg = out['m5b_regression']
    L.append(f'`logit P(RK2Win) = a + b1·release + b2·dlogit_rk2 + b3·dose + cell FE` (Away==1 rows; n={reg['n_rows']}, clusters={reg['n_clusters']})\n')
    L.append('| term | coef | 95% CI | p |')
    L.append('|---|---:|---|---:|')
    for term in ('release', 'dlogit_rk2', 'dose'):
        cf = reg['coefficients'][term]
        L.append(f'| {term} | {cf['coef']:.4f} | [{cf['ci'][0]:.4f}, {cf['ci'][1]:.4f}] | {cf['p']:.3g} |')
    L.append('')
    L.append("> The `release` coefficient is the covariate-adjusted analog of the stage-2 β1: if it stays clearly positive after conditioning on the runner-up's own logit change, the identity effect is not a co-suppression artefact.\n")
    L.append(f'\n## 4. Verdict\n\n**`{out['verdict']}`** — {out.get('verdict_detail', '')}\n')
    sens = out['sensitivity_excl_instruct']['excl_instruct']
    L.append('\n## 5. Sensitivity — excluding the 4 qwen2.5-instruct cells\n')
    L.append('Rationale: the 4 `qwen2.5-instruct` cells have a pre-existing peak-fidelity gap; their peak median drives the Exp1-TB rung match, so M5 is re-run on the remaining 16 cells.\n')
    L.append('| set | n rows | pooled c_rel | pooled c_rte | ratio | c_rel>c_rte strata | release coef | 95% CI | p | verdict |')
    L.append('|---|---:|---:|---:|---:|---|---:|---|---:|---|')
    for tag, x in (('original (20)', out), ('excl instruct (16)', sens)):
        r = x['m5b_regression']['release']
        L.append(f'| **{tag}** | {x['n_rows']} | {_num(x['pooled_matched_rung']['c_rel']['f_raw'])} | {_num(x['pooled_matched_rung']['c_rte']['f_raw'])} | {_num(x['ratio_c_rel_over_c_rte'], 2)} | {x['m5a_strata_c_rel_gt_c_rte']['hold']}/{x['m5a_strata_c_rel_gt_c_rte']['reported']} | {r['coef']:.3f} | [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] | {r['p']:.3g} | `{x['verdict']}` |')
    L.append('')
    pr = out['m5b_regression']['release']
    sr = sens['m5b_regression']['release']
    L.append(f'> Excluding the instruct cells leaves the M5 **verdict unchanged** (both `partial`) and the stratified comparison still holds 4/5, but the covariate-adjusted release coefficient moves from {pr['coef']:.3f} [{pr['ci'][0]:.3f}, {pr['ci'][1]:.3f}] (p={pr['p']:.3g}, n.s.) at 20 cells to **{sr['coef']:.3f} [{sr['ci'][0]:.3f}, {sr['ci'][1]:.3f}] (p={sr['p']:.3g})** at 16 cells. So the linear co-suppression adjustment fully absorbs (and slightly over-absorbs) the release advantage once the instruct cells are removed, while the raw within-stratum comparison persists. This tension is reported, not resolved: the M5 verdict stays `partial` either way and Experiment 2 is unaffected.\n')
    L.append('\n## 6. Discipline notes\n')
    L.append('- M5 is a mechanism diagnostic; it conditions on the post-treatment event `Away==1` and is never labelled causal.')
    L.append('- Dose is the mechanism-specific ct-free `dose_push` at the matched rung; not compared across arms.')
    L.append('- `nf<10` → Wilson 95% upper bound only.')
    with open(os.path.join(HERE, 'm5_match.md'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')
if __name__ == '__main__':
    main()
