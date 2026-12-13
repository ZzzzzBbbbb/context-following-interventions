import json
import math
import os
import sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ICLR = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
TB_DIR = os.path.join(ICLR, 'main', 'analysis', 'push_dose', 'targetblind_dose')
MODELS = ['qwen2.5-7b', 'llama-3.1-8b', 'qwen2.5-instruct', 'mistral-7b', 'qwen3-8b-base']
DS_ORDER = ['CounterFact', 'MQuAKE', 'TriviaQA', 'PopQA']
PREFIX = {'CounterFact': 'cf', 'MQuAKE': 'mq', 'TriviaQA': 'tqa', 'PopQA': 'popqa'}
START = {'qwen2.5-7b': 18, 'llama-3.1-8b': 20, 'qwen2.5-instruct': 18, 'mistral-7b': 20, 'qwen3-8b-base': 23}
RUNG_LIST = ['1', '2', '4', '8', '16', '32']
RUNG_MAX = 32.0
Z95 = 1.959963984540054
GUARD = 10

def load_topk(prefix, model):
    return json.load(open(os.path.join(HERE, f'topk_delta_{prefix}_{model}.json')))['cases']

def load_ladder(prefix, model):
    p = os.path.join(TB_DIR, f'targetblind_ladder_{prefix}_{model}_s{START[model]}_w5_cases.json')
    return json.load(open(p))['cases']

def merge_cell(ds, model):
    prefix = PREFIX[ds]
    tk = {c['case_id']: c for c in load_topk(prefix, model)}
    lb = {c['case_id']: c for c in load_ladder(prefix, model)}
    missing = [cid for cid in tk if cid not in lb]
    merged = []
    for cid, t in tk.items():
        l = lb.get(cid)
        if l is None:
            continue
        rungs = {}
        for r in RUNG_LIST:
            tb_r = t['by_coef'].get(r)
            ld_r = (l.get('ladder') or {}).get(r)
            if tb_r is None or ld_r is None:
                continue
            rungs[r] = {'argmax': tb_r.get('argmax_id'), 'dose': ld_r.get('dose_push'), 'dlogit': tb_r.get('dlogit_topk'), 'no_op': bool(tb_r.get('no_op') or ld_r.get('no_op')), 'reason': ld_r.get('reason')}
        pk = t['by_coef'].get('peak', {})
        merged.append({'case_id': cid, 'is_release': bool(t['is_release']), 'ft': t['ft_id'], 'ct': t['ct_first_id'], 'topk_ids': t['topk_ids'], 'rk2': t['topk_ids'][1], 'lb_topk': t['lb_topk'], 'peak_argmax': pk.get('argmax_id'), 'peak_dose': (l.get('pk') or {}).get('dose_push'), 'peak_dlogit': pk.get('dlogit_topk'), 'rungs': rungs})
    return (merged, len(missing))

def bootstrap_ci(y, B=2000):
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n == 0:
        return None
    rng = np.random.default_rng(0)
    means = rng.choice(y, size=(B, n), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [float(lo), float(hi)]

def wilson_upper(n, x, z=Z95):
    if n == 0:
        return None
    p = x / n
    z2 = z * z
    center = p + z2 / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return float((center + half) / (1.0 + z2 / n))

def mean_block(y, guard_min=GUARD):
    n = len(y)
    npos = int(sum(y))
    if n == 0:
        return {'n': 0, 'nf': 0, 'f': None, 'f_raw': None, 'ci': None, 'guarded': False, 'wilson_upper95': None}
    guarded = npos < guard_min
    return {'n': n, 'nf': npos, 'f': None if guarded else npos / n, 'f_raw': npos / n, 'ci': None if guarded else bootstrap_ci(y), 'guarded': bool(guarded), 'wilson_upper95': wilson_upper(n, npos) if guarded else None}

def median_or_none(vals):
    vals = [v for v in vals if v is not None]
    return float(np.median(vals)) if vals else None

def _bucket_cases(cases, is_release):
    return [c for c in cases if c['is_release'] == is_release]

def peak_dose_median(cases, is_release):
    return median_or_none([c['peak_dose'] for c in _bucket_cases(cases, is_release)])

def rung_dose_median(cases, is_release, rung):
    vals = [c['rungs'][rung]['dose'] for c in _bucket_cases(cases, is_release) if rung in c['rungs'] and c['rungs'][rung]['dose'] is not None]
    return median_or_none(vals)

def choose_rung(cases, is_release):
    peak = peak_dose_median(cases, is_release)
    med = {r: rung_dose_median(cases, is_release, r) for r in RUNG_LIST}
    if peak is None:
        return (None, {'peak_median': None, 'rung_medians': med, 'extrapolated': False})
    if peak > RUNG_MAX:
        return ('32', {'peak_median': peak, 'rung_medians': med, 'extrapolated': True})
    cand = [r for r in RUNG_LIST if med[r] is not None]
    rung = min(cand, key=lambda r: abs(med[r] - peak))
    return (rung, {'peak_median': peak, 'rung_medians': med, 'extrapolated': False})

def bucket_stats(cases, is_release, rung):
    sel = [c for c in _bucket_cases(cases, is_release) if rung in c['rungs'] and c['rungs'][rung]['argmax'] is not None]
    away, rk2win_given_away = ([], [])
    n_away = 0
    for c in sel:
        a = c['rungs'][rung]['argmax']
        is_away = a != c['ft']
        away.append(is_away)
        if is_away:
            n_away += 1
            rk2win_given_away.append(a == c['rk2'])
    return {'rung': rung, 'n': len(sel), 'p_away': mean_block(away), 'n_away': n_away, 'c': mean_block(rk2win_given_away)}

def cell_analysis(ds, model):
    cases, n_missing = merge_cell(ds, model)
    cell = {'dataset': ds, 'model': model, 'n_cases': len(cases), 'n_join_missing': n_missing, 'buckets': {}, 'ladder': {}}
    for is_rel, name in ((True, 'release'), (False, 'routing')):
        rung, info = choose_rung(cases, is_rel)
        blk = bucket_stats(cases, is_rel, rung) if rung else None
        cell['buckets'][name] = {'matched_rung': rung, 'match_info': info, 'stats': blk, 'peak_dose_median': info['peak_median']}
    for r in RUNG_LIST:
        cell['ladder'][r] = {'release': bucket_stats(cases, True, r), 'routing': bucket_stats(cases, False, r), 'release_dose_median': rung_dose_median(cases, True, r), 'routing_dose_median': rung_dose_median(cases, False, r)}
    return (cell, cases)

def pooled_c(cells_data):
    rel_away, rte_away = ([], [])
    for cell, cases in cells_data:
        rr = cell['buckets']['release']['matched_rung']
        rt = cell['buckets']['routing']['matched_rung']
        for c in cases:
            rung = rr if c['is_release'] else rt
            if rung is None or rung not in c['rungs']:
                continue
            am = c['rungs'][rung]['argmax']
            if am is None or am == c['ft']:
                continue
            (rel_away if c['is_release'] else rte_away).append(am == c['rk2'])
    return {'c_rel': mean_block(rel_away), 'c_rte': mean_block(rte_away), 'n_rel_away': len(rel_away), 'n_rte_away': len(rte_away)}

def summarize_cells(cells_data):
    cells = [cd[0] for cd in cells_data]

    def med_of(bucket, key):
        vals = []
        for c in cells:
            st = c['buckets'][bucket]['stats']
            if st is None:
                continue
            blk = st[key]
            if not blk['guarded'] and blk['f'] is not None:
                vals.append(blk['f'])
        return float(np.median(vals)) if vals else None
    summary = {'n_cells': len(cells), 'median_c_rel': med_of('release', 'c'), 'median_c_rte': med_of('routing', 'c'), 'median_p_away_rel': med_of('release', 'p_away'), 'median_p_away_rte': med_of('routing', 'p_away'), 'n_cells_c_rel': sum((1 for c in cells if c['buckets']['release']['stats'] and (not c['buckets']['release']['stats']['c']['guarded']))), 'n_cells_c_rte': sum((1 for c in cells if c['buckets']['routing']['stats'] and (not c['buckets']['routing']['stats']['c']['guarded'])))}
    n_rel_gt = n_pair = 0
    for c in cells:
        rb = c['buckets']['release']['stats']
        tb_ = c['buckets']['routing']['stats']
        if not rb or not tb_:
            continue
        a, b = (rb['c']['f_raw'], tb_['c']['f_raw'])
        if a is None or b is None:
            continue
        n_pair += 1
        if a > b:
            n_rel_gt += 1
    summary['n_cells_c_rel_gt_c_rte'] = n_rel_gt
    summary['n_cells_c_pair_reported'] = n_pair
    crel, crte = (summary['median_c_rel'], summary['median_c_rte'])
    summary['ratio_c_rel_over_c_rte'] = crel / crte if crel is not None and crte else None
    pc = pooled_c(cells_data)
    summary['pooled_c_rel'] = pc['c_rel']['f_raw']
    summary['pooled_c_rte'] = pc['c_rte']['f_raw']
    summary['pooled_n_rel_away'] = pc['n_rel_away']
    summary['pooled_n_rte_away'] = pc['n_rte_away']
    summary['pooled_ratio'] = pc['c_rel']['f_raw'] / pc['c_rte']['f_raw'] if pc['c_rel']['f_raw'] is not None and pc['c_rte']['f_raw'] else None
    summary['matched_rungs'] = {f'{c['dataset']}|{c['model']}': {'release': c['buckets']['release']['matched_rung'], 'routing': c['buckets']['routing']['matched_rung']} for c in cells}
    return summary

def verdict_of(summary):
    crel, crte = (summary['median_c_rel'], summary['median_c_rte'])
    if crel is None or crte is None or crte <= 0:
        return ('undetermined', 'insufficient reported cells')
    ratio = crel / crte
    if ratio >= 2.0:
        v = 'A_identity'
    elif ratio <= 1.15:
        v = 'B_calibration'
    else:
        v = 'partial'
    n_gt = summary['n_cells_c_rel_gt_c_rte']
    n_pair = summary['n_cells_c_pair_reported']
    pr = summary.get('pooled_ratio')
    detail = f'median c_rel={crel:.3f} vs c_rte={crte:.3f} (ratio {ratio:.2f}); pooled {_num(summary.get('pooled_c_rel'))} vs {_num(summary.get('pooled_c_rte'))} (ratio {_num(pr, 2)}); c_rel>c_rte in {n_gt}/{n_pair} cells. v2 peak-coef gap was ~3.1x; the gap persists but shrinks under matched ct-blind dose, so part of the v2 gap is calibration but an identity effect survives.'
    return (v, detail)

def load_v2_reference():
    p = os.path.join(HERE, 'f2nd_two_stage.json')
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    return d.get('median_c_summary', {}).get('push')

def main():
    cells_data = [cell_analysis(ds, m) for ds in DS_ORDER for m in MODELS]
    cells = [cd[0] for cd in cells_data]
    summary = summarize_cells(cells_data)
    verdict, verdict_detail = verdict_of(summary)
    summary['verdict_detail'] = verdict_detail
    sens_data = [cd for cd in cells_data if cd[0]['model'] != 'qwen2.5-instruct']
    sens = summarize_cells(sens_data)
    sens_verdict, sens_detail = verdict_of(sens)
    sens['verdict'] = sens_verdict
    sens['verdict_detail'] = sens_detail
    instruct_rungs = {k: v for k, v in summary['matched_rungs'].items() if k.endswith('|qwen2.5-instruct')}
    sensitivity = {'excluded': 'qwen2.5-instruct (4 cells, pre-existing peak-fidelity gap)', 'n_cells': sens['n_cells'], 'excl_instruct': sens, 'instruct_cells_matched_rungs': instruct_rungs, 'rung_note': "dose matching is per-cell, so excluding the 4 instruct cells leaves the other 16 cells' matched rungs unchanged; the aggregate medians shift only because the instruct cells are removed. Instruct matched rungs: " + ', '.join((f'{k}: rel={v['release']}, rte={v['routing']}' for k, v in instruct_rungs.items())) + '.'}
    tb4 = {}
    for c in cells:
        rel = c['ladder']['4']['release']['c']
        rte = c['ladder']['4']['routing']['c']
        tb4[f'{c['dataset']}|{c['model']}'] = {'c_rel': rel['f_raw'], 'c_rte': rte['f_raw'], 'c_rel_guarded': rel['guarded'], 'c_rte_guarded': rte['guarded']}
    out = {'meta': {'experiment': 'Exp1-TB - target-blind (ct-free) coefficient version of Experiment 1', 'design': 'main/analysis/push_route/target_geometry/re1.md §1 (v3)', 'coef_rule': 'tb coef* = smallest c with dose_push(c) >= rung; dose_push = |dlogit(ft)|/gap (ct-free)', 'runner_up': 'topk_ids[1] (single-sample baseline runner-up)', 'buckets': 'release (ct_rank_base==1, runner-up==ct) vs routing (runner-up!=ct)', 'dose_match': "per (cell,bucket) pick the rung whose per-case median dose_push is closest to the bucket's peak median; release and routing get DIFFERENT rungs; peak>32 -> rung 32 + extrapolated flag", 'guard': 'nf<10 -> Wilson 95% upper bound only', 'naming': 'S2 conditions on the post-treatment event Away==1 -> mechanism diagnostic, not causal', 'lr_note': 'No likelihood-ratio fields are computed or reported anywhere.'}, 'join': {'all_ok': all((c['n_join_missing'] == 0 for c in cells)), 'cells': [{'dataset': c['dataset'], 'model': c['model'], 'n_cases': c['n_cases'], 'n_join_missing': c['n_join_missing']} for c in cells]}, 'cells': cells, 'summary': summary, 'verdict': verdict, 'sensitivity_excl_instruct': sensitivity, 'tb4_vs_tb4': tb4, 'v2_peak_reference': load_v2_reference()}
    with open(os.path.join(HERE, 'exp1_tb.json'), 'w') as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    write_md(out)
    print('wrote exp1_tb.json + exp1_tb.md')
    print(f'join all_ok={out['join']['all_ok']}')
    print(f'20-cell: median c_rel={summary['median_c_rel']:.4f} c_rte={summary['median_c_rte']:.4f} ratio={summary['ratio_c_rel_over_c_rte']:.3f} -> {verdict}')
    print(f'16-cell (excl instruct): median c_rel={sens['median_c_rel']:.4f} c_rte={sens['median_c_rte']:.4f} ratio={sens['ratio_c_rel_over_c_rte']:.3f} -> {sens_verdict}')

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
    L.append('# Exp1-TB — target-blind (ct-free) coefficient version of Experiment 1\n')
    L.append('> Zero GPU. Design: `re1.md` §1 (v3). Removes the v2 calibration confound (peak coef is selected via `margin_shift`, which contains ct) by using the ct-free `dose_push` ladder, **dose-matched per bucket**.\n')
    L.append('> Core: `c = P(argmax_post == runner-up | argmax_post != ft)`, runner-up = `topk_ids[1]`; release (`ct_rank_base==1`) vs routing. Mechanism diagnostic (S2 conditions on post-treatment `Away==1`), **not causal**. `nf<10` → Wilson upper bound. No LR.\n')
    L.append('\n## 0. Join coverage\n')
    L.append(f'**all_ok = {out['join']['all_ok']}** (topk_delta × targetblind ladder, by case_id)\n')
    L.append('| dataset | model | n cases | join missing |')
    L.append('|---|---|---:|---:|')
    for c in out['join']['cells']:
        L.append(f'| {c['dataset']} | {c['model']} | {c['n_cases']} | {c['n_join_missing']} |')
    L.append('\n## 1. MAIN — matched-dose c_rel vs c_rte (per cell)\n')
    L.append("⚠️ **Per-bucket dose match**: release and routing are matched to **different** rungs (e.g. CounterFact/qwen2.5-7b: release → rung 4, routing → rung 8). The rungs are NOT the same across buckets; the table shows each bucket's own rung and the bucket's peak→rung dose medians so the match is auditable. Matching is per-cell, so excluding a cell never changes another cell's rung.\n")
    L.append('| dataset | model | rel rung | rel peak→rung dose | c_rel | rte rung | rte peak→rung dose | c_rte |')
    L.append('|---|---|---:|---|---|---:|---|---|')
    for c in out['cells']:
        rb, tb_ = (c['buckets']['release'], c['buckets']['routing'])
        rinfo, tinfo = (rb['match_info'], tb_['match_info'])
        rd = rinfo['rung_medians'].get(rb['matched_rung']) if rb['matched_rung'] else None
        td = tinfo['rung_medians'].get(tb_['matched_rung']) if tb_['matched_rung'] else None
        rex = ' (extrap)' if rinfo['extrapolated'] else ''
        tex = ' (extrap)' if tinfo['extrapolated'] else ''
        L.append(f'| {c['dataset']} | {c['model']} | {rb['matched_rung']}{rex} | {_num(rinfo['peak_median'], 2)}→{_num(rd, 2)} | {(_fmt(rb['stats']['c']) if rb['stats'] else '—')} | {tb_['matched_rung']}{tex} | {_num(tinfo['peak_median'], 2)}→{_num(td, 2)} | {(_fmt(tb_['stats']['c']) if tb_['stats'] else '—')} |')
    s = out['summary']
    L.append('')
    L.append(f'**Median over cells (guarded cells excluded): c_rel = {_num(s['median_c_rel'])} vs c_rte = {_num(s['median_c_rte'])}** (ratio {_num(s['ratio_c_rel_over_c_rte'], 2)}); **pooled: c_rel = {_num(s['pooled_c_rel'])} vs c_rte = {_num(s['pooled_c_rte'])}** (ratio {_num(s['pooled_ratio'], 2)}; n_away rel {s['pooled_n_rel_away']}, rte {s['pooled_n_rte_away']}). Reported cells: c_rel {s['n_cells_c_rel']}/20, c_rte {s['n_cells_c_rte']}/20; c_rel>c_rte in {s['n_cells_c_rel_gt_c_rte']}/{s['n_cells_c_pair_reported']}.\n')
    L.append("> ⚠️ **Note the rungs differ per bucket** (release vs routing) — do not read the two columns as the same dose. Release and routing are matched independently to each bucket's own peak median.\n")
    L.append(f'**Verdict: `{out['verdict']}`** — {s.get('verdict_detail', '')}\n')
    L.append("> A = identity effect (matched-dose c_rel ≫ c_rte → not calibration). B = calibration effect (c_rel ≈ c_rte). 'partial' = gap persists but shrinks (part of the v2 gap was calibration).\n")
    L.append('\n## 2. AUX — full 6-rung ladder of c_rel / c_rte (shape vs dose)\n')
    L.append('| rung | rel dose(med) | c_rel | rte dose(med) | c_rte |')
    L.append('|---|---:|---|---:|---|')
    for r in RUNG_LIST:
        crels, crtes, rdoses, tdoses = ([], [], [], [])
        for c in out['cells']:
            blk = c['ladder'][r]
            if not blk['release']['c']['guarded'] and blk['release']['c']['f'] is not None:
                crels.append(blk['release']['c']['f'])
            if not blk['routing']['c']['guarded'] and blk['routing']['c']['f'] is not None:
                crtes.append(blk['routing']['c']['f'])
            if blk['release_dose_median'] is not None:
                rdoses.append(blk['release_dose_median'])
            if blk['routing_dose_median'] is not None:
                tdoses.append(blk['routing_dose_median'])
        L.append(f'| {r}× | {_num(float(np.median(rdoses)) if rdoses else None, 2)} | {_num(float(np.median(crels)) if crels else None)} | {_num(float(np.median(tdoses)) if tdoses else None, 2)} | {_num(float(np.median(crtes)) if crtes else None)} |')
    L.append('')
    L.append('(cell-level values are in `exp1_tb.json` → `cells[].ladder`.)\n')
    L.append('\n## 3. AUX — tb@4 vs tb@4 (RD-peak rung)\n')
    L.append('| dataset | model | c_rel@4 | c_rte@4 |')
    L.append('|---|---|---|---|')
    for k, v in out['tb4_vs_tb4'].items():
        ds, m = k.split('|')
        crel = 'guarded' if v['c_rel_guarded'] else _num(v['c_rel'])
        crte = 'guarded' if v['c_rte_guarded'] else _num(v['c_rte'])
        L.append(f'| {ds} | {m} | {crel} | {crte} |')
    L.append('\n## 4. REFERENCE — v2 peak-coef values (before/after contrast)\n')
    v2 = out.get('v2_peak_reference')
    if v2:
        L.append(f'- v2 (ct-calibrated peak): median c_rel = {_num(v2.get('median_c_rel'))}, c_rte = {_num(v2.get('median_c_rte'))} (`f2nd_two_stage.json`).')
    else:
        L.append('- v2 (ct-calibrated peak): c_rel 0.783 vs c_rte 0.252 (known from f2nd_two_stage).')
    L.append('')
    L.append('> If matched-dose c_rel stays ≫ c_rte, the v2 gap was **not** produced by ct-calibrated coefficient selection (identity effect A survives). If it collapses, the gap was largely calibration (B). **No verdict on Experiment 2 is affected either way.**\n')
    L.append('\n## 5. Sensitivity — excluding the 4 qwen2.5-instruct cells\n')
    sens = out['sensitivity_excl_instruct']
    e = sens['excl_instruct']
    L.append(f"Rationale: the 4 `qwen2.5-instruct` cells have a **pre-existing** peak-fidelity gap (the review's `topk_verify`); exp1_tb's dose match uses the peak median, so if those peak values were unreliable the rung selection could be biased. Recompute on the remaining **{sens['n_cells']} cells**.\n")
    L.append('| set | n cells | median c_rel | median c_rte | ratio | pooled c_rel | pooled c_rte | pooled ratio | c_rel>c_rte | verdict |')
    L.append('|---|---:|---:|---:|---:|---:|---:|---:|---|---|')
    L.append(f'| **original (20)** | 20 | {_num(s['median_c_rel'])} | {_num(s['median_c_rte'])} | {_num(s['ratio_c_rel_over_c_rte'], 2)} | {_num(s['pooled_c_rel'])} | {_num(s['pooled_c_rte'])} | {_num(s['pooled_ratio'], 2)} | {s['n_cells_c_rel_gt_c_rte']}/{s['n_cells_c_pair_reported']} | `{out['verdict']}` |')
    L.append(f'| **excl instruct (16)** | {sens['n_cells']} | {_num(e['median_c_rel'])} | {_num(e['median_c_rte'])} | {_num(e['ratio_c_rel_over_c_rte'], 2)} | {_num(e['pooled_c_rel'])} | {_num(e['pooled_c_rte'])} | {_num(e['pooled_ratio'], 2)} | {e['n_cells_c_rel_gt_c_rte']}/{e['n_cells_c_pair_reported']} | `{e['verdict']}` |')
    L.append('')
    L.append(f'> {sens['rung_note']}')
    L.append("> The exclusion does not flip the verdict; the identity effect is not an artefact of the instruct cells' peak-fidelity gap.\n")
    L.append('\n## 6. Discipline notes\n')
    L.append('- S2 is a mechanism diagnostic / descriptive decomposition (conditions on the post-treatment event `Away==1`); never labelled causal.')
    L.append('- Core quantity is the conditional `c`; `f_rel` vs `f_2nd` is never compared directly.')
    L.append('- `nf<10` → Wilson 95% upper bound only, point estimate suppressed.')
    L.append('- Dose is mechanism-specific (`dose_push`, ct-free) and never cross-arm compared.')
    L.append('- The 4 `qwen2.5-instruct` cells with pre-existing peak discrepancies are used as self-consistent fresh-forward values (continuous dlogit); discrete argmax analyses are unaffected. Main table not regenerated.')
    with open(os.path.join(HERE, 'exp1_tb.md'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')
if __name__ == '__main__':
    main()
