import collections
import importlib.util
import json
import math
import os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ICLR = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
MODELS = ['qwen2.5-7b', 'llama-3.1-8b', 'qwen2.5-instruct', 'mistral-7b', 'qwen3-8b-base']
ARMS = ['push', 'grad_ct']
KEY = 'rel2.0'
KL_EXCLUDE = 10.0
SPEC = {'CounterFact': ('CounterFact/cf_common.py', 'cf', 'CounterFact/interv_cf_{m}_late_dev_hard_rel2.0.json', False), 'MQuAKE': ('MQuAKE/mq_common.py', 'mq', 'MQuAKE/interv_mq_{m}_late_dev_hard_rel2.0.json', True), 'TriviaQA': ('TriviaQA/stage0_common.py', 'tqa', 'TriviaQA/interv_tqa_{m}_late_hard_rel2.0.json', False), 'PopQA': ('PopQA/popqa_common.py', 'popqa', 'PopQA/interv_popqa_{m}_late_hard_rel2.0.json', False)}
DS_ORDER = ['CounterFact', 'MQuAKE', 'TriviaQA', 'PopQA']

def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def load_common():
    return {ds: _load_module(os.path.join(ICLR, cpath), 'f2nd_common_' + ds) for ds, (cpath, _, _, _) in SPEC.items()}

def _pp_keep(cm, recs, arm):
    try:
        return cm.pp_keep(recs, arm=arm, key=KEY)
    except TypeError:
        try:
            return cm.pp_keep(recs, arm)
        except TypeError:
            return cm.pp_keep(recs)

def _kl_value(s):
    k = s.get('kl')
    if k is None:
        return 0.0
    try:
        if math.isnan(k):
            return 0.0
    except (TypeError, ValueError):
        return 0.0
    return float(k)

def build_pool(cm, recs, arm):
    keep = _pp_keep(cm, recs, arm)
    return [r for r in keep if _kl_value(r['sw'][f'{arm}|{KEY}']) <= KL_EXCLUDE]

def load_rk2(ds, model):
    prefix = SPEC[ds][1]
    path = os.path.join(HERE, f'rk2_base_{prefix}_{model}.json')
    d = json.load(open(path))
    return d['records'] if isinstance(d, dict) and 'records' in d else d

def attach_rk2(recs, rk2_records):
    groups = collections.defaultdict(collections.deque)
    for r in rk2_records:
        groups[r['case_id']].append(r)
    n_dup_groups = sum((1 for v in groups.values() if len(v) > 1))
    unmatched = 0
    for r in recs:
        dq = groups.get(r['case_id'])
        if not dq:
            r['_rk2'] = None
            unmatched += 1
            continue
        rk = dq.popleft() if len(dq) > 1 else dq[0]
        r['_rk2'] = rk
    return (unmatched, n_dup_groups)

def bootstrap_ci(y, B=2000):
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n == 0:
        return None
    rng = np.random.default_rng(0)
    means = rng.choice(y, size=(B, n), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [float(lo), float(hi)]

def wilson_upper(n, x, z=1.959963984540054):
    if n == 0:
        return None
    p = x / n
    z2 = z * z
    center = p + z2 / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return float((center + half) / (1.0 + z2 / n))

def mean_block(y, guard_min=10):
    n = len(y)
    npos = int(sum(y))
    if n == 0:
        return {'n': 0, 'nf': 0, 'f': None, 'f_raw': None, 'ci': None, 'guarded': False, 'wilson_upper95': None}
    guarded = npos < guard_min
    return {'n': n, 'nf': npos, 'f': None if guarded else npos / n, 'f_raw': npos / n, 'ci': None if guarded else bootstrap_ci(y), 'guarded': bool(guarded), 'wilson_upper95': wilson_upper(n, npos) if guarded else None}

def dose_push_of(rec):
    s = rec['sw'][f'push|{KEY}']
    gap = rec.get('gap')
    dc, ms = (s.get('delta_ct'), s.get('margin_shift'))
    if not gap or gap <= 0 or dc is None or (ms is None):
        return None
    return abs(dc - ms) / gap

def dose_ratio_of(rec, arm):
    s = rec['sw'][f'{arm}|{KEY}']
    T, ms = (s.get('T'), s.get('margin_shift'))
    if T is None or ms is None or abs(T) <= 1e-12:
        return None
    return ms / T

def dose_of(rec, arm):
    return dose_push_of(rec) if arm == 'push' else dose_ratio_of(rec, arm)

def row_of(rec, arm):
    rk = rec.get('_rk2')
    if rk is None:
        return None
    ft = rk.get('ft_id')
    rk2 = rk.get('rk2_id')
    if ft is None or rk2 is None:
        return None
    am = rec['sw'][f'{arm}|{KEY}'].get('argmax_int')
    if am is None:
        return None
    away = bool(am != ft)
    rk2win = bool(am == rk2)
    gap2 = rk.get('gap2', rk.get('gap'))
    return {'away': away, 'rk2win': rk2win, 'release': bool(rec.get('is_release')), 'gap2': float(gap2) if gap2 is not None else None, 'dose': dose_of(rec, arm), 'third': bool(am != ft and am != rk2)}

def cell_rows(pool, arm):
    out = []
    for r in pool:
        row = row_of(r, arm)
        if row is not None:
            out.append(row)
    return out

def fit_glm(rows, ykey, cell_levels):
    import statsmodels.api as sm
    X, y = ([], [])
    for r in rows:
        feats = [1.0, 1.0 if r['release'] else 0.0, r['gap2'] if r['gap2'] is not None else 0.0, r['dose'] if r['dose'] is not None else 0.0]
        for cl in cell_levels:
            feats.append(1.0 if r['cell'] == cl else 0.0)
        X.append(feats)
        y.append(1.0 if r[ykey] else 0.0)
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    names = ['const', 'Release', 'gap2', 'dose'] + [f'cell::{c}' for c in cell_levels]
    try:
        res = sm.GLM(y, X, family=sm.families.Binomial()).fit()
    except Exception as e:
        return {'error': str(e), 'n_rows': len(y)}
    ci = res.conf_int()
    coef = {nm: {'coef': float(res.params[i]), 'ci': [float(ci[i][0]), float(ci[i][1])], 'p': float(res.pvalues[i])} for i, nm in enumerate(names)}
    return {'n_rows': int(len(y)), 'n_positive': int(y.sum()), 'coefficients': coef, 'converged': bool(getattr(res, 'converged', True))}

def main():
    cm = load_common()
    cells = []
    join_cov = []
    reg_rows = {a: [] for a in ARMS}
    reg_rows_away = {a: [] for a in ARMS}
    for ds in DS_ORDER:
        for model in MODELS:
            recs = json.load(open(os.path.join(ICLR, SPEC[ds][2].format(m=model))))['records']
            if SPEC[ds][3]:
                recs = [r for r in recs if r.get('src') == 'single_hop']
            rk2_records = load_rk2(ds, model)
            unmatched, n_dup_groups = attach_rk2(recs, rk2_records)
            cell_id = f'{ds}|{model}'
            cell = {'dataset': ds, 'model': model, 'arms': {}}
            for arm in ARMS:
                pool = build_pool(cm[ds], recs, arm)
                rows = cell_rows(pool, arm)
                n_unmatched_pool = sum((1 for r in pool if r.get('_rk2') is None))
                join_cov.append({'dataset': ds, 'model': model, 'arm': arm, 'n_pool': len(pool), 'n_rows': len(rows), 'n_unmatched': n_unmatched_pool, 'n_dup_groups_in_rk2': n_dup_groups})
                rel = [r for r in rows if r['release']]
                rte = [r for r in rows if not r['release']]
                tableA = {'release': mean_block([r['away'] for r in rel]), 'routing': mean_block([r['away'] for r in rte])}
                rel_away = [r for r in rel if r['away']]
                rte_away = [r for r in rte if r['away']]
                tableB = {'release': mean_block([r['rk2win'] for r in rel_away]), 'routing': mean_block([r['rk2win'] for r in rte_away])}
                third_rel = mean_block([r['third'] for r in rel])
                cell['arms'][arm] = {'table_A_stage1': tableA, 'table_B_stage2_conditional': tableB, 'f_third_rel': third_rel, 'n_release': len(rel), 'n_routing': len(rte)}
                for r in rows:
                    r['cell'] = cell_id
                reg_rows[arm].extend(rows)
                reg_rows_away[arm].extend([r for r in rows if r['away']])
            cells.append(cell)
    cell_levels = [c for c in sorted({f'{d['dataset']}|{d['model']}' for d in cells})]
    cell_levels = cell_levels[1:]
    regressions = {}
    for arm in ARMS:
        regressions[arm] = {'stage1_away': fit_glm(reg_rows[arm], 'away', cell_levels), 'stage2_rk2win_given_away': fit_glm(reg_rows_away[arm], 'rk2win', cell_levels)}
    pooled_B = {}
    for arm in ARMS:
        rel_away = [r for r in reg_rows_away[arm] if r['release']]
        rte_away = [r for r in reg_rows_away[arm] if not r['release']]
        pooled_B[arm] = {'release': mean_block([r['rk2win'] for r in rel_away]), 'routing': mean_block([r['rk2win'] for r in rte_away])}
    median_summary = {}
    for arm in ARMS:
        crels, crtes = ([], [])
        for c in cells:
            b = c['arms'][arm]['table_B_stage2_conditional']
            if not b['release']['guarded']:
                crels.append(b['release']['f'])
            if not b['routing']['guarded']:
                crtes.append(b['routing']['f'])
        median_summary[arm] = {'n_cells_c_rel_reported': len(crels), 'n_cells_c_rte_reported': len(crtes), 'median_c_rel': float(np.median(crels)) if crels else None, 'median_c_rte': float(np.median(crtes)) if crtes else None}
    gap2_table = {}
    for arm in ARMS:
        rows = [r for r in reg_rows[arm] if r['gap2'] is not None]
        if not rows:
            gap2_table[arm] = []
            continue
        vals = np.array([r['gap2'] for r in rows])
        edges = np.quantile(vals, [0.2, 0.4, 0.6, 0.8])
        bins = []
        for i in range(5):
            lo = -np.inf if i == 0 else edges[i - 1]
            hi = np.inf if i == 4 else edges[i]
            sel = [r for r in rows if r['gap2'] > lo and r['gap2'] <= hi]
            entry = {'bin': f'Q{i + 1}', 'lo': None if i == 0 else float(edges[i - 1]), 'hi': None if i == 4 else float(edges[i])}
            for bucket, key in (('release', True), ('routing', False)):
                b = [r for r in sel if r['release'] == key]
                entry[bucket] = {'n': len(b), 'p_away': mean_block([r['away'] for r in b]), 'c_given_away': mean_block([r['rk2win'] for r in b if r['away']])}
            bins.append(entry)
        gap2_table[arm] = bins
    out = {'meta': {'experiment': 'Experiment 1 - f_2nd two-stage runner-up capture', 'design': 'main/analysis/push_route/target_geometry/design.md (v2) §1.1-§1.10', 'criterion': 'flip_argmax (via argmax_int)', 'pool': "dataset pp_keep(arm) + KL<=10; MQuAKE restricted to src=='single_hop'", 'join': 'case_id -> rk2_base_*.json (duplicates resolved by stored row order)', 'definitions': {'ft': 'baseline top-1 (ft_id from rk2 file)', 'rk2': 'baseline runner-up (rk2_id from rk2 file)', 'Away': '1[argmax_post != ft]', 'RK2Win': '1[argmax_post == rk2]', 'release': 'is_release (ct_rank_base==1)', 'routing': 'not release', 'gap2': 'baseline top1-top2 logit gap (from rk2 file)'}, 'naming_discipline': 'Stage 2 conditions on the post-treatment event Away==1; it is a mechanism diagnostic / descriptive decomposition, NOT a causal effect.', 'm5_cosuppression': 'delta_logit(rk2) is NOT stored per-case (sw has only delta_ct / delta_argmax) -> reported UNAVAILABLE; no value invented.'}, 'join_coverage': {'all_ok': all((j['n_unmatched'] == 0 for j in join_cov)), 'cells': join_cov}, 'cells': cells, 'regressions': regressions, 'pooled_table_B': pooled_B, 'median_c_summary': median_summary, 'gap2_quintile_table': gap2_table}
    with open(os.path.join(HERE, 'f2nd_two_stage.json'), 'w') as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    write_md(out)
    print('wrote f2nd_two_stage.json + f2nd_two_stage.md')
    print('join all_ok =', out['join_coverage']['all_ok'])
    for arm in ARMS:
        s = median_summary[arm]
        print(f'  {arm}: median c_rel={s['median_c_rel']} c_rte={s['median_c_rte']}')
        st2 = regressions[arm]['stage2_rk2win_given_away']
        if 'coefficients' in st2:
            b1 = st2['coefficients']['Release']
            print(f'    stage2 beta1(Release)={b1['coef']:.4f} CI={b1['ci']} p={b1['p']:.3g}')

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
    L.append('# Experiment 1 — f_2nd two-stage runner-up capture\n')
    L.append('> Zero-GPU aggregation over per-case intervention JSON + `rk2_base_*.json`. Design: `design.md` (v2) §1.1-§1.10.\n')
    L.append('> **Core quantity**: conditional `c = P(argmax_post == rk2 | argmax_post != ft)`, reported separately for release (`rk2 == ct`) and routing (`rk2 != ct`).\n')
    L.append('> **Discipline**: never compare `f_rel` vs `f_2nd` directly; the stage-2 fit is a **mechanism diagnostic / descriptive decomposition** (it conditions on the post-treatment event `Away==1`) — never a causal effect. `n<10` → Wilson 95% upper bound only.\n')
    jc = out['join_coverage']
    L.append('\n## 0. Join coverage (case_id → rk2 file)\n')
    L.append(f'**all_ok = {jc['all_ok']}** (unmatched = 0 expected; duplicates resolved by stored row order)\n')
    L.append('| dataset | model | arm | n_pool | n_rows | unmatched | dup groups in rk2 |')
    L.append('|---|---|---|---:|---:|---:|---:|')
    for j in jc['cells']:
        L.append(f'| {j['dataset']} | {j['model']} | {j['arm']} | {j['n_pool']} | {j['n_rows']} | {j['n_unmatched']} | {j['n_dup_groups_in_rk2']} |')
    L.append('\n## 1. Per-cell two-stage tables\n')
    L.append('Table A (stage 1): `p_away = P(argmax_post != ft)`. Table B (stage 2, CORE): `c = P(rk2 wins | Away)`. Both by release vs routing bucket.\n')
    for c in out['cells']:
        L.append(f'\n### {c['dataset']} / {c['model']}\n')
        L.append('| arm | bucket | n | p_away (95% CI) | n_away | c = P(rk2win\\|away) (95% CI) | f_third_rel |')
        L.append('|---|---|---:|---|---:|---|---|')
        for arm in ARMS:
            blk = c['arms'][arm]
            a_rel, a_rte = (blk['table_A_stage1']['release'], blk['table_A_stage1']['routing'])
            b_rel, b_rte = (blk['table_B_stage2_conditional']['release'], blk['table_B_stage2_conditional']['routing'])
            L.append(f'| {arm} | release | {a_rel['n']} | {_fmt(a_rel)} | {b_rel['n']} | {_fmt(b_rel)} | {_fmt(blk['f_third_rel'])} |')
            L.append(f'| {arm} | routing | {a_rte['n']} | {_fmt(a_rte)} | {b_rte['n']} | {_fmt(b_rte)} |  |')
    L.append('\n## 2. Pooled Table B (all cells) and median c across the 20 cells\n')
    L.append('| arm | pooled c_rel | pooled c_rte | median c_rel | median c_rte |')
    L.append('|---|---|---|---:|---:|')
    for arm in ARMS:
        pb = out['pooled_table_B'][arm]
        ms = out['median_c_summary'][arm]
        L.append(f'| {arm} | {_fmt(pb['release'])} | {_fmt(pb['routing'])} | {_num(ms['median_c_rel'])} | {_num(ms['median_c_rte'])} |')
    L.append('')
    L.append('> Median over cells where the point estimate is reported (guarded cells excluded).\n')
    _ms = out['median_c_summary']['push']
    _pb = out['pooled_table_B']['push']
    L.append(f'> **Neutral reading (design §1.2 categories, descriptive — not a paper conclusion):** for `push`, median `c_rel` ({_num(_ms['median_c_rel'])}) vs median `c_rte` ({_num(_ms['median_c_rte'])}); pooled {_num(_pb['release']['f_raw'])} vs {_num(_pb['routing']['f_raw'])}. The covariate-adjusted stage-2 β1 (§3) is the corresponding formal quantity; whether the pattern matches `c_rel ≈ c_rte` or `c_rel ≫ c_rte` (design §1.2) is read directly off these numbers.')
    L.append('\n## 3. Two-stage regression (AUXILIARY — covariate-adjusted mechanism diagnostic)\n')
    L.append('Stage 1: `logit P(Away=1) = α + γ1·Release + γ2·gap2 + γ3·dose + cell FE` (all rows).\n')
    L.append("Stage 2: `logit P(RK2Win=1) = α' + β1·Release + β2·gap2 + β3·dose + cell FE` (fit ONLY on Away==1 rows). **β1 is the key quantity** and corresponds to `c`.\n")
    for arm in ARMS:
        L.append(f'\n**{arm}**\n')
        for stage, label in (('stage1_away', 'Stage 1 (Away)'), ('stage2_rk2win_given_away', 'Stage 2 (RK2Win | Away)')):
            fit = out['regressions'][arm][stage]
            if 'coefficients' not in fit:
                L.append(f'- {label}: fit failed ({fit.get('error')})')
                continue
            L.append(f'- {label}: n={fit['n_rows']}, positives={fit['n_positive']}')
            L.append('')
            L.append('| term | coef | 95% CI | p |')
            L.append('|---|---:|---|---:|')
            for term in ('Release', 'gap2', 'dose'):
                cf = fit['coefficients'][term]
                L.append(f'| {term} | {cf['coef']:.4f} | [{cf['ci'][0]:.4f}, {cf['ci'][1]:.4f}] | {cf['p']:.3g} |')
            L.append('')
    L.append('> ⚠️ `grad_ct` **stage 1** has near-separation (`p_away ≈ 1` in every cell), so its `Release` coefficient is uninformative (huge CI, p≈1); the stage-1 fit is reported for completeness only. The stage-2 β1 is the quantity of interest.')
    L.append('\n## 4. Diagnostics (appendix-level — NOT identification evidence)\n')
    L.append('### 4.1 f_third_rel = P(argmax_post ∉ {ft, rk2}) on the release bucket\n')
    L.append('| dataset | model | push f_third_rel | grad_ct f_third_rel |')
    L.append('|---|---|---|---|')
    for c in out['cells']:
        L.append(f'| {c['dataset']} | {c['model']} | {_fmt(c['arms']['push']['f_third_rel'])} | {_fmt(c['arms']['grad_ct']['f_third_rel'])} |')
    L.append('')
    L.append('> Sources of a third-token capture are not separable (ct co-suppression, third-token gain, tokenization, candidate capture, norm/KL differences) → this is a diagnostic figure, not identification evidence (design §1.8).\n')
    L.append('### 4.2 gap2-quintile binned table (pooled across cells)\n')
    for arm in ARMS:
        L.append(f'\n**{arm}**\n')
        L.append('| gap2 bin | bucket | n | p_away | c (given away) |')
        L.append('|---|---|---:|---|---|')
        for e in out['gap2_quintile_table'][arm]:
            for bucket in ('release', 'routing'):
                d = e[bucket]
                L.append(f'| {e['bin']} | {bucket} | {d['n']} | {_fmt(d['p_away'])} | {_fmt(d['c_given_away'])} |')
        L.append('')
    L.append('\n## 5. Discipline notes\n')
    L.append('- **Stage 2 is a mechanism diagnostic / descriptive decomposition** — it conditions on the post-treatment event `Away==1`. It is never labelled causal.')
    L.append('- The core comparison is `c_rel` vs `c_rte` (conditional), **not** `f_rel` vs `f_2nd` (unconditional); the two buckets contain different samples.')
    L.append('- `ct_rank_base == 1` (0-indexed) means the baseline runner-up is `ct` (release).')
    L.append('- **M5 co-suppression (`delta_logit(rk2)`) is UNAVAILABLE** — not stored per-case (`sw` has only `delta_ct` / `delta_argmax`). No value was fabricated. Without it, a `c_rte > c_rel` pattern cannot be fully separated from rk2 co-suppression (design §1.10 trap 4).')
    with open(os.path.join(HERE, 'f2nd_two_stage.md'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')
if __name__ == '__main__':
    main()
