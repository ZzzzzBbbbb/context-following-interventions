import os
import json
import math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ICLR = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
MODELS = ['qwen2.5-7b', 'llama-3.1-8b', 'qwen2.5-instruct', 'mistral-7b', 'qwen3-8b-base']
SPEC = {'CounterFact': ('CounterFact/interv_cf_{m}_late_dev_hard_rel2.0.json', False), 'MQuAKE': ('MQuAKE/interv_mq_{m}_late_dev_hard_rel2.0.json', True), 'TriviaQA': ('TriviaQA/interv_tqa_{m}_late_hard_rel2.0.json', False), 'PopQA': ('PopQA/interv_popqa_{m}_late_hard_rel2.0.json', False)}
DS_ORDER = ['CounterFact', 'MQuAKE', 'TriviaQA', 'PopQA']
KL_EXCLUDE = 10.0
LEV_INEFF = 0.01
DOSE_GATE = 0.8
PHASE6 = 'phase6_baseline_com/interv_caa_{m}_late_dev_hard_rel2.0.json'

def sw(r):
    return r['sw']['push|rel2.0']

def klv(p):
    k = p.get('kl')
    if k is None:
        return 0.0
    f = float(k)
    return f if math.isfinite(f) else 0.0

def lev(r):
    return r.get('lev_push')

def load(ds, m):
    p = os.path.join(ICLR, SPEC[ds][0].format(m=m))
    recs = json.load(open(p))['records']
    if SPEC[ds][1]:
        recs = [r for r in recs if r.get('src') == 'single_hop']
    return recs

def pp_keep(rs):
    out = []
    for r in rs:
        if sw(r).get('no_op'):
            continue
        lv = lev(r)
        if lv is not None and 0.0 < lv < LEV_INEFF:
            continue
        out.append(r)
    return out

def med(vals):
    vals = [v for v in vals if v is not None]
    return float(np.median(vals)) if vals else None

def dose_block(pool):
    rel = [r for r in pool if r['is_release']]
    rte = [r for r in pool if not r['is_release']]
    dr_rel = med([sw(r).get('ratio') for r in rel])
    dr_rte = med([sw(r).get('ratio') for r in rte])
    ok = dr_rel is not None and dr_rte is not None and (dr_rel >= DOSE_GATE) and (dr_rte >= DOSE_GATE)
    return dict(n=len(pool), n_rel=len(rel), n_rte=len(rte), dose_rel=dr_rel, dose_rte=dr_rte, dose_ok=bool(ok))

def cell(rs):
    n_total = len(rs)
    n_no_op = sum((1 for r in rs if sw(r).get('no_op')))
    n_lev = sum((1 for r in rs if not sw(r).get('no_op') and lev(r) is not None and (0.0 < lev(r) < LEV_INEFF)))
    relaxed_pool = pp_keep(rs)
    pp2 = [r for r in relaxed_pool if klv(sw(r)) <= KL_EXCLUDE]
    n_kl_excl = len(relaxed_pool) - len(pp2)
    return dict(n_total=n_total, n_no_op=n_no_op, n_lev_ineff=n_lev, n_relaxed=len(relaxed_pool), n_kl_exclude=n_kl_excl, n_pp2=len(pp2), relaxed=dose_block(relaxed_pool), pp2=dose_block(pp2))

def main():
    rows = []
    for ds in DS_ORDER:
        for m in MODELS:
            rs = load(ds, m)
            c = cell(rs)
            c.update(dataset=ds, model=m)
            rows.append(c)
    ph6 = []
    for m in MODELS:
        p = os.path.join(ICLR, PHASE6.format(m=m))
        if not os.path.exists(p):
            continue
        rs = json.load(open(p))['records']
        rs = [r for r in rs if r.get('src') == 'single_hop'] if any(('src' in r for r in rs[:3])) else rs
        c = cell(rs)
        c.update(model=m)
        ph6.append(c)
    uni = {}
    up = os.path.join(ICLR, 'unified_four_ds_ci.json')
    if os.path.exists(up):
        u = json.load(open(up))['datasets']
        for ds in u:
            for m in u[ds]:
                b = u[ds][m].get('b_push', {})
                uni[f'{ds}|{m}'] = dict(n_pp2=b.get('n_pp2'), nf_rel=b.get('nf_rel'), nf_rte=b.get('nf_rte'))
    out = dict(meta=dict(caliber="PP'=drop no_op+lev_ineff; +KL<=10; dose_ratio=margin_shift/T; dose_ok = median_rel>=0.8 AND median_rte>=0.8", models=MODELS, datasets=DS_ORDER), cells=rows, phase6=ph6, unified=uni)
    with open(os.path.join(HERE, 'expC_push_dose_ok.json'), 'w') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    write_md(out)
    print('wrote expC_push_dose_ok.json + expC_push_dose_ok.md')

def fmt(x, nd=3):
    return '—' if x is None else f'{x:.{nd}f}'

def write_md(out):
    L = ["# Exp C — push dose_ok on the main-table PP'+KL pool\n", '> Zero-GPU load-bearing check (re1.md / sham_results). If push fails the dose gate on the main-table pool, §4 magnitudes are INCONCLUSIVE (R3).\n', f'> Caliber: {out['meta']['caliber']}. dose_ratio = `push|rel2.0.ratio` = margin_shift/T.\n']
    cells = out['cells']
    L.append("## 1 Main table: 20 cells (dataset × model), PP'+KL pool\n")
    L.append('| dataset | model | n_pp2 | dose_rel (med) | dose_rte (med) | dose_ok |')
    L.append('|---|---|---:|---:|---:|:--:|')
    for c in cells:
        b = c['pp2']
        L.append(f'| {c['dataset']} | {c['model']} | {b['n']} | {fmt(b['dose_rel'])} | {fmt(b['dose_rte'])} | {('✅' if b['dose_ok'] else '❌')} |')
    n_ok = sum((1 for c in cells if c['pp2']['dose_ok']))
    L.append('')
    L.append(f"**PP'+KL pool: dose_ok passes {n_ok}/{len(cells)} cells.**\n")
    L.append("## 2 Relaxed pool (no KL filter) — the '3/20' comparison\n")
    L.append('| dataset | model | n_relaxed | dose_rel (med) | dose_rte (med) | dose_ok |')
    L.append('|---|---|---:|---:|---:|:--:|')
    for c in cells:
        b = c['relaxed']
        L.append(f'| {c['dataset']} | {c['model']} | {b['n']} | {fmt(b['dose_rel'])} | {fmt(b['dose_rte'])} | {('✅' if b['dose_ok'] else '❌')} |')
    n_ok_r = sum((1 for c in cells if c['relaxed']['dose_ok']))
    rte_r = [c['relaxed']['dose_rte'] for c in cells if c['relaxed']['dose_rte'] is not None]
    L.append('')
    L.append(f'**Relaxed pool: dose_ok passes {n_ok_r}/{len(cells)} cells** (re1.md claimed 3/20; routing median range here {min(rte_r):.3f}–{max(rte_r):.3f}).\n')
    L.append('## 3 Pool decomposition (per cell)\n')
    L.append('| dataset | model | n_total | n_no_op | n_lev_ineff | n_relaxed | n_kl_exclude | n_pp2 | unified n_pp2 | match |')
    L.append('|---|---|---:|---:|---:|---:|---:|---:|---:|:--:|')
    for c in cells:
        u = out['unified'].get(f'{c['dataset']}|{c['model']}', {})
        un = u.get('n_pp2')
        match = '✅' if un == c['n_pp2'] else '—' if un is None else '❌'
        L.append(f'| {c['dataset']} | {c['model']} | {c['n_total']} | {c['n_no_op']} | {c['n_lev_ineff']} | {c['n_relaxed']} | {c['n_kl_exclude']} | {c['n_pp2']} | {(un if un is not None else '—')} | {match} |')
    L.append('')
    if out['phase6']:
        L.append('## 4 phase6 `interv_caa_*` cross-check (MQuAKE-only)\n')
        L.append('| model | n_pp2 | dose_rel | dose_rte | dose_ok | n_relaxed | relaxed dose_ok |')
        L.append('|---|---:|---:|---:|:--:|---:|:--:|')
        for c in out['phase6']:
            L.append(f'| {c['model']} | {c['pp2']['n']} | {fmt(c['pp2']['dose_rel'])} | {fmt(c['pp2']['dose_rte'])} | {('✅' if c['pp2']['dose_ok'] else '❌')} | {c['relaxed']['n']} | {('✅' if c['relaxed']['dose_ok'] else '❌')} |')
        L.append('')
    L.append('## 5 Conclusion\n')
    fails = [c for c in cells if not c['pp2']['dose_ok']]
    L.append(f"- PP'+KL pool: **{n_ok}/{len(cells)} cells pass** the dose gate (rel≥0.8 AND rte≥0.8).")
    if fails:
        L.append('- Cells that FAIL (routing median < 0.8, the gap):')
        for c in fails:
            b = c['pp2']
            gap = DOSE_GATE - b['dose_rte'] if b['dose_rte'] is not None else None
            L.append(f'  - {c['dataset']}/{c['model']}: dose_rte={fmt(b['dose_rte'])} (gap {fmt(gap)}), dose_rel={fmt(b['dose_rel'])}')
    else:
        L.append('- All 20 cells pass → §4 magnitudes are readable (R3 satisfied).')
    with open(os.path.join(HERE, 'expC_push_dose_ok.md'), 'w') as f:
        f.write('\n'.join(L))
if __name__ == '__main__':
    main()
