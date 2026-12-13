import importlib.util, json, math, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.abspath(os.path.join(HERE, '..', '..'))
ICLR = os.path.abspath(os.path.join(MAIN, '..'))
MODELS = ['qwen2.5-7b', 'llama-3.1-8b', 'qwen2.5-instruct', 'mistral-7b', 'qwen3-8b-base']
D_BANDS = ['D1', 'D2', 'D3-10', 'D11-100', 'D100+']
F_BANDS = ['release', '2', '3-4', '5-11', '12+']
KEY = 'rel2.0'
KL_MAX = 10.0

def dband(rank):
    if rank is None:
        return None
    if rank == 1:
        return 'D1'
    if rank == 2:
        return 'D2'
    if 3 <= rank <= 10:
        return 'D3-10'
    if 11 <= rank <= 100:
        return 'D11-100'
    if rank > 100:
        return 'D100+'
    return None

def fband(rank):
    if rank is None:
        return None
    if rank == 1:
        return 'release'
    if rank == 2:
        return '2'
    if 3 <= rank <= 4:
        return '3-4'
    if 5 <= rank <= 11:
        return '5-11'
    if rank >= 12:
        return '12+'
    return None

def wilson(n, k, z=1.959963984540054):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [float((c - h) / d), float((c + h) / d)]

def klv(rec, s=None):
    v = rec.get('kl') if s is None else s.get('kl')
    if v is None:
        return 0.0
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 0.0
    return f if math.isfinite(f) else 0.0

def _mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

def stats(pairs, bands):
    out = {}
    for b in bands:
        sel = [x for x in pairs if x[0] == b]
        n = len(sel)
        k = sum((1 for x in sel if x[1]))
        doses = [x[2] for x in sel if x[2] is not None and math.isfinite(x[2])]
        out[b] = {'n': n, 'k': k, 'conv': k / n if n else None, 'wilson95': wilson(n, k) if n else None, 'median_dose': float(np.median(doses)) if doses else None}
    return out

def load_caa(model):
    p = os.path.join(ICLR, 'Decouple_push', 'Outside_sup_Apart', 'CAA', f'caa_cf_{model}_late.json')
    d = json.load(open(p))
    pairs = []
    for r in d['records']:
        if r.get('no_op') or r.get('lev_ineff') or klv(r) > KL_MAX:
            continue
        rank = r.get('ct_rank_base')
        if rank is None or rank == 0:
            continue
        fl = bool(r.get('sw', {}).get(f'caa|{KEY}', {}).get('flip_argmax'))
        pairs.append((rank, fl, r.get('dose_ratio')))
    return pairs

def load_push(model, cf_common):
    p = os.path.join(ICLR, 'CounterFact', f'interv_cf_{model}_late_dev_hard_rel2.0.json')
    d = json.load(open(p))
    recs = cf_common.pp_keep(d['records'], arm='push', key=KEY)
    pairs = []
    for r in recs:
        s = r['sw'][f'push|{KEY}']
        if klv(r, s) > KL_MAX:
            continue
        rank = r.get('ct_rank_base')
        if rank is None or rank == 0:
            continue
        pairs.append((rank, bool(s.get('flip_argmax')), None))
    return pairs

def load_dola(model):
    p = os.path.join(ICLR, 'Decouple_push', 'Outside_sup_Apart', 'DoLA', f'dola_cf_{model}_bhigh_single_step.json')
    d = json.load(open(p))
    pairs = []
    for r in d['records']:
        rank = r.get('ct_rank_base')
        if rank is None or rank == 0:
            continue
        fl = bool(r['sw'][f'dola|{KEY}'].get('flip_argmax'))
        pairs.append((rank, fl, None))
    return (pairs, d.get('pool'))

def to_bands(pairs, fn, bands):
    return stats([(fn(r), fl, dose) for r, fl, dose in pairs], bands)

def pool_over(per_model, bands):
    out = {}
    for b in bands:
        N = sum((per_model[m][b]['n'] for m in per_model))
        K = sum((per_model[m][b]['k'] for m in per_model))
        out[b] = {'n': N, 'k': K, 'conv': K / N if N else None, 'wilson95': wilson(N, K) if N else None}
    return out

def main():
    cf = _mod(os.path.join(ICLR, 'CounterFact', 'cf_common.py'), 'cf_supp')
    caa, push, dola = ({}, {}, {})
    caa_f, push_f, dola_f = ({}, {}, {})
    for m in MODELS:
        c_pairs = load_caa(m)
        p_pairs = load_push(m, cf)
        d_pairs, _ = load_dola(m)
        caa[m] = to_bands(c_pairs, dband, D_BANDS)
        push[m] = to_bands(p_pairs, dband, D_BANDS)
        dola[m] = to_bands(d_pairs, dband, D_BANDS)
        caa_f[m] = to_bands(c_pairs, fband, F_BANDS)
        push_f[m] = to_bands(p_pairs, fband, F_BANDS)
        dola_f[m] = to_bands(d_pairs, fband, F_BANDS)
    caa_p, push_p, dola_p = (pool_over(caa, D_BANDS), pool_over(push, D_BANDS), pool_over(dola, D_BANDS))
    caa_pf, push_pf, dola_pf = (pool_over(caa_f, F_BANDS), pool_over(push_f, F_BANDS), pool_over(dola_f, F_BANDS))
    caa_dose = {}
    for b in D_BANDS:
        vals = [caa[m][b]['median_dose'] for m in MODELS if caa[m][b]['median_dose'] is not None]
        caa_dose[b] = float(np.median(vals)) if vals else None
    dl = json.load(open(os.path.join(MAIN, 'analysis', 'push_route', 'target_geometry', 'depth_ladder.json')))
    at = dl['f_route_absolute_pooled']
    b2 = {b: {'pred': 1.0 if b == 'D1' else 0.0, 'push': at['push'][b]['f']} for b in D_BANDS}
    payload = {'meta': {'caliber': 'D-bands (D1/D2/D3-10/D11-100/D100+); rank 0 excluded', 'fine_bands_json_only': F_BANDS, 'pools': {'push': "CounterFact PP'+KL (pp_keep push + KL<=10); CF-only", 'caa': 'CAA pool (not no_op, not lev_ineff, KL<=10)', 'dola': "full HARD (pool=='hard'); no KL filter"}, 'main_ladder_note': 'main-text ladder pools all 20 cells; values here are CF-only'}, 'caa': {'per_model': caa, 'pooled': caa_p, 'pooled_median_dose': caa_dose, 'fine_bands': {'per_model': caa_f, 'pooled': caa_pf}}, 'push': {'per_model': push, 'pooled': push_p, 'fine_bands': {'per_model': push_f, 'pooled': push_pf}}, 'dola': {'per_model': dola, 'pooled': dola_p, 'fine_bands': {'per_model': dola_f, 'pooled': dola_pf}}, 'b2_pure_deletion': b2}
    with open(os.path.join(HERE, 'supp_rank_bands.json'), 'w') as fh:
        json.dump(payload, fh, indent=1, ensure_ascii=False)
    L = ['# Supplementary: conversion by baseline-rank bucket (CounterFact, five models)\n', '> Zero-GPU aggregation over existing per-case JSON. Primary caliber is the same D-band ladder as the main text: D1 (rank 1) / D2 / D3-10 / D11-100 / D100+; rank 0 excluded.\n', "> **Arm-specific pools, three different denominators.** push: CounterFact PP'+KL; CAA: its own PP'+KL-type pool; DoLA: full HARD. Counts are reported per arm.\n"]
    L.append('\n## B-1. DoLA conversion by baseline-rank bucket (D-band, CF)\n')
    L.append('| model | ' + ' | '.join(D_BANDS) + ' |')
    L.append('|---|' + '---:|' * len(D_BANDS))
    for m in MODELS:
        cells = [f'{dola[m][b]['conv']:.3f} (n={dola[m][b]['n']})' for b in D_BANDS]
        L.append(f'| {m} | ' + ' | '.join(cells) + ' |')
    L.append('| **pooled** | ' + ' | '.join((f'**{dola_p[b]['conv']:.3f}** (n={dola_p[b]['n']})' for b in D_BANDS)) + ' |')
    L.append("\n> DoLA is target-free and collapses with rank (0.389 -> 0.000 at D100+). Its absolute level is far below pressure's, so it corroborates the direction, not the magnitude. Event counts in D11-100 and D100+ are tiny (2 and 0 flips pooled).\n")
    L.append('\n## B-2. Pure top-1 deletion is not what pressure does\n')
    L.append('| bucket | pure-deletion prediction | push actual |')
    L.append('|---|---:|---:|')
    for b in D_BANDS:
        L.append(f'| {b} | {b2[b]['pred']:.3f} | {b2[b]['push']:.3f} |')
    L.append('\n> Under pure deletion the runner-up wins every time (D1=1.000) and nothing deeper wins (0.000). Pressure gives 0.812 on D1 and 0.404 on D2, so displacement is not a mechanical hand-off.\n')
    L.append('\n## B-3. CAA conversion by baseline-rank bucket (D-band, CF) vs pressure\n')
    L.append('### pooled across five models\n')
    L.append('| bucket | CAA n | CAA conv (95% Wilson) | CAA median dose_ratio | push n | push conv |')
    L.append('|---|---:|---|---:|---:|---:|')
    for b in D_BANDS:
        c, p = (caa_p[b], push_p[b])
        cci = f'[{c['wilson95'][0]:.3f}, {c['wilson95'][1]:.3f}]' if c['wilson95'] else '—'
        L.append(f'| {b} | {c['n']} | {c['conv']:.3f} {cci} | {caa_dose[b]:.3f} | {p['n']} | {p['conv']:.3f} |')
    L.append('\n### per model — CAA conv (n) | push conv (n)\n')
    L.append('| model | ' + ' | '.join(D_BANDS) + ' |')
    L.append('|---|' + '---:|' * len(D_BANDS))
    for m in MODELS:
        cells = []
        for b in D_BANDS:
            c, p = (caa[m][b], push[m][b])
            cells.append(f'{c['conv']:.3f} ({c['n']}) \\| {p['conv']:.3f} ({p['n']})')
        L.append(f'| {m} | ' + ' | '.join(cells) + ' |')
    L.append('\n> CAA and push are computed on different pools even within a cell (e.g. cf/qwen2.5-7b D1: CAA n=431, push n=437), so cross-arm ratios are cross-pool comparisons.\n')
    L.append('\n### reading\n')
    L.append('CAA conversion falls with rank (D1 0.700 -> D100+ 0.154) and its own median dose_ratio falls in parallel (0.887 -> 0.276). CAA therefore does not behave like a depth-insensitive injector: its conversion falls with rank and so does its own dose. The decline tracks its dose shortfall, which is why the external-arm read-out keeps CAA at INCONCLUSIVE (dose not comparable) rather than reading its likelihood ratio.\n')
    with open(os.path.join(HERE, 'supp_rank_bands.md'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')
    print('wrote supp_rank_bands.json / .md')
    make_figure(push_p, caa_p, dola_p)

def make_figure(push_p, caa_p, dola_p):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.weight'] = 'bold'
    plt.rcParams['axes.labelweight'] = 'bold'
    plt.rcParams['mathtext.default'] = 'bf'
    x = np.arange(len(D_BANDS))
    series = [('push (CF-only)', push_p, '#c23b22', 's', '-'), ('CAA (CF-only)', caa_p, '#6a3d9a', 'D', '--'), ('DoLA (CF-only)', dola_p, '#1f77b4', '^', '-.')]
    fig, ax = plt.subplots(figsize=(6.2, 4.1), dpi=150)
    for label, tab, color, mk, ls in series:
        xs = [i for i, b in enumerate(D_BANDS) if tab[b]['conv'] is not None]
        ys = [tab[b]['conv'] for b in D_BANDS if tab[b]['conv'] is not None]
        ax.plot(xs, ys, ls, color=color, linewidth=1.8, zorder=2, label=label)
        for i in xs:
            y = tab[D_BANDS[i]]['conv']
            lo, hi = tab[D_BANDS[i]]['wilson95']
            ax.errorbar([i], [y], yerr=[[y - lo], [hi - y]], fmt='none', color=color, capsize=2.6, linewidth=1.0, zorder=2)
            ax.plot([i], [y], marker=mk, color=color, markersize=8, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(D_BANDS)
    ax.set_ylim(0, 1.05)
    ax.set_xlim(-0.3, 4.3)
    ax.set_ylabel('conversion $P(\\arg\\max=\\mathrm{ct})$', fontsize=11)
    ax.set_xlabel('baseline-rank bucket', fontsize=11, labelpad=20)
    ax.tick_params(labelsize=10)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(frameon=False, loc='upper right', prop={'weight': 'bold', 'size': 9})
    fig.subplots_adjust(bottom=0.23)
    fig.savefig(os.path.join(HERE, 'fig_supp_rank_bands.pdf'))
    fig.savefig(os.path.join(HERE, 'fig_supp_rank_bands.png'), dpi=300)
    print('wrote fig_supp_rank_bands.pdf / .png')
if __name__ == '__main__':
    main()
