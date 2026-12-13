import json, os, glob
HERE = os.path.dirname(os.path.abspath(__file__))
ICLR = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
RES = os.path.join(ICLR, 'main', 'analysis', 'step0_results')
FIGS = os.path.join(HERE, 'figs')
os.makedirs(FIGS, exist_ok=True)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
MODELS = ['qwen2.5-7b', 'llama-3.1-8b', 'qwen2.5-instruct', 'mistral-7b', 'qwen3-8b-base']

def main():
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2))
    axes = axes.ravel()
    for ax, m in zip(axes, MODELS):
        p = os.path.join(RES, f'lw_step0b_ctrank_{m}.json')
        if not os.path.exists(p):
            ax.axis('off')
            continue
        d = json.load(open(p))
        V, w = (d['vocab_size'], d['windows'])
        lw_floor = 0.7
        for bkt, style in (('all', dict(lw=2.4, color='C0', zorder=5)), ('release', dict(lw=1.0, color='C2', ls='-', alpha=0.85)), ('routing', dict(lw=1.0, color='C3', ls='--', alpha=0.85))):
            fr = d['per_bucket'][bkt]['rank_med_per_layer']
            ks = sorted((int(k) for k in fr))
            ys = [max(fr[str(k)], lw_floor) for k in ks]
            ax.plot(ks, ys, label=bkt if bkt == 'all' else f'{bkt} bucket', **style)
        ax.axvspan(w['early'][0], w['early'][-1], color='tab:blue', alpha=0.1)
        ax.axvspan(w['late'][0], w['late'][-1], color='tab:red', alpha=0.18)
        pf = d.get('emergence_profile', {}).get('all', {})
        if pf.get('argmin_layer') is not None:
            a = pf['argmin_layer']
            ax.scatter([a], [max(pf.get('rank_med_final', 0.9), 0.9)], marker='*', s=140, color='k', zorder=6, label=f'argmin (L{a}, aux)')
        g = os.path.join(RES, f'lw_step0_cf_{m}.json')
        if os.path.exists(g):
            gj = json.load(open(g))
            if gj.get('peak_layer') is not None:
                ax.axvline(gj['peak_layer'], color='tab:green', ls=':', lw=1.6, label=f'grad peak (L{gj['peak_layer']})')
        ax.set_yscale('log')
        ax.set_ylim(lw_floor * 0.8, 2 * V)
        ax.set_xlabel('block index')
        ax.set_ylabel('median ct rank (log)')
        t1 = f'{m}   |  reading={d['reading']} (argmin=L{pf.get('argmin_layer')}, old argmin-rule={d.get('reading_argmin_rule')})'
        t2 = f'descriptive: {pf.get('reading_descriptive')}   |   vocab={V}'
        ax.set_title(t1 + '\n' + t2, fontsize=9)
        ax.grid(alpha=0.25, which='both')
        ax.legend(fontsize=7, loc='lower left')
    axes[-1].axis('off')
    fig.suptitle('Step 0b — per-layer median ct rank (logit-lens, base forward only); shaded: early (blue) / late (red) windows; green dotted = Step 0 gradient peak; ★ = argmin layer', fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    png = os.path.join(HERE, 'fig_ct_rank_curve.png')
    pdf = os.path.join(HERE, 'fig_ct_rank_curve.pdf')
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    for ext in ('png', 'pdf'):
        old = os.path.join(FIGS, f'ct_rank_curve.{ext}')
        new = os.path.join(HERE, f'fig_ct_rank_curve.{ext}')
        try:
            if os.path.islink(old) or os.path.exists(old):
                os.remove(old)
            os.symlink(new, old)
        except OSError:
            pass
    print(f'Saved: {png}\nSaved: {pdf}')
    print(f'symlinked: {os.path.join(FIGS, 'ct_rank_curve.png')} -> {png}')
if __name__ == '__main__':
    main()
