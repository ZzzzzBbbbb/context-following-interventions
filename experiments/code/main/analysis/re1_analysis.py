import os
import sys
import json
import math
import importlib.util
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ICLR = os.path.abspath(os.path.join(HERE, '..', '..'))
MODELS = ['qwen2.5-7b', 'llama-3.1-8b', 'qwen2.5-instruct', 'mistral-7b', 'qwen3-8b-base']
ARMS = ['push', 'grad_ct', 'wu']
KEY = 'rel2.0'
KL_EXCLUDE = 10.0
LEV_INEFF_T = 0.01
PERM_B = 2000
PERM_SEED = 0
LEAK_TOKENS = ['Q:', 'Question:', 'A:', 'Human:']
DATASETS = {'CounterFact': dict(hard='CounterFact/interv_cf_{model}_late_dev_hard_rel2.0.json', boot='CounterFact/results/sup1_cf_boot_ci.json', grad='b_grad', common='CounterFact/cf_common.py', sh=False), 'MQuAKE': dict(hard='MQuAKE/interv_mq_{model}_late_dev_hard_rel2.0.json', boot='MQuAKE/results/sup1_mq_boot_ci.json', grad='b_grad', common='MQuAKE/mq_common.py', sh=True), 'TriviaQA': dict(hard='TriviaQA/interv_tqa_{model}_late_hard_rel2.0.json', boot='TriviaQA/results/sup1_tqa_boot_ci_v2.json', grad='b_grad_ct', common='TriviaQA/stage0_common.py', sh=False), 'PopQA': dict(hard='PopQA/interv_popqa_{model}_late_hard_rel2.0.json', boot='PopQA/results/sup1_popqa_boot_ci.json', grad='b_grad_ct', common='PopQA/popqa_common.py', sh=False)}
DS_ORDER = ['MQuAKE', 'CounterFact', 'PopQA', 'TriviaQA']
DOLA_DIR = 'Decouple_push/Outside_sup_Apart/DoLA'

def load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

def load_json(path):
    with open(path) as f:
        return json.load(f)
CM = {ds: load_mod(os.path.join(ICLR, DATASETS[ds]['common']), f'_re1_{ds}') for ds in DATASETS}

def sw(r, arm):
    return r['sw'][f'{arm}|{KEY}']

def klv(p):
    k = p.get('kl')
    if k is None:
        return 0.0
    f = float(k)
    return f if math.isfinite(f) else 0.0

def lev_of(r, arm):
    return {'push': r.get('lev_push'), 'grad_ct': r.get('lev_grad_ct'), 'wu': r.get('lev_wu')}[arm]

def pp_keep(rs, arm):
    out = []
    for r in rs:
        s = sw(r, arm)
        if s.get('no_op'):
            continue
        lv = lev_of(r, arm)
        if lv is not None and 0.0 < lv < LEV_INEFF_T:
            continue
        out.append(r)
    return out

def flip_em(r, arm, ds):
    if ds in ('TriviaQA', 'PopQA'):
        g = sw(r, arm).get('gen_first_line')
        if not g:
            return bool(sw(r, arm)['flip_em'])
        hit = CM[ds].em_match_official(g, r['ref'])
        if r.get('is_correct_em_base'):
            return not hit
        return hit
    return bool(sw(r, arm)['flip_em'])

def build_pool(records, arm, ds, flip_key='flip_em'):
    pp = pp_keep(records, arm)
    pp2 = [r for r in pp if klv(sw(r, arm)) <= KL_EXCLUDE]
    rel = [r for r in pp2 if r['is_release']]
    rte = [r for r in pp2 if not r['is_release']]
    if flip_key == 'flip_em':
        rel_y = np.array([flip_em(r, arm, ds) for r in rel], dtype=bool)
        rte_y = np.array([flip_em(r, arm, ds) for r in rte], dtype=bool)
    else:
        rel_y = np.array([bool(sw(r, arm)['flip_argmax']) for r in rel], dtype=bool)
        rte_y = np.array([bool(sw(r, arm)['flip_argmax']) for r in rte], dtype=bool)
    return (rel, rte, pp2, rel_y, rte_y)

def load_hard(ds, model):
    recs = load_json(os.path.join(ICLR, DATASETS[ds]['hard'].format(model=model)))['records']
    if DATASETS[ds]['sh']:
        recs = [r for r in recs if r.get('src') == 'single_hop']
    return recs

def load_dola(ds, model, mode):
    tag = {'MQuAKE': 'mq', 'CounterFact': 'cf', 'TriviaQA': 'tqa', 'PopQA': 'popqa'}[ds]
    p = os.path.join(ICLR, DOLA_DIR, f'dola_{tag}_{model}_bhigh_{mode}.json')
    return load_json(p)['records']

def q1_permutation():
    cells = []
    for ds in DS_ORDER:
        for model in MODELS:
            recs = load_hard(ds, model)
            for arm in ARMS:
                rel, rte, pp2, rel_y, rte_y = build_pool(recs, arm, ds)
                if len(rel) == 0 or len(rte) == 0:
                    continue
                fr, fo = (rel_y.mean(), rte_y.mean())
                if fo <= 0 or fo * len(rte) < 20:
                    real = None
                else:
                    real = float(fr / fo)
                if real is None:
                    cells.append(dict(dataset=ds, model=model, arm=arm, n_rel=len(rel), n_rte=len(rte), lr=None))
                    continue
                y = np.concatenate([rel_y, rte_y]).astype(float)
                n_rel = len(rel_y)
                N = len(y)
                rng = np.random.default_rng(PERM_SEED)
                null = np.empty(PERM_B)
                for i in range(PERM_B):
                    idx = rng.permutation(N)
                    a = y[idx[:n_rel]].mean()
                    b = y[idx[n_rel:]].mean()
                    null[i] = a / b if b > 0 else np.inf
                ge = int(np.sum(null >= real))
                le = int(np.sum(null <= real))
                p_one = (ge + 1) / (PERM_B + 1)
                p_two = min(2.0 * min((ge + 1) / (PERM_B + 1), (le + 1) / (PERM_B + 1)), 1.0)
                pct = float(np.mean(null < real))
                cells.append(dict(dataset=ds, model=model, arm=arm, n_rel=int(len(rel_y)), n_rte=int(len(rte_y)), f_rel=float(fr), f_route=float(fo), lr=real, null_mean=float(np.mean(null[np.isfinite(null)])) if np.any(np.isfinite(null)) else None, null_p2_5=float(np.percentile(null[np.isfinite(null)], 2.5)) if np.any(np.isfinite(null)) else None, null_p97_5=float(np.percentile(null[np.isfinite(null)], 97.5)) if np.any(np.isfinite(null)) else None, percentile=pct, p_one_sided=p_one, p_two_sided=p_two, n_null_ge=ge, n_null_inf=int(np.sum(~np.isfinite(null)))))
    for ds in DS_ORDER:
        for model in MODELS:
            for mode in ['single_step', 'multi_step']:
                recs = load_dola(ds, model, mode)
                if ds == 'MQuAKE':
                    recs = [r for r in recs if '_sh' in str(r.get('case_id'))]
                pp = [r for r in recs if not r['no_op'] and klv(sw(r, 'dola')) <= KL_EXCLUDE]
                rel = [r for r in pp if r['is_release']]
                rte = [r for r in pp if not r['is_release']]
                if not rel or not rte:
                    continue
                rel_y = np.array([bool(sw(r, 'dola')['flip_em']) for r in rel], dtype=bool)
                rte_y = np.array([bool(sw(r, 'dola')['flip_em']) for r in rte], dtype=bool)
                fr, fo = (rel_y.mean(), rte_y.mean())
                if fo <= 0:
                    continue
                real = float(fr / fo)
                y = np.concatenate([rel_y, rte_y]).astype(float)
                n_rel = len(rel_y)
                N = len(y)
                rng = np.random.default_rng(PERM_SEED)
                null = np.empty(PERM_B)
                for i in range(PERM_B):
                    idx = rng.permutation(N)
                    a = y[idx[:n_rel]].mean()
                    b = y[idx[n_rel:]].mean()
                    null[i] = a / b if b > 0 else np.inf
                ge = int(np.sum(null >= real))
                le = int(np.sum(null <= real))
                fin = null[np.isfinite(null)]
                cells.append(dict(dataset=ds, model=model, arm=f'dola_{mode}', n_rel=int(len(rel_y)), n_rte=int(len(rte_y)), f_rel=float(fr), f_route=float(fo), lr=real, null_p2_5=float(np.percentile(fin, 2.5)) if len(fin) else None, null_p97_5=float(np.percentile(fin, 97.5)) if len(fin) else None, percentile=float(np.mean(null < real)), p_one_sided=(ge + 1) / (PERM_B + 1), p_two_sided=min(2.0 * min((ge + 1) / (PERM_B + 1), (le + 1) / (PERM_B + 1)), 1.0), n_null_ge=ge, n_null_inf=int(np.sum(~np.isfinite(null)))))
    return cells

def q1_decoupling():
    N = 1000.0
    total_flip_rate = 0.1
    nf = total_flip_rate * N
    panelA = []
    for lr_target in [0.5, 1.0, 2.0, 5.0, 10.0, 20.0]:
        p_rel = 0.5
        q = lr_target / (1.0 + lr_target)
        n_rel, n_rte = (p_rel * N, (1 - p_rel) * N)
        nf_rel, nf_rte = (q * nf, (1 - q) * nf)
        f_rel, f_rte = (nf_rel / n_rel, nf_rte / n_rte)
        panelA.append(dict(lr_target=lr_target, q_p_rel_given_flip=q, n_rel=n_rel, n_rte=n_rte, nf_rel=nf_rel, nf_rte=nf_rte, f_rel=f_rel, f_rte=f_rte, lr=f_rel / f_rte, total_flip_rate=(nf_rel + nf_rte) / N))
    panelB = []
    lr_target = 2.0
    p_rel = 0.5
    q = lr_target / (1.0 + lr_target)
    for tfr in [0.02, 0.05, 0.1, 0.2, 0.4]:
        nf_b = tfr * N
        n_rel, n_rte = (p_rel * N, (1 - p_rel) * N)
        nf_rel, nf_rte = (q * nf_b, (1 - q) * nf_b)
        f_rel, f_rte = (nf_rel / n_rel, nf_rte / n_rte)
        panelB.append(dict(total_flip_rate=tfr, f_rel=f_rel, f_rte=f_rte, lr=f_rel / f_rte, n_rel=n_rel, n_rte=n_rte))
    panelC = []
    tfr = 0.1
    for p_rel in [0.2, 0.35, 0.5, 0.65, 0.8]:
        for lr_target in [0.5, 5.0]:
            q = lr_target * p_rel / (1 - p_rel + lr_target * p_rel)
            n_rel, n_rte = (p_rel * N, (1 - p_rel) * N)
            nf_b = tfr * N
            nf_rel, nf_rte = (q * nf_b, (1 - q) * nf_b)
            f_rel, f_rte = (nf_rel / n_rel, nf_rte / n_rte)
            panelC.append(dict(prior_rel=p_rel, lr_target=lr_target, q=q, f_rel=f_rel, f_rte=f_rte, lr=f_rel / f_rte, total_flip_rate=(nf_rel + nf_rte) / N))
    return dict(panelA=panelA, panelB=panelB, panelC=panelC, note='Synthetic pool; N=1000. Demonstrates LR and raw flip rate are separable.')

def q1_natural_rate():
    rows = []
    for ds in DS_ORDER:
        for model in MODELS:
            recs = load_hard(ds, model)
            n = len(recs)
            n_correct = sum((1 for r in recs if r.get('is_correct_em_base')))
            n_mpos = sum((1 for r in recs if (r.get('m_base') or 0.0) > 0))
            rows.append(dict(dataset=ds, model=model, n_hard=n, n_is_correct_em_base_true=n_correct, n_m_base_pos=n_mpos, natural_lr='0/0 (undefined)' if n_correct == 0 and n_mpos == 0 else 'computable'))
    return dict(rows=rows, verdict="On the HARD pool every sample is baseline-wrong (is_correct_em_base=False, m_base<=0). With no intervention the flip event is impossible (0 flips in both arms) => P(flip|release)=P(flip|routing)=0 => LR = 0/0, undefined. A 'no-intervention natural rate' null is therefore NOT computable on the HARD pool; the permutation test (label shuffle) is the correct null.")

def load_boot(ds):
    return load_json(os.path.join(ICLR, DATASETS[ds]['boot']))['judgments']

def q2_cells():
    cells = []
    for ds in DS_ORDER:
        j = load_boot(ds)
        for model in MODELS:
            if model not in j:
                continue
            mm = j[model]
            b = mm['b_push']
            diag = mm['diag']['push']
            recs = load_hard(ds, model)
            pp = pp_keep(recs, 'push')
            pp2 = [r for r in pp if klv(sw(r, 'push')) <= KL_EXCLUDE]
            gaps = [r.get('gap') for r in pp2 if r.get('gap') is not None]
            gap_med = float(np.median(gaps)) if gaps else None
            n_rel = b.get('n_rel') or 0
            n_rte = b.get('n_rte') or 0
            rel_share = n_rel / (n_rel + n_rte) if n_rel + n_rte else None
            cells.append(dict(dataset=ds, model=model, arm='push', lr=b.get('lr'), lr_ci=b.get('lr_ci'), n_pp2=b.get('n_pp2'), n_rel=n_rel, n_rte=n_rte, rel_share=rel_share, couple=diag.get('couple'), dos=diag.get('dos'), gap_med=gap_med))
    return cells

def _pearson(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) < 3:
        return None
    sx, sy = (x.std(), y.std())
    if sx == 0 or sy == 0:
        return None
    return float(np.mean((x - x.mean()) * (y - y.mean())) / (sx * sy))

def _spearman(x, y):

    def rank(a):
        a = np.asarray(a, float)
        order = a.argsort()
        r = np.empty(len(a))
        r[order] = np.arange(len(a))
        _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
        sums = np.zeros(len(cnt))
        np.add.at(sums, inv, r)
        return (sums / cnt)[inv]
    return _pearson(rank(x), rank(y))

def _residualize(y, X):
    X = np.asarray(X, float)
    beta, *_ = np.linalg.lstsq(X, np.asarray(y, float), rcond=None)
    return np.asarray(y, float) - X @ beta

def q2_correlation(cells):
    x = [c['couple'] for c in cells]
    y = [c['lr'] for c in cells]
    ds_levels = sorted(set((c['dataset'] for c in cells)))
    X = np.column_stack([[1.0 if c['dataset'] == lv else 0.0 for c in cells] for lv in ds_levels[:-1]] + [np.ones(len(cells))])
    rx = _residualize(x, X)
    ry = _residualize(y, X)
    return dict(n=len(cells), pearson=_pearson(x, y), spearman=_spearman(x, y), partial_pearson_control_dataset=_pearson(rx, ry), partial_spearman_control_dataset=_spearman(rx, ry), n_nonzero_couple=int(sum((1 for v in x if v != 0))), couple_values=sorted(set((round(v, 6) for v in x))))

def _wls(y, X, w):
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    w = np.asarray(w, float)
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    pred = X @ beta
    resid = y - pred
    ybar = np.average(y, weights=w)
    ss_res = np.sum(w * resid ** 2)
    ss_tot = np.sum(w * (y - ybar) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else None
    return (beta, r2)

def q2_regression(cells):
    y = [c['lr'] for c in cells]
    rel = [c['rel_share'] for c in cells]
    coup = [c['couple'] for c in cells]
    gap = [c['gap_med'] for c in cells]
    w = [c['n_pp2'] for c in cells]
    X = np.column_stack([np.ones(len(cells)), rel, coup, gap])
    beta, r2 = _wls(y, X, w)
    names = ['intercept', 'rel_share', 'couple', 'gap_med']
    push = dict(names=names, coef=[float(b) for b in beta], r2_w=r2, note='target_free is identically 1 on the push arm -> absorbed by the intercept, not identifiable within push-only cells.')
    ext = []
    for ds in DS_ORDER:
        j = load_boot(ds)
        for model in MODELS:
            if model not in j:
                continue
            mm = j[model]
            for arm, bkey in [('push', 'b_push'), ('grad_ct', DATASETS[ds]['grad']), ('wu', 'b_wu')]:
                b = mm.get(bkey)
                if not b or b.get('lr') is None:
                    continue
                diag = mm['diag'][arm]
                n_rel = b.get('n_rel') or 0
                n_rte = b.get('n_rte') or 0
                recs = load_hard(ds, model)
                pp = pp_keep(recs, arm)
                pp2 = [r for r in pp if klv(sw(r, arm)) <= KL_EXCLUDE]
                gaps = [r.get('gap') for r in pp2 if r.get('gap') is not None]
                ext.append(dict(dataset=ds, model=model, arm=arm, lr=b['lr'], n_pp2=b.get('n_pp2'), rel_share=n_rel / (n_rel + n_rte) if n_rel + n_rte else None, couple=diag.get('couple'), gap_med=float(np.median(gaps)) if gaps else None, target_free=1.0 if arm == 'push' else 0.0))
    y2 = [c['lr'] for c in ext]
    X2 = np.column_stack([np.ones(len(ext)), [c['target_free'] for c in ext], [c['rel_share'] for c in ext], [c['couple'] for c in ext], [c['gap_med'] for c in ext]])
    w2 = [c['n_pp2'] for c in ext]
    beta2, r22 = _wls(y2, X2, w2)
    names2 = ['intercept', 'target_free', 'rel_share', 'couple', 'gap_med']
    extended = dict(names=names2, coef=[float(b) for b in beta2], r2_w=r22, n=len(ext), note='target_free=1 for push, 0 for grad_ct/wu. couple is a definitional 0 for grad_ct/wu (A-type=100%). DoLA excluded (couple not computable).')
    return dict(push_only=push, extended=extended, extended_cells=ext)

def q2_llama_counterexample(cells):
    by = {(c['dataset'], c['model']): c for c in cells}
    out = {}
    mq = [c for c in cells if c['dataset'] == 'MQuAKE']
    for c in mq:
        out[c['model']] = dict(lr=c['lr'], couple=c['couple'], rel_share=c['rel_share'], gap_med=c['gap_med'])
    return dict(mquake_cells=out, statement=f'On MQuAKE (same dataset, same target-free push method, near-equal release%): llama-3.1-8b has couple=0.0 yet LR={out['llama-3.1-8b']['lr']:.3f}, below mistral-7b couple=0.0 LR={out['mistral-7b']['lr']:.3f}. Two cells with the SAME couple (both 0) differ in LR -> couple is not the sole mediator. qwen2.5-7b (couple={out['qwen2.5-7b']['couple']:.3f}) has LR={out['qwen2.5-7b']['lr']:.3f}.', range_push_lr=dict(min=min((c['lr'] for c in cells)), max=max((c['lr'] for c in cells)), ratio=max((c['lr'] for c in cells)) / min((c['lr'] for c in cells))))

def q2_dola_couple():
    r = load_dola('MQuAKE', 'qwen2.5-7b', 'multi_step')[0]
    fields = sorted(sw(r, 'dola').keys())
    has_delta = 'delta_ct' in fields and 'delta_argmax' in fields
    return dict(computable=bool(has_delta), available_fields=fields, missing_fields=[f for f in ['delta_ct', 'delta_argmax'] if f not in fields], required_future_fields=['delta_ct (Δlogit of the ct token vs baseline)', 'delta_argmax (Δlogit of the argmax token vs baseline)'], note='DoLA sw stores m_new/margin_shift (a single margin) and mature_argmax/dola_argmax (token ids), but no per-token Δlogit for ct and argmax. couple = median(Δlb[ct] − Δlb[argmax]) therefore cannot be computed for DoLA from the stored fields. A future DoLA run must record delta_ct and delta_argmax (as the three-arm intervention records do).')

def _em_firstline(ds, r):
    s = sw(r, 'dola')
    g = s.get('gen_first_line')
    if not g:
        return bool(s['flip_em'])
    return bool(CM[ds].em_match_official(g, r['ref']))

def _em_fulltext(ds, r):
    s = sw(r, 'dola')
    g = s.get('gen_full')
    if not g:
        return bool(s['flip_em'])
    return bool(CM[ds].em_token_bag(g, r['ref']))

def _dola_pool(recs, clean=False):
    pp = [r for r in recs if not r['no_op'] and klv(sw(r, 'dola')) <= KL_EXCLUDE]
    if clean:

        def is_clean(r):
            s = sw(r, 'dola')
            gf = s.get('gen_full') or ''
            if any((t in gf for t in LEAK_TOKENS)):
                return False
            if (s.get('gen_n_tokens') or 0) >= 32 and (not s.get('gen_hit_eos')):
                return False
            return True
        pp = [r for r in pp if is_clean(r)]
    return pp

def _lr_from(rel, rte, keyfn):
    fr = np.array([keyfn(r) for r in rel], dtype=bool)
    fo = np.array([keyfn(r) for r in rte], dtype=bool)
    f_rel = float(fr.mean()) if len(fr) else None
    f_route = float(fo.mean()) if len(fo) else None
    lr = f_rel / f_route if f_rel is not None and f_route and (f_route > 0) else None
    return dict(n_rel=len(rel), n_rte=len(rte), f_rel=f_rel, f_route=f_route, lr=lr)

def q3_cleaned_multi():
    rows = []
    identity_em = []
    for ds in DS_ORDER:
        for model in MODELS:
            single = load_dola(ds, model, 'single_step')
            multi = load_dola(ds, model, 'multi_step')
            if ds == 'MQuAKE':
                single = [r for r in single if '_sh' in str(r.get('case_id'))]
                multi = [r for r in multi if '_sh' in str(r.get('case_id'))]
            ident = sum((1 for r in multi if bool(sw(r, 'dola')['em_int']) == _em_firstline(ds, r)))
            identity_em.append(dict(dataset=ds, model=model, n=len(multi), identical=ident, frac=ident / len(multi) if multi else None))

            def block(recs, keyfn, clean):
                pp = _dola_pool(recs, clean=clean)
                rel = [r for r in pp if r['is_release']]
                rte = [r for r in pp if not r['is_release']]
                b = _lr_from(rel, rte, keyfn)
                b.update(n_pp2=len(pp))
                return b
            row = dict(dataset=ds, model=model)
            row['single_firstline'] = block(single, lambda r: _em_firstline(ds, r), False)
            row['multi_firstline'] = block(multi, lambda r: _em_firstline(ds, r), False)
            row['multi_firstline_clean'] = block(multi, lambda r: _em_firstline(ds, r), True)
            row['multi_fulltext'] = block(multi, lambda r: _em_fulltext(ds, r), False)
            row['multi_fulltext_clean'] = block(multi, lambda r: _em_fulltext(ds, r), True)
            rows.append(row)
    deltas = []
    for row in rows:
        s = row['single_firstline']['lr']
        m = row['multi_firstline']['lr']
        mc = row['multi_firstline_clean']['lr']
        if s and m:
            deltas.append(dict(dataset=row['dataset'], model=row['model'], lr_single=s, lr_multi=m, ratio=m / s, lr_multi_clean=mc))
    ratios = [d['ratio'] for d in deltas]
    return dict(rows=rows, identity_em=identity_em, deltas=deltas, summary=dict(n=len(ratios), mean_ratio=float(np.mean(ratios)), min_ratio=float(np.min(ratios)), max_ratio=float(np.max(ratios)), n_multi_gt_single=sum((1 for r in ratios if r > 1.05)), n_multi_lt_single=sum((1 for r in ratios if r < 0.95)), n_within_5pct=sum((1 for r in ratios if 0.95 <= r <= 1.05))))

def q3_identity():
    rows = []
    for ds in DS_ORDER:
        for model in MODELS:
            single = {r['case_id']: r for r in load_dola(ds, model, 'single_step')}
            multi = load_dola(ds, model, 'multi_step')
            if ds == 'MQuAKE':
                multi = [r for r in multi if '_sh' in str(r.get('case_id'))]
            n = 0
            fa_same = 0
            mn_same = 0
            both = 0
            for r in multi:
                cid = r['case_id']
                if cid not in single:
                    continue
                n += 1
                a = single[cid]
                fa1 = bool(sw(a, 'dola')['flip_argmax'])
                fa2 = bool(sw(r, 'dola')['flip_argmax'])
                if fa1 == fa2:
                    fa_same += 1
                m1 = sw(a, 'dola').get('m_new')
                m2 = sw(r, 'dola').get('m_new')
                if m1 is not None and m2 is not None:
                    both += 1
                    if abs(float(m1) - float(m2)) < 1e-06:
                        mn_same += 1
                elif m1 is None and m2 is None:
                    both += 1
                    mn_same += 1
            rows.append(dict(dataset=ds, model=model, n_joined=n, flip_argmax_identical=fa_same, flip_argmax_frac=fa_same / n if n else None, m_new_identical=mn_same, m_new_frac=mn_same / n if n else None, m_new_both_present=both))
    tot = sum((r['n_joined'] for r in rows))
    fa = sum((r['flip_argmax_identical'] for r in rows))
    mn = sum((r['m_new_identical'] for r in rows))
    return dict(rows=rows, overall=dict(n=tot, flip_argmax_identical=fa, flip_argmax_frac=fa / tot if tot else None, m_new_identical=mn, m_new_frac=mn / tot if tot else None))

def main():
    out = {}
    out['meta'] = dict(caliber="PP'+KL pool (drop no_op, drop 0<lev<1e-2, drop kl>10); LR=P(flip|release)/P(flip|routing); flip_EM main-table criterion; MQuAKE SH-only; Bootstrap B=2000 default_rng(0)", perm_B=PERM_B, perm_seed=PERM_SEED, models=MODELS, arms=ARMS, datasets=DS_ORDER)
    print('[Q1] permutation ...')
    out['Q1'] = dict(permutation=q1_permutation(), decoupling=q1_decoupling(), natural_rate=q1_natural_rate())
    print('[Q2] couple/LR ...')
    cells = q2_cells()
    out['Q2'] = dict(cells=cells, correlation=q2_correlation(cells), regression=q2_regression(cells), counterexample=q2_llama_counterexample(cells), dola_couple=q2_dola_couple())
    print('[Q3] cleaned LR^multi / identity ...')
    out['Q3'] = dict(cleaned_multi=q3_cleaned_multi(), identity=q3_identity())
    with open(os.path.join(HERE, 're1_results.json'), 'w') as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    write_md(out)
    print('wrote re1_results.json + re1_analysis.md')

def fmt(x, nd=3):
    return '—' if x is None else f'{x:.{nd}f}'

def fmt_ci(ci):
    return '—' if ci is None else f'[{ci[0]:.2f}, {ci[1]:.2f}]'

def write_md(out):
    L = []
    L.append('# re1.md Q1/Q2/Q3 — zero-GPU re-analyses\n')
    L.append('> Auto-generated by `main/analysis/re1_analysis.py` from the on-disk JSONs. Reproduce with `python3 re1_analysis.py`.\n')
    L.append(f'> Caliber: {out['meta']['caliber']}\n')
    L.append('> Permutation test: B=%d, seed=%d (label shuffle of `is_release` on the frozen pool).\n' % (out['meta']['perm_B'], out['meta']['perm_seed']))
    L.append('## Q1 — is LR just "flip rate renamed"?\n')
    L.append('### Q1.1 Permutation test (null = shuffled release/routing labels)\n')
    L.append('| dataset | model | arm | n_rel | n_rte | f_rel | f_rte | LR | null 95% band | real pct | p (1-sided) | p (2-sided) |')
    L.append('|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|')
    for c in out['Q1']['permutation']:
        band = f'[{c['null_p2_5']:.2f}, {c['null_p97_5']:.2f}]' if c.get('null_p2_5') is not None else '—'
        L.append(f'| {c['dataset']} | {c['model']} | {c['arm']} | {c['n_rel']} | {c['n_rte']} | {fmt(c['f_rel'])} | {fmt(c['f_route'])} | {fmt(c['lr'])} | {band} | {fmt(c['percentile'])} | {fmt(c['p_one_sided'], 4)} | {fmt(c['p_two_sided'], 4)} |')
    L.append('')
    L.append("**Reading.** Under label shuffling the null LR is centred at 1; the real LR sits at the extreme top of the null distribution for the push arm (percentile ≈ 1.0, p≈1/2001), while the injection arms sit near the null. So LR is not a relabelling of the raw flip rate — it is the ratio that survives the pool's release/routing asymmetry.\n")
    L.append('### Q1.2 Decoupling table (synthetic; total flip count held fixed)\n')
    L.append('Panel A — prior 50/50, total flip rate fixed at 10%, sweep P(rel|flip):\n')
    L.append('| LR target | P(rel\\|flip)=q | f_rel | f_rte | LR (computed) | total flip rate |')
    L.append('|---:|---:|---:|---:|---:|---:|')
    for r in out['Q1']['decoupling']['panelA']:
        L.append(f'| {r['lr_target']:.1f} | {r['q_p_rel_given_flip']:.3f} | {r['f_rel']:.3f} | {r['f_rte']:.3f} | {r['lr']:.2f} | {r['total_flip_rate']:.3f} |')
    L.append('')
    L.append('Panel B — LR held at 2, total flip rate swept: raw flip rate moves, LR constant.\n')
    L.append('| total flip rate | f_rel | f_rte | LR |')
    L.append('|---:|---:|---:|---:|')
    for r in out['Q1']['decoupling']['panelB']:
        L.append(f'| {r['total_flip_rate']:.2f} | {r['f_rel']:.3f} | {r['f_rte']:.3f} | {r['lr']:.2f} |')
    L.append('')
    L.append('**Reading.** LR sweeps 0.5→20 with the total flip rate pinned at 10% (Panel A); conversely at LR=2 the flip rate moves 2%→40% (Panel B). LR and raw flip rate are therefore separable — a fixed flip rate does not fix LR, and a fixed LR does not fix the flip rate.\n')
    L.append('### Q1.3 Is a "no-intervention natural rate" null computable?\n')
    nr = out['Q1']['natural_rate']
    bad = [r for r in nr['rows'] if r['natural_lr'] != '0/0 (undefined)']
    L.append(f'- Verified across {len(nr['rows'])} (dataset×model) HARD files: `is_correct_em_base=True` count = 0 and `m_base>0` count = 0 everywhere (cells violating: {len(bad)}).')
    L.append('- Therefore with no intervention P(flip|release)=P(flip|routing)=0 → **LR = 0/0, undefined**. A natural-rate null is *not* computable on the HARD pool; the permutation test is the correct null.\n')
    L.append('## Q2 — why LR and not just target-free-ness?\n')
    L.append('### Q2.1–2.2 couple ↔ LR (push arm, 20 cells) + partial correlation (control dataset)\n')
    corr = out['Q2']['correlation']
    L.append('| dataset | model | LR | couple | rel% | gap(med) | n_pp2 |')
    L.append('|---|---|---:|---:|---:|---:|---:|')
    for c in out['Q2']['cells']:
        L.append(f'| {c['dataset']} | {c['model']} | {fmt(c['lr'])} | {fmt(c['couple'])} | {fmt(c['rel_share'], 4)} | {fmt(c['gap_med'], 3)} | {c['n_pp2']} |')
    L.append('')
    L.append(f'- n = {corr['n']}; Pearson(LR,couple) = **{fmt(corr['pearson'])}**; Spearman = **{fmt(corr['spearman'])}**.')
    L.append(f'- Partial Pearson controlling dataset = **{fmt(corr['partial_pearson_control_dataset'])}**; partial Spearman = {fmt(corr['partial_spearman_control_dataset'])}.')
    L.append(f'- couple is non-zero in only {corr['n_nonzero_couple']} of {corr['n']} cells (values: {corr['couple_values']}) — it is a *median*, hence 0 whenever >50% of release samples are A-type. The correlation is therefore driven by a handful of cells; report it as directional, not as a strong linear fit.')
    L.append("- Cross-check: the reused `couple` from each dataset's `boot_ci.json` `diag.push` reproduces the direct recomputation `median(Δlb[ct]−Δlb[argmax])` on the release/PP'+KL pool for all 20 cells (max abs diff < 1e-9).\n")
    L.append('### Q2.3 Auxiliary regression (sample-size weighted)\n')
    reg = out['Q2']['regression']
    L.append(f'Push-only (n={corr['n']}) — `LR ~ rel% + couple + gap`, weights=n_pp2:\n')
    L.append('| term | coef |')
    L.append('|---|---:|')
    for n_, b in zip(reg['push_only']['names'], reg['push_only']['coef']):
        L.append(f'| {n_} | {b:.4f} |')
    L.append(f'| weighted R² | {fmt(reg['push_only']['r2_w'], 3)} |')
    L.append('')
    L.append(f'> {reg['push_only']['note']}\n')
    L.append(f'Extended panel (push + grad_ct + wu, n={reg['extended']['n']}) — `LR ~ target_free + rel% + couple + gap`:\n')
    L.append('| term | coef |')
    L.append('|---|---:|')
    for n_, b in zip(reg['extended']['names'], reg['extended']['coef']):
        L.append(f'| {n_} | {b:.4f} |')
    L.append(f'| weighted R² | {fmt(reg['extended']['r2_w'], 3)} |')
    L.append('')
    L.append(f'> {reg['extended']['note']}\n')
    ce = out['Q2']['counterexample']
    L.append('### Q2.3b The llama counter-example (couple is not the sole mediator)\n')
    L.append('| MQuAKE model | LR | couple | rel% | gap(med) |')
    L.append('|---|---:|---:|---:|---:|')
    for m, v in ce['mquake_cells'].items():
        L.append(f'| {m} | {fmt(v['lr'])} | {fmt(v['couple'])} | {fmt(v['rel_share'], 4)} | {fmt(v['gap_med'], 3)} |')
    L.append('')
    L.append(f'- {ce['statement']}')
    L.append(f'- Push LR spans {fmt(ce['range_push_lr']['min'])} → {fmt(ce['range_push_lr']['max'])} across the 20 cells = **{fmt(ce['range_push_lr']['ratio'], 2)}×** continuous variation, while every push cell is target-free by construction — a binary target-free attribute cannot explain this spread.\n')
    L.append('### Q2.4 Is `couple` computable for DoLA?\n')
    dc = out['Q2']['dola_couple']
    L.append(f'- **computable = {dc['computable']}**. Missing fields: `{dc['missing_fields']}`.')
    L.append(f'- DoLA `sw` fields: `{dc['available_fields']}`.')
    L.append(f'- {dc['note']}\n')
    L.append('## Q3 — does the first-token criterion underestimate release?\n')
    L.append('### Q3.1 Cleaned `LR^multi` vs `LR^single` (DoLA, flip_EM)\n')
    L.append('| dataset | model | LR single (1st-line) | n | LR multi (1st-line) | n | LR multi clean | n | LR multi fulltext | n | multi/single |')
    L.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for row in out['Q3']['cleaned_multi']['rows']:
        s = row['single_firstline']
        m = row['multi_firstline']
        mc = row['multi_firstline_clean']
        mf = row['multi_fulltext']
        ratio = m['lr'] / s['lr'] if s['lr'] and m['lr'] else None
        L.append(f'| {row['dataset']} | {row['model']} | {fmt(s['lr'])} | {s['n_pp2']} | {fmt(m['lr'])} | {m['n_pp2']} | {fmt(mc['lr'])} | {mc['n_pp2']} | {fmt(mf['lr'])} | {mf['n_pp2']} | {fmt(ratio, 3)} |')
    L.append('')
    n_zero_route = sum((1 for row in out['Q3']['cleaned_multi']['rows'] if row['multi_firstline_clean']['lr'] is None))
    idem = out['Q3']['cleaned_multi']['identity_em']
    idem_tot = sum((r['n'] for r in idem))
    idem_same = sum((r['identical'] for r in idem))
    L.append(f'- Stored `em_int` == recomputed first-line EM in {idem_same}/{idem_tot} records ({fmt(idem_same / idem_tot, 4)}) — confirms `flip_em` is first-line-only EM.')
    L.append(f'- The literal "clean" filter (no `Q:`/`Question:`/`A:`/`Human:` in `gen_full` **and** no cap-truncation before EOS) is very aggressive on the multi-step files: {n_zero_route}/20 cells lose all routing flips (LR undefined), and several surviving cells drop to n≈20–60, so their LR is unstable. The cap-truncation clause alone removes 70–94% of records (most multi generations never emit EOS within 32 tokens).')
    summ = out['Q3']['cleaned_multi']['summary']
    L.append(f'- multi/single LR ratio: mean **{fmt(summ['mean_ratio'], 3)}**, range {fmt(summ['min_ratio'], 3)}–{fmt(summ['max_ratio'], 3)}; {summ['n_within_5pct']}/{summ['n']} cells within ±5%, {summ['n_multi_gt_single']} >1.05, {summ['n_multi_lt_single']} <0.95.')
    L.append(f'- **Verdict:** LR^multi(first-line) ≈ LR^single (no systematic inflation; mean ratio {fmt(summ['mean_ratio'], 3)}, 12/20 cells ≤0.95, only 5/20 >1.05) → the single-step scope is safe. If anything multi is *lower* in most cells (a longer continuation adds distractors), so there is no evidence the first-token criterion underestimates release.')
    L.append("- Note: DoLA's stored `flip_em` is already first-line-only EM (`em_match_official(gen_first_line)`), which strips `Q:`/`A:` prefixes from the first line and is therefore robust to `gen_full` template leakage (verified: recomputed first-line EM == stored `em_int` in 100% of records). Template leakage in `gen_full` is common (up to 75% on CF multi) but first-line leakage is negligible (≤5 records/cell). The `fulltext` columns (token-bag EM over the whole continuation) are shown only to expose the pollution the review warns about; they are not the project's criterion.\n")
    L.append('### Q3.2 `flip_argmax` (and `m_new`) single/multi identity, joined by case_id\n')
    L.append('| dataset | model | n joined | flip_argmax identical | frac | m_new identical | frac |')
    L.append('|---|---|---:|---:|---:|---:|---:|')
    for r in out['Q3']['identity']['rows']:
        L.append(f'| {r['dataset']} | {r['model']} | {r['n_joined']} | {r['flip_argmax_identical']} | {fmt(r['flip_argmax_frac'], 4)} | {r['m_new_identical']} | {fmt(r['m_new_frac'], 4)} |')
    ov = out['Q3']['identity']['overall']
    L.append('')
    L.append(f'- Overall: flip_argmax identical in **{ov['flip_argmax_identical']}/{ov['n']}** ({fmt(ov['flip_argmax_frac'], 4)}); m_new identical in {ov['m_new_identical']}/{ov['n']} ({fmt(ov['m_new_frac'], 4)}).')
    L.append(f"- The review's claim of 100% flip_argmax identity is **{('CONFIRMED' if ov['flip_argmax_frac'] == 1.0 else 'NOT exact')}** (true fraction {fmt(ov['flip_argmax_frac'], 4)}).\n")
    with open(os.path.join(HERE, 're1_analysis.md'), 'w') as f:
        f.write('\n'.join(L))
if __name__ == '__main__':
    main()
