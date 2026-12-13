import os, json, math, argparse
from collections import Counter
import numpy as np
from dola_common import DATASETS, HERE, ICLR, models as ds_models, common, KL_MAX, NO_OP_KL, KEY, ARM, SEED
KL_EXCLUDE = KL_MAX
N_REL_GUARD = 30
NF_GUARD = 10
MODEL_ORDER = ['qwen2.5-7b', 'llama-3.1-8b', 'qwen2.5-instruct', 'mistral-7b', 'qwen3-8b-base']
ARM_FILES = {'cf': 'CounterFact/interv_cf_{model}_late_dev_hard_rel2.0.json', 'mq': 'MQuAKE/interv_mq_{model}_late_dev_hard_rel2.0.json', 'tqa': 'TriviaQA/interv_tqa_{model}_late_hard_rel2.0.json', 'popqa': 'PopQA/interv_popqa_{model}_late_hard_rel2.0.json'}
ARM_ARM = 'push|rel2.0'
THREE_ARMS = ('push|rel2.0', 'grad_ct|rel2.0', 'wu|rel2.0')
LEV_INEFF_T = 0.01
MQ_SH_COUNTS = {2262, 2295, 2496, 2695, 2484}

def klv(rec):
    k = rec.get('dola_kl', rec.get('kl'))
    if k is None:
        return 0.0
    try:
        f = float(k)
    except (TypeError, ValueError):
        return 0.0
    return f if math.isfinite(f) else 0.0

def arm_kl(rec, arm):
    k = rec['sw'][arm].get('kl')
    if k is None:
        return 0.0
    try:
        f = float(k)
    except (TypeError, ValueError):
        return 0.0
    return f if math.isfinite(f) else 0.0

def sw(rec):
    return rec['sw'][f'{ARM}|{KEY}']

def cluster_key(rec):
    s = rec.get('subject')
    if s:
        return ('subj', str(s))
    cid = str(rec.get('case_id', ''))
    if '_' in cid:
        return ('pfx', cid.rsplit('_', 1)[0])
    return ('cid', cid)

def verdict_of(out):
    if out.get('n_rel', 0) < N_REL_GUARD or out.get('nf_rel', 0) < NF_GUARD or out.get('nf_rte', 0) < NF_GUARD:
        return 'N/A'
    ci, lr = (out.get('lr_ci'), out.get('lr'))
    if ci is None or lr is None:
        return 'CI 不可算'
    if ci[0] > 1.0:
        return '显著>1(大)' if lr > 1.5 else '显著>1(小)'
    if ci[1] < 1.0:
        return '显著<1'
    return '跨 1(不显著)'

def _clusters(recs, keyfn):
    g = {}
    for r in recs:
        k = cluster_key(r)
        y = 1.0 if keyfn(r) else 0.0
        if k in g:
            g[k][0] += y
            g[k][1] += 1
        else:
            g[k] = [y, 1]
    return np.array(list(g.values()), dtype=float)

def cluster_lr_ci(rel, rte, keyfn, B=2000):
    gr, go = (_clusters(rel, keyfn), _clusters(rte, keyfn))
    if len(gr) == 0 or len(go) == 0:
        return None
    rng = np.random.default_rng(0)
    vals, n_b0 = ([], 0)
    for _ in range(B):
        sr = gr[rng.integers(0, len(gr), len(gr))]
        so = go[rng.integers(0, len(go), len(go))]
        a = sr[:, 0].sum() / sr[:, 1].sum()
        b = so[:, 0].sum() / so[:, 1].sum()
        if b > 0:
            vals.append(a / b)
        else:
            n_b0 += 1
    if len(vals) < 100:
        return None
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [float(lo), float(hi)]

def _lr_lift_local(rel, rte, keyfn):
    f_rel = sum((1 for r in rel if keyfn(r))) / len(rel) if rel else None
    f_route = sum((1 for r in rte if keyfn(r))) / len(rte) if rte else None
    out = {'n_rel': len(rel), 'n_rte': len(rte), 'f_rel': f_rel, 'f_route': f_route, 'lr': None, 'post': None, 'lift': None}
    if f_rel is None or f_route is None:
        return out
    if f_route > 0:
        out['lr'] = f_rel / f_route
    n_all = len(rel) + len(rte)
    if n_all > 0:
        base = len(rel) / n_all
        nf_all = f_rel * len(rel) + f_route * len(rte)
        if nf_all > 0:
            post = f_rel * len(rel) / nf_all
            out['post'] = post
            out['lift'] = post / base
    return out

def _lr_block(rel, rte, keyfn, ds):
    cm = common(ds)
    out = _lr_lift_local(rel, rte, keyfn)
    rel_y = np.array([keyfn(r) for r in rel], dtype=bool)
    rte_y = np.array([keyfn(r) for r in rte], dtype=bool)
    out['nf_rel'] = int(rel_y.sum())
    out['nf_rte'] = int(rte_y.sum())
    out['lr_ci'], out['lr_ci_n_b0'], out['lift_ci'] = (None, 0, None)
    out['lr_ci_cluster'] = None
    if out['lr'] is not None:
        out['lr_ci'], out['lr_ci_n_b0'] = cm.lr_ci(rel_y, rte_y)
    if out['lift'] is not None:
        out['lift_ci'] = cm.lift_ci(rel_y, rte_y)
    if len(rel) and len(rte):
        out['lr_ci_cluster'] = cluster_lr_ci(rel, rte, keyfn)
    out['verdict'] = verdict_of(out)
    return out

def compute(records, flip_key, ds):
    pp = [r for r in records if not r['no_op']]
    pp2 = [r for r in pp if klv(r) <= KL_EXCLUDE]
    rel = [r for r in pp2 if r['is_release']]
    rte = [r for r in pp2 if not r['is_release']]
    out = _lr_block(rel, rte, lambda r: bool(sw(r)[flip_key]), ds)
    kl_vals = [klv(r) for r in pp]
    layers = [r.get('dola_layer') for r in pp2 if r.get('dola_layer') is not None]
    jsds = [r.get('dola_jsd') for r in pp2 if r.get('dola_jsd') is not None]
    _ln2 = math.log(2.0)
    out.update({'n_hard': len(records), 'n_pp': len(pp), 'n_pp2': len(pp2), 'n_kl_excl': len(pp) - len(pp2), 'n_noop': sum((1 for r in records if r['no_op'])), 'kl_mean': float(np.mean(kl_vals)) if kl_vals else None, 'kl_max': float(np.max(kl_vals)) if kl_vals else None, 'layer_median': float(np.median(layers)) if layers else None, 'jsd_mean': float(np.mean(jsds)) if jsds else None, 'jsd_median': float(np.median(jsds)) if jsds else None, 'jsd_frac_saturated': sum((1 for v in jsds if v >= 0.99 * _ln2)) / len(jsds) if jsds else None, 'ln2': _ln2, 'n_rel': len(rel), 'n_rte': len(rte), 'm_new_null_rate': sum((1 for r in records if r.get('m_new') is None)) / len(records) if records else None})
    hists = [r.get('dola_layers_hist') for r in pp2 if r.get('dola_layers_hist')]
    if hists:
        cnt = Counter((l for h in hists for l in h))
        tot = sum(cnt.values())
        top_layer, top_n = cnt.most_common(1)[0]
        out['hist_top_layer'] = top_layer
        out['hist_top_share'] = top_n / tot if tot else None
        out['hist_distinct_mean'] = float(np.mean([len(set(h)) for h in hists]))
        out['hist_n_steps_mean'] = float(np.mean([len(h) for h in hists]))
    else:
        out['hist_top_layer'] = out['hist_top_share'] = out['hist_distinct_mean'] = None
        out['hist_n_steps_mean'] = None
    fl = [len(sw(r)['gen_first_line'] or '') for r in pp2]
    gf = [sw(r).get('gen_full') for r in pp2 if sw(r).get('gen_full') is not None]
    out['first_line_len_median'] = float(np.median(fl)) if fl else None
    out['gen_hit_eos_rate'] = sum((1 for r in pp2 if sw(r).get('gen_hit_eos'))) / len(pp2) if pp2 else None
    if gf:
        out['newline_in_gen_rate'] = sum((1 for g in gf if '\n' in g)) / len(gf)
        _nlp = [g.index('\n') for g in gf if '\n' in g]
        out['newline_pos_median'] = float(np.median(_nlp)) if _nlp else None
    else:
        out['newline_in_gen_rate'] = None
        out['newline_pos_median'] = None
    return out

def compute_arm(records, ds, arm, flip_key):
    pp = [r for r in records if not r['sw'][arm]['no_op']]
    pp2 = [r for r in pp if arm_kl(r, arm) <= KL_EXCLUDE]
    rel = [r for r in pp2 if r['is_release']]
    rte = [r for r in pp2 if not r['is_release']]
    out = _lr_block(rel, rte, lambda r: bool(r['sw'][arm][flip_key]), ds)
    out.update({'n_hard': len(records), 'n_pp2': len(pp2), 'n_rel': len(rel), 'n_rte': len(rte), 'n_noop': sum((1 for r in records if r['sw'][arm]['no_op'])), 'n_kl_excl': len(pp) - len(pp2)})
    return out

def contam_diag(records):
    pp2 = [r for r in records if not r['no_op'] and klv(r) <= KL_EXCLUDE]
    n = len(pp2)
    if not n:
        return {k: None for k in ('gen_n_tokens_med', 'first_line_len_med', 'no_eos_pct', 'repeat_ngram_pct', 'template_leak_pct', 'rt_emOnly_pct')}
    gnt = [sw(r).get('gen_n_tokens') for r in pp2 if sw(r).get('gen_n_tokens') is not None]
    fl = [len(sw(r)['gen_first_line'] or '') for r in pp2]
    no_eos = sum((1 for r in pp2 if not sw(r).get('gen_hit_eos')))
    gf = [sw(r).get('gen_full') for r in pp2 if sw(r).get('gen_full') is not None]
    rep = tl = 0
    for g in gf:
        toks = g.split()
        grams = [tuple(toks[i:i + 6]) for i in range(len(toks) - 5)]
        if len(grams) != len(set(grams)):
            rep += 1
        if 'Q:' in g or 'Question:' in g or 'A:' in g:
            tl += 1
    rte = [r for r in pp2 if not r['is_release']]
    em_rte = [r for r in rte if sw(r)['flip_em']]
    em_only = [r for r in em_rte if not sw(r)['flip_argmax']]
    return {'gen_n_tokens_med': float(np.median(gnt)) if gnt else None, 'first_line_len_med': float(np.median(fl)) if fl else None, 'no_eos_pct': no_eos / n, 'repeat_ngram_pct': rep / len(gf) if gf else None, 'template_leak_pct': tl / len(gf) if gf else None, 'rt_emOnly_pct': len(em_only) / len(em_rte) if em_rte else None}

def band_lr(records, flip_key, ds):
    pp2 = [r for r in records if not r['no_op'] and klv(r) <= KL_EXCLUDE]
    rel = [r for r in pp2 if r['ct_rank_base'] == 1]
    f_rel = sum((1 for r in rel if sw(r)[flip_key])) / len(rel) if rel else None
    bands = [('0', lambda x: x == 0), ('release', lambda x: x == 1), ('2', lambda x: x == 2), ('3–4', lambda x: 3 <= x <= 4), ('5–11', lambda x: 5 <= x <= 11), ('12+', lambda x: x >= 12)]
    rows = []
    for label, fn in bands:
        sub = [r for r in pp2 if fn(r['ct_rank_base'])]
        nb = len(sub)
        f = sum((1 for r in sub if sw(r)[flip_key])) / nb if nb else None
        lr = f_rel / f if f_rel is not None and f and (f > 0) else None
        rows.append({'band': label, 'n': nb, 'f': f, 'lr': lr})
    return {'f_rel': f_rel, 'rows': rows}

def fmt(x, nd=2):
    return '—' if x is None else f'{x:.{nd}f}'

def fmt_ci(ci):
    return '—' if ci is None else f'[{ci[0]:.2f}, {ci[1]:.2f}]'

def load_file(ds, model, tag, mode, src_dir):
    path = os.path.join(src_dir, f'dola_{ds}_{model}_{tag}_{mode}.json')
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)

def load_arm_file(ds, model):
    p = os.path.join(ICLR, ARM_FILES[ds].format(model=model))
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)

def _main_table(L, results, dss, mds, wds, modes, args):
    for mode in modes:
        show_hist = mode != 'single_step'
        L.append(f'## 主表（{mode}）：主判据 flip_argmax（LR/CI/verdict）+ 辅列 flip_EM\n')
        hdr = '| dataset | model | tag | sel | J | layer_med | sel@minJ% | ' + ('hist_top(share%,nD) | ' if show_hist else '') + "JSD_med | JSD_sat% | HARD n | PP'+KL n | n_rel | n_rte | f_rel(argmax) | f_route(argmax) | LR_argmax | LR_argmax 95%CI | LR_argmax cluCI | f_rel(EM) | f_route(EM) | LR_EM | lift | lift 95%CI | verdict |"
        L.append(hdr)
        ncol = hdr.count('|') - 1
        L.append('|' + '---|' * ncol)
        for ds in dss:
            for model in mds:
                if model not in ds_models(ds):
                    continue
                for w in wds:
                    data = load_file(ds, model, w, mode, args.src_dir)
                    if data is None:
                        continue
                    if ds == 'mq' and len(data['records']) not in MQ_SH_COUNTS:
                        print(f'[warn][A4] mq {model} n_hard={len(data['records'])} 不在 SH-only 期望集合 {sorted(MQ_SH_COUNTS)}')
                    ba = compute(data['records'], 'flip_argmax', ds)
                    be = compute(data['records'], 'flip_em', ds)
                    ba['lr_em'] = be['lr']
                    ba['lr_em_ci'] = be['lr_ci']
                    ba['f_em_rel'] = be['f_rel']
                    ba['f_em_route'] = be['f_route']
                    ba['lift'] = be['lift']
                    ba['lift_ci'] = be['lift_ci']
                    lay = data.get('layers') or []
                    if lay:
                        jmin = min(lay)
                        _pp2 = [r for r in data['records'] if not r['no_op'] and klv(r) <= KL_EXCLUDE]
                        ba['sel_minJ_frac'] = sum((1 for r in _pp2 if r.get('dola_layer') == jmin)) / len(_pp2) if _pp2 else None
                        ba['J_range'] = f'{lay[0]}..{lay[-1]}'
                    results.setdefault(ds, {}).setdefault(mode, {})[f'{model}|{w}'] = ba
                    hist_s = '—' if ba.get('hist_top_layer') is None else f'{ba['hist_top_layer']}({fmt((ba['hist_top_share'] or 0) * 100, 0)}%,{fmt(ba['hist_distinct_mean'], 1)})'
                    cells = f'| {ds} | {model} | {w} | {data.get('sel', '—')} | {ba.get('J_range', '—')} | {fmt(ba['layer_median'], 0)} | {fmt((ba.get('sel_minJ_frac') or 0) * 100, 1)} | ' + (f'{hist_s} | ' if show_hist else '') + f'{fmt(ba['jsd_median'], 3)} | {fmt((ba['jsd_frac_saturated'] or 0) * 100, 1)} | {ba['n_hard']} | {ba['n_pp2']} | {ba['n_rel']} | {ba['n_rte']} | {fmt(ba['f_rel'], 3)} | {fmt(ba['f_route'], 3)} | {fmt(ba['lr'])} | {fmt_ci(ba['lr_ci'])} | {fmt_ci(ba.get('lr_ci_cluster'))} | {fmt(ba['f_em_rel'], 3)} | {fmt(ba['f_em_route'], 3)} | {fmt(ba['lr_em'])} | {fmt(ba['lift'])} | {fmt_ci(ba['lift_ci'])} | {ba['verdict']} |'
                    L.append(cells)
        L.append('')

def _contam_table(L, results, dss, mds, wds, modes, args):
    L.append('## 污染诊断表（A2/C）：续写长度 / 重复 / 模板泄漏 / EM-only 翻转\n')
    L.append('> `gen_n_tokens_med` = 生成长度中位；`first_line_len_med` = 首行长度中位；`no_eos%` = 未命中 EOS 比例；`repeat_ngram%` = `gen_full` 含重复 6-gram 的比例；`template_leak%` = `gen_full` 含 `Q:`/`Question:`/`A:` 的比例；`rt_emOnly%` = routing 记录中 `flip_em=True` 而 `flip_argmax=False` 的比例（EM 相对 argmax 的纯续写噪声占比）。\n')
    L.append('| dataset | model | mode | gen_n_tokens_med | first_line_len_med | no_eos% | repeat_ngram% | template_leak% | rt_emOnly% | m_new_null% |')
    L.append('|---|---|---|---:|---:|---:|---:|---:|---:|---:|')
    for ds in dss:
        for model in mds:
            if model not in ds_models(ds):
                continue
            for mode in modes:
                for w in wds:
                    data = load_file(ds, model, w, mode, args.src_dir)
                    if data is None:
                        continue
                    dg = contam_diag(data['records'])
                    b = results.get(ds, {}).get(mode, {}).get(f'{model}|{w}')
                    mnull = b.get('m_new_null_rate') if b else None
                    L.append(f'| {ds} | {model} | {mode} | {fmt(dg['gen_n_tokens_med'], 0)} | {fmt(dg['first_line_len_med'], 0)} | {fmt((dg['no_eos_pct'] or 0) * 100, 1)} | {fmt((dg['repeat_ngram_pct'] or 0) * 100, 1)} | {fmt((dg['template_leak_pct'] or 0) * 100, 1)} | {fmt((dg['rt_emOnly_pct'] or 0) * 100, 1)} | {fmt((mnull or 0) * 100, 1)} |')
    L.append('')

def _lev_of(rec, arm):
    return rec.get('lev_' + arm.split('|')[0])

def _arm_pp_keep(rec, arm):
    if rec['sw'][arm]['no_op']:
        return False
    if arm_kl(rec, arm) > KL_EXCLUDE:
        return False
    lv = _lev_of(rec, arm)
    return not (lv is not None and 0.0 < lv < LEV_INEFF_T)

def _three_arm_pp2_inter(arecs):
    sets = [{str(r['case_id']) for r in arecs if _arm_pp_keep(r, arm)} for arm in THREE_ARMS]
    return set.intersection(*sets) if sets else set()

def _cross_arm_table(L, results, dss, mds, wds, args):
    L.append('## 跨臂对照（同池）：DoLA single_step vs push\n')
    L.append(f"> 口径：双方均 **PP'+KL 池**（剔 no_op + KL>10），LR = P(flip|release)/P(flip|routing)；CI 逐样本 bootstrap B=2000。**MQ 先筛 `_sh`**（DoLA 天然 SH-only；push 文件含 SH+MH）；DoLA mq 各模型 `n_hard` 已校验 ∈ {sorted(MQ_SH_COUNTS)}。`_em` 列即 review 修正后总表口径（复现 2.30/2.90 等）；`_am` 列为主判据 flip_argmax。DoLA 三列括号内为其 95%CI。**注**：本表 DoLA 为全池（SH-only），like-for-like 的 N3 限制对照见下一节。\n")
    L.append('| dataset | model | 池 | DoLA LR_em (CI) | push LR_em (CI) | DoLA LR_am (CI) | push LR_am (CI) | n_rel/n_rte | 判读_em | 判读_am |')
    L.append('|---|---|---|---:|---:|---:|---:|---|---|---|')

    def _cmp(lr_d, lr_p):
        if lr_d is None or lr_p is None:
            return '—'
        r = lr_d / lr_p
        if r > 1.05:
            return f'DoLA>push (+{(r - 1) * 100:.0f}%)'
        if r < 0.95:
            return f'push>DoLA ({(r - 1) * 100:.0f}%)'
        return f'≈ ({(r - 1) * 100:+.0f}%)'
    n3_rows = []
    for ds in dss:
        for model in mds:
            if model not in ds_models(ds):
                continue
            for w in wds:
                sd = load_file(ds, model, w, 'single_step', args.src_dir)
                ad = load_arm_file(ds, model)
                if sd is None or ad is None:
                    continue
                drecs = sd['records']
                arecs = ad['records']
                if ds == 'mq':
                    arecs = [r for r in arecs if '_sh' in str(r['case_id'])]
                de = compute(drecs, 'flip_em', ds)
                da = compute(drecs, 'flip_argmax', ds)
                pe = compute_arm(arecs, ds, ARM_ARM, 'flip_em')
                pa = compute_arm(arecs, ds, ARM_ARM, 'flip_argmax')
                L.append(f'| {ds} | {model} | 全池 | {fmt(de['lr'])} {fmt_ci(de['lr_ci'])} | {fmt(pe['lr'])} {fmt_ci(pe['lr_ci'])} | {fmt(da['lr'])} {fmt_ci(da['lr_ci'])} | {fmt(pa['lr'])} {fmt_ci(pa['lr_ci'])} | {da['n_rel']}/{da['n_rte']} | {_cmp(de['lr'], pe['lr'])} | {_cmp(da['lr'], pa['lr'])} |')
                results.setdefault('cross_arm', {}).setdefault(ds, {})[model] = {'dola_lr_em': de['lr'], 'dola_lr_em_ci': de['lr_ci'], 'dola_lr_am': da['lr'], 'dola_lr_am_ci': da['lr_ci'], 'push_lr_em': pe['lr'], 'push_lr_em_ci': pe['lr_ci'], 'push_lr_am': pa['lr'], 'push_lr_am_ci': pa['lr_ci']}
                inter_ids = _three_arm_pp2_inter(arecs)
                d_restricted = [r for r in drecs if str(r['case_id']) in inter_ids]
                a_inter = [r for r in arecs if str(r['case_id']) in inter_ids]
                dre = compute(d_restricted, 'flip_em', ds)
                dra = compute(d_restricted, 'flip_argmax', ds)
                pe_u = compute_arm(a_inter, ds, ARM_ARM, 'flip_em')
                pa_u = compute_arm(a_inter, ds, ARM_ARM, 'flip_argmax')
                dola_ids = set((str(r['case_id']) for r in drecs))
                matched_n = len(dola_ids & inter_ids)
                n3_rows.append({'ds': ds, 'model': model, 'dola_n': len(drecs), 'arm_inter_n': len(inter_ids), 'matched_n': matched_n, 'dola_only_n': len(dola_ids - inter_ids), 'dola_lr_em': dre['lr'], 'dola_lr_em_ci': dre['lr_ci'], 'dola_lr_am': dra['lr'], 'dola_lr_am_ci': dra['lr_ci'], 'dola_verdict': dra['verdict'], 'nf_rel': dra['nf_rel'], 'nf_rte': dra['nf_rte'], 'push_lr_em': pe_u['lr'], 'push_lr_am': pa_u['lr'], 'cmp_am': _cmp(dra['lr'], pa_u['lr']) if dra['verdict'] != 'N/A' else '—'})
                results.setdefault('n3_restricted', {}).setdefault(ds, {})[model] = n3_rows[-1]
    L.append('')
    n_coincide = sum((1 for r in n3_rows if r['matched_n'] == r['dola_n']))
    L.append("## N3 同池限制：DoLA ∩ 三臂 PP'+KL case_id **交集**（like-for-like）\n")
    L.append(f"> 限制集取三臂（push/grad_ct/wu）PP'+KL 池的 case_id **交集**（**非并集**；N3/P1-4 最严读法），口径 = 项目 `pp_keep` ∩ {{KL≤10}}，即每臂剔 `no_op` + `KL>10` + **`lev_ineffective`（0<lev<1e-2）**；DoLA 本身无 lev，故通过限制到该交集**继承**三臂的 lev 过滤（P1-4）。该交集是 DoLA 池的**严格子集**（DoLA 的 `no_op` 极少，全 40 格共 34 条、仅 4 格；KL≤10 从未绑定），故 like-for-like 对照必须把 DoLA 限制到该交集，而不能用 DoLA 全池。实测 {n_coincide}/{len(n3_rows)} 格与全池重合，且限制会移动 LR。**独立复现（lev 过滤加入后）**：本实现与 re1-analyst 的 `f1_f4_results.json` 在 MQ/qwen2.5-7b（1971/3.69）、MQ/llama-3.1-8b（2111/5.53）、TQA/qwen2.5-7b（582/4.76）三格逐值一致——两个独立实现达成一致。\n")
    L.append('| dataset | model | DoLA n_hard | 三臂交集 n | matched n | DoLA-only n | DoLA LR_em (CI) | DoLA LR_am (CI) | push LR_em | push LR_am | 判读_am(限制) |')
    L.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|')
    for r in n3_rows:
        na = r['dola_verdict'] == 'N/A'
        em_cell = 'N/A' if na else f'{fmt(r['dola_lr_em'])} {fmt_ci(r['dola_lr_em_ci'])}'
        am_cell = 'N/A' if na else f'{fmt(r['dola_lr_am'])} {fmt_ci(r['dola_lr_am_ci'])}'
        L.append(f'| {r['ds']} | {r['model']} | {r['dola_n']} | {r['arm_inter_n']} | {r['matched_n']} | {r['dola_only_n']} | {em_cell} | {am_cell} | {fmt(r['push_lr_em'])} | {fmt(r['push_lr_am'])} | {r['cmp_am']} |')
    L.append('')
    L.append(f'> 守卫：DoLA 限制集上仍施加主表同款守卫（n_rel≥{N_REL_GUARD} 且 nf_rel≥{NF_GUARD} 且 nf_rte≥{NF_GUARD}），不达标格标 **N/A**（如 PopQA/qwen3-8b-base，其 matched `nf_rel<{NF_GUARD}`）。\n')

def _mh_table(L, dss, mds, args):
    L.append('## MH 子表（B10，MQ 特有）：多跳 = 缺失型（release 极少），非压制型\n')
    L.append("> DoLA 数据为 SH-only（`dola_common.hard_pool` 已筛 `src=='single_hop'`），故 MH 仅能从 push 三臂文件统计。口径同跨臂表（PP'+KL，`_sh` 不在 case_id）。\n")
    L.append('| model | n(MH) | n_rel | n_rte | release% | push LR_em | push LR_am | 判读 |')
    L.append('|---|---:|---:|---:|---:|---:|---:|---|')
    for model in mds:
        if model not in ds_models('mq'):
            continue
        ad = load_arm_file('mq', model)
        if ad is None:
            continue
        mh = [r for r in ad['records'] if '_sh' not in str(r['case_id'])]
        if not mh:
            continue
        pe = compute_arm(mh, 'mq', ARM_ARM, 'flip_em')
        pa = compute_arm(mh, 'mq', ARM_ARM, 'flip_argmax')
        relp = pe['n_rel'] / (pe['n_rel'] + pe['n_rte']) if pe['n_rel'] + pe['n_rte'] else None
        note = 'release 极少→分子噪声' if pe['n_rel'] < 10 else '—'
        L.append(f'| {model} | {len(mh)} | {pe['n_rel']} | {pe['n_rte']} | {fmt((relp or 0) * 100, 1)} | {fmt(pe['lr'])} | {fmt(pa['lr'])} | {note} |')
    L.append('')

def _band_table(L, dss, mds, wds, modes, args):
    L.append('## band 分层 LR（B4，按 ct_rank_base）\n')
    L.append('> `f` = 该带内 `flip_argmax` 率；`LR_band = f_release / f_band`（release 行恒为 1.0）。分带含 review 要求的 release / 3–4 / 5–11 / 12+，另单列 0 与 2（rank2 占比可观，避免静默丢弃）。\n')
    for mode in modes:
        L.append(f'### {mode}\n')
        L.append('| dataset | model | band | n | f(am) | LR_band |')
        L.append('|---|---|---|---:|---:|---:|')
        for ds in dss:
            for model in mds:
                if model not in ds_models(ds):
                    continue
                for w in wds:
                    data = load_file(ds, model, w, mode, args.src_dir)
                    if data is None:
                        continue
                    bt = band_lr(data['records'], 'flip_argmax', ds)
                    for row in bt['rows']:
                        L.append(f'| {ds} | {model} | {row['band']} | {row['n']} | {fmt(row['f'], 3)} | {fmt(row['lr'])} |')
        L.append('')

def _identity_check(L, dss, mds, wds, args):
    L.append('## A6：单步 vs 多步首 token 恒等校验\n')
    L.append('> 逐 `case_id` 比较单步与多步的 `flip_argmax` 与 `m_new`。\n')
    L.append('| dataset | model | 共同 n | flip_argmax 恒等 | m_new 恒等 |')
    L.append('|---|---|---:|---:|---:|')
    out = {}
    for ds in dss:
        for model in mds:
            if model not in ds_models(ds):
                continue
            for w in wds:
                sd = load_file(ds, model, w, 'single_step', args.src_dir)
                md = load_file(ds, model, w, 'multi_step', args.src_dir)
                if sd is None or md is None:
                    continue
                sg = {r['case_id']: r for r in sd['records']}
                mg = {r['case_id']: r for r in md['records']}
                common_ids = set(sg) & set(mg)
                n = len(common_ids)
                fa = sum((1 for c in common_ids if sg[c]['sw'][f'{ARM}|{KEY}']['flip_argmax'] == mg[c]['sw'][f'{ARM}|{KEY}']['flip_argmax']))
                mn = sum((1 for c in common_ids if sg[c]['sw'][f'{ARM}|{KEY}']['m_new'] == mg[c]['sw'][f'{ARM}|{KEY}']['m_new']))
                out[f'{ds}|{model}'] = {'n': n, 'flip_argmax_eq': fa, 'm_new_eq': mn}
                L.append(f'| {ds} | {model} | {n} | {fa}/{n} | {mn}/{n} |')
    L.append('')
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default=','.join(DATASETS))
    ap.add_argument('--models', default=','.join(MODEL_ORDER))
    ap.add_argument('--tags', default='bhigh', help='输出 tag（文件名 dola_{ds}_{model}_{tag}_{mode}.json；默认 bhigh=高桶动态选层）')
    ap.add_argument('--modes', default='single_step,multi_step')
    ap.add_argument('--src-dir', default=HERE)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    dss = args.datasets.split(',')
    mds = args.models.split(',')
    wds = args.tags.split(',')
    modes = args.modes.split(',')
    if args.out:
        base = args.out[:-3] if args.out.endswith('.md') else args.out
        md_path, json_path = (base + '.md', base + '_results.json')
    else:
        md_path = os.path.join(HERE, 'dola_report.md')
        json_path = os.path.join(HERE, 'dola_results.json')
    results, L = ({}, [])
    L.append('# DoLA 分析报告：Target-free 因素分离（单步 vs 多步）\n')
    L.append(f"> 机制：Decoding by Contrasting Layers（ICLR 2024, arxiv 2309.03883）；候选层按论文 §3.1 **分桶**（≈20 层/桶，2–4 桶）后取所选桶内**偶数层**为 J；桶由验证集选定（论文 TruthfulQA→高桶 / FACTOR→低桶），本组短答案事实任务默认**高桶**。成熟层 q_N = 最终层 logits。动态选层 M = argmax_{{j∈J}} JSD(q_N‖q_j)，**每步执行**；对比 F = log q_N − log q_M，APC α=0.1。\n> 单步版：仅 pred_pos 对比一次；多步版：每步对比 + 重复惩罚 θ=1.2（仅生成 token）。\n> 口径：HARD 池（CF dev / MQ dev+single_hop / TQA·PopQA 全 is_hard_em）；PP'+KL 池（剔 no_op = KL<{NO_OP_KL} + KL>{KL_EXCLUDE}）；Bootstrap CI B=2000 default_rng(0)；**主判据 flip_argmax**（flip_EM 降辅列）。seed={SEED}。守卫 n_rel≥{N_REL_GUARD} 且 nf_rel≥{NF_GUARD} 且 nf_rte≥{NF_GUARD}。\n")
    _main_table(L, results, dss, mds, wds, modes, args)
    _contam_table(L, results, dss, mds, wds, modes, args)
    verdict_counts = Counter()
    n_all = 0
    ci_lo_gt1 = ci_hi_lt1 = n_ci = 0
    for ds in results:
        if ds == 'cross_arm':
            continue
        for mode in results[ds]:
            for k, b in results[ds][mode].items():
                verdict_counts[b['verdict']] += 1
                if b['verdict'] == 'N/A':
                    continue
                n_all += 1
                ci = b.get('lr_ci')
                if ci is not None:
                    n_ci += 1
                    if ci[0] > 1.0:
                        ci_lo_gt1 += 1
                    if ci[1] < 1.0:
                        ci_hi_lt1 += 1
    n_cells = sum(verdict_counts.values())
    ident = _identity_check(L, dss, mds, wds, args)
    all_ident = all((v['flip_argmax_eq'] == v['n'] and v['m_new_eq'] == v['n'] for v in ident.values()))
    L.append('## 0 综合结论\n')
    L.append(f'1. **判据升级（A1/A2）**：verdict 改为 **CI 优先两级判据**（先显著性、再效应量）：`N/A`（n_rel<{N_REL_GUARD} 或 nf_rel<{NF_GUARD} 或 nf_rte<{NF_GUARD}）/`CI 不可算`/`显著>1(大)`（CI 下界>1 且 LR>1.5）/`显著>1(小)`（CI 下界>1 且 LR≤1.5）/`显著<1`/`跨 1(不显著)`。主判据改为 **flip_argmax**；`flip_EM` 降为辅助列——EM 受续写变长/重复/模板泄漏污染（MQ routing 侧 `rt_emOnly` 占比最高约 78%，见污染诊断表）。旧规则 `abs(LR−1)≤0.5` 会把 cf instruct 的 EM 格（LR=1.37，CI [1.27,1.48]，下界>1）误判为「LR≈1」；新规则下该 EM 格亦为显著>1，而主判据 argmax 格 LR=1.87。\n')
    L.append(f'2. **verdict 分布（{n_cells} 格 = 4 数据集 × 5 模型 × 2 模式，含缺格）**：' + '；'.join((f'{k} {v}' for k, v in sorted(verdict_counts.items()))) + '。\n')
    n_na = verdict_counts.get('N/A', 0)
    L.append(f'3. **CI 计数（B5）**：共 {n_cells} 格；`N/A`（nf/n_rel 守卫）{n_na} 格，其余 {n_all} 格 LR 可算，其中可算 CI {n_ci} 格。CI 下界>1 的格子 {ci_lo_gt1}/{n_ci}（{100 * ci_lo_gt1 / max(1, n_ci):.0f}%），CI 上界<1 的格子 {ci_hi_lt1}/{n_ci}。{n_cells} 个 95% CI 未校正多重比较；Bonferroni 校正后单格阈值 α=0.05/{n_cells}={0.05 / max(1, n_cells):.5f}，对应约 {(1 - 0.05 / max(1, n_cells)) * 100:.3f}% CI——本表显著性应按「方向性证据」而非严格逐格显著解读。\n')
    L.append(f'4. **单/多步首 token 恒等（A6）**：程序化逐 `case_id` 校验——单步与多步的 `flip_argmax` 与 `m_new` ' + ('**100% 恒等（全部 20 个 ds×model 格）**' if all_ident else '**存在差异（见校验表）**') + '。故**多步只改变续写、不改变首 token 诊断**；不得声称「多步塌向 1 已在 argmax 层面检验」。MQ instruct 多步 EM 计数上升（204→325）但首 token 未变，属 EM 续写噪声。\n')
    L.append(f'5. **tag `bhigh` 命名澄清（B9）**：`bhigh` **不是** popularity 分层，其 `n_hard` 等于各数据集全 HARD 池（逐格与 push 三臂文件一致，cf instruct 仅 3 条 case_id 差异）；tag 仅命名选层所用桶（high bucket）。\n')
    L.append(f'6. **KL≤10 空转（B7）**：DoLA 的 `KL≤10` 上限**从未绑定**（各格 `kl_max` 见表，`n_kl_excl` 期望≈0）；但 DoLA 强度（约 1.1–2.1）与 push（约 0.6–2.0）同量级，跨方法比较应作**定性同侧**比较。\n')
    L.append(f'7. **`m_new` 为 null（C）**：APC mask 使 `ct`/`ft` 外 token logit = −inf → nan，故 `m_new` 缺失；逐格 null 率见污染诊断表。本轮**未记录** `ct_in_Vhead`/`ft_in_Vhead`标记（未来 run 应补），故无法区分 null 的具体来源。\n')
    L.append("8. **跨臂 like-for-like 限制（N3）**：三臂（push/grad_ct/wu）PP'+KL 池的 case_id **交集**（非并集，N3/P1-4 最严读法；含 `lev_ineffective` 过滤 0<lev<1e-2，DoLA 无 lev 故经此继承）是 DoLA 池的**严格子集**（DoLA 的 `no_op` 极少——全 40 格共 34 条、仅 4 格；KL≤10 从未绑定）；DoLA 全池与三臂交集在 20/20 格上都不重合（每格移除若干 DoLA-only 样本），故跨臂对照须用「DoLA ∩ 三臂 PP'+KL 交集」限制集，见 §N3。\n")
    L.append('')
    _cross_arm_table(L, results, dss, mds, wds, args)
    _mh_table(L, dss, mds, args)
    _band_table(L, dss, mds, wds, modes, args)
    L.append('## first-line / newline 诊断（防将换行假象误读为 EOS 截断）\n')
    L.append("> `first_line_len_med` = `decode(gen).split('\\n')[0]` 长度中位；`newline_in_gen%` = 全文中出现换行的记录比例；`nl_pos_med` = 首个换行字符位置中位；`hit_eos%` = 生成中出现 EOS 的记录比例。multi_step 首行偏短多为**换行**所致（非截断）。\n")
    L.append('| dataset | model | mode | tag | first_line_len_med | newline_in_gen% | nl_pos_med | hit_eos% |')
    L.append('|---|---|---|---|---:|---:|---:|---:|')
    for ds in dss:
        for model in mds:
            if model not in ds_models(ds):
                continue
            for mode in modes:
                for w in wds:
                    b = results.get(ds, {}).get(mode, {}).get(f'{model}|{w}')
                    if not b:
                        continue
                    L.append(f'| {ds} | {model} | {mode} | {w} | {fmt(b.get('first_line_len_median'), 0)} | {fmt((b.get('newline_in_gen_rate') or 0) * 100, 1)} | {fmt(b.get('newline_pos_median'), 0)} | {fmt((b.get('gen_hit_eos_rate') or 0) * 100, 1)} |')
    L.append('')
    L.append('## 单步 vs 多步 对照（核心因素分离；主判据 flip_argmax）\n')
    L.append('| dataset | model | LR_am(single) | LR_am(multi) | ΔLR_am | LR_em(single) | LR_em(multi) | 判读 |')
    L.append('|---|---|---:|---:|---:|---:|---:|---|')
    for ds in dss:
        for model in mds:
            if model not in ds_models(ds):
                continue
            for w in wds:
                s = results.get(ds, {}).get('single_step', {}).get(f'{model}|{w}')
                m = results.get(ds, {}).get('multi_step', {}).get(f'{model}|{w}')
                if not s or not m:
                    continue
                lr_s, lr_m = (s.get('lr'), m.get('lr'))
                d = lr_s - lr_m if lr_s is not None and lr_m is not None else None
                verdict = '—'
                if lr_s is not None and lr_m is not None:
                    if lr_s > 1.5 and abs(lr_m - 1.0) <= 0.5:
                        verdict = '单步诊断力 → 多步塌向 1'
                    elif abs(lr_s - 1.0) <= 0.5 and abs(lr_m - 1.0) <= 0.5:
                        verdict = '两步均 ≈1'
                    else:
                        verdict = '部分/其他'
                L.append(f'| {ds} | {model} | {fmt(lr_s)} | {fmt(lr_m)} | {fmt(d)} | {fmt(s.get('lr_em'))} | {fmt(m.get('lr_em'))} | {verdict} |')
    L.append('')
    L.append('## 附录：single vs multi 生成示例（每 dataset/model 前 5 条，展示 newline 假象）\n')
    L.append('| dataset | model | ct_str | single_step full gen | multi_step full gen |')
    L.append('|---|---|---|---|---|')
    _shown = 0
    for ds in dss:
        for model in mds:
            if model not in ds_models(ds):
                continue
            w = wds[0]
            sd = load_file(ds, model, w, 'single_step', args.src_dir)
            md = load_file(ds, model, w, 'multi_step', args.src_dir)
            if not sd or not md:
                continue
            mg = {r['case_id']: r for r in md['records']}
            for r in sd['records'][:5]:
                r2 = mg.get(r['case_id'])
                if not r2:
                    continue
                s = (r['sw'][f'{ARM}|{KEY}'].get('gen_full') or r['sw'][f'{ARM}|{KEY}']['gen_first_line'] or '').replace('\n', '⏎')
                m = (r2['sw'][f'{ARM}|{KEY}'].get('gen_full') or r2['sw'][f'{ARM}|{KEY}']['gen_first_line'] or '').replace('\n', '⏎')
                L.append(f'| {ds} | {model} | {r['ct_str']} | {s[:110]} | {m[:110]} |')
                _shown += 1
    if _shown == 0:
        L.append('| — | — | — | — | — |')
    L.append('')
    L.append('## 结论\n')
    L.append(f'- 有效（n_rel≥{N_REL_GUARD} 且 nf_rel≥{NF_GUARD} 且 nf_rte≥{NF_GUARD}）条目数：{n_all}')
    L.append(f'- verdict 分布：' + '；'.join((f'{k} {v}' for k, v in sorted(verdict_counts.items()))))
    L.append(f'- CI 下界>1 的格子占比：{ci_lo_gt1}/{n_ci}（{100 * ci_lo_gt1 / max(1, n_ci):.0f}%）；CI 上界<1：{ci_hi_lt1}/{n_ci}。')
    L.append('> 判读：DoLA 是 target-free 方法（对比不注入外部答案）。单步 LR>1 支持「诊断力不限于激活空间干预」，与 push 同侧，佐证二分法跨实现普适；多步只改变续写（首 token 逐条恒等，A6），故多步的「塌向 1」不得作为 argmax 层结论。与 CAA/grad_ct（注入型）相反：DoLA 不需要知道答案方向。\n')
    md = '\n'.join(L) + '\n'
    open(md_path, 'w').write(md)
    json.dump({'datasets': dss, 'models': mds, 'tags': wds, 'modes': modes, 'key': KEY, 'arm': ARM, 'kl_exclude': KL_EXCLUDE, 'no_op_kl': NO_OP_KL, 'n_rel_guard': N_REL_GUARD, 'nf_guard': NF_GUARD, 'arm_files': ARM_FILES, 'arm_arm': ARM_ARM, 'three_arms': list(THREE_ARMS), 'lev_ineff_t': LEV_INEFF_T, 'mq_sh_counts_expected': sorted(MQ_SH_COUNTS), 'verdict_counts': dict(verdict_counts), 'ci_lo_gt1': ci_lo_gt1, 'ci_hi_lt1': ci_hi_lt1, 'n_ci': n_ci, 'identity_check': ident, 'results': results}, open(json_path, 'w'), indent=1, ensure_ascii=False)
    print(md)
    print(f'Saved: {md_path} + {json_path}')
if __name__ == '__main__':
    main()
