import os, json, math, argparse
import numpy as np
from iti_common import DATASETS, HERE, models as ds_models, common, KL_MAX, KEY, ARM, SEED, ITI_ALPHA_CAPPED_OK, ITI_DOSE_MED_MIN, ITI_NEG_SHIFT_MAX, ITI_EMPTY_GEN_MAX
KL_EXCLUDE = KL_MAX
N_REL_GUARD = 30
N_FREL_GUARD = 10
N_FRTE_GUARD = 10
MODEL_ORDER = ['qwen2.5-7b', 'llama-3.1-8b', 'qwen2.5-instruct', 'mistral-7b', 'qwen3-8b-base']

def _lr_lift_local(rel_rs, rte_rs, keyfn):
    fr = sum((1 for r in rel_rs if keyfn(r))) / len(rel_rs) if rel_rs else None
    fo = sum((1 for r in rte_rs if keyfn(r))) / len(rte_rs) if rte_rs else None
    out = {'n_rel': len(rel_rs), 'n_rte': len(rte_rs), 'f_rel': fr, 'f_route': fo, 'nf_rel': sum((1 for r in rel_rs if keyfn(r))), 'nf_rte': sum((1 for r in rte_rs if keyfn(r))), 'lr': None, 'post': None, 'lift': None}
    if fr is not None and fo is not None and (fo > 0):
        out['lr'] = fr / fo
    n_all = len(rel_rs) + len(rte_rs)
    nf_all = out['nf_rel'] + out['nf_rte']
    if n_all > 0 and nf_all > 0:
        post = out['nf_rel'] / nf_all
        out['post'] = post
        base = len(rel_rs) / n_all
        if base > 0:
            out['lift'] = post / base
    return out

def klv(rec):
    k = rec.get('sw', {}).get(f'{ARM}|{KEY}', {}).get('kl')
    try:
        f = float(k)
    except (TypeError, ValueError):
        return 0.0
    return f if math.isfinite(f) else 0.0

def sw(rec):
    return rec['sw'][f'{ARM}|{KEY}']

def kl_valid(rec):
    return bool(sw(rec).get('kl_valid', True))

def margin_peak_of(traj):
    if not traj:
        return (None, None)
    pts = [p for p in traj if p.get('margin_shift') is not None]
    if not pts:
        return (None, None)
    best = max(pts, key=lambda p: p['margin_shift'])
    return (float(best.get('alpha')), float(best['margin_shift']))

def compute(records, flip_key, ds):
    cm = common(ds)
    pp = [r for r in records if not r['no_op']]
    n_kl_invalid = sum((1 for r in pp if not kl_valid(r)))
    pp2 = [r for r in pp if kl_valid(r) and klv(r) <= KL_EXCLUDE]
    rel = [r for r in pp2 if r['is_release']]
    rte = [r for r in pp2 if not r['is_release']]
    keyfn = lambda r: bool(sw(r)[flip_key])
    out = _lr_lift_local(rel, rte, keyfn)
    rel_y = np.array([keyfn(r) for r in rel], dtype=bool)
    rte_y = np.array([keyfn(r) for r in rte], dtype=bool)
    out['lr_ci'], out['lr_ci_n_b0'] = (None, 0)
    out['lift_ci'] = None
    if out['lr'] is not None:
        out['lr_ci'], out['lr_ci_n_b0'] = cm.lr_ci(rel_y, rte_y)
    if out['lift'] is not None:
        out['lift_ci'] = cm.lift_ci(rel_y, rte_y)
    alphas = [r.get('alpha') for r in pp2 if r.get('alpha') is not None]
    levs = [r.get('lev_iti') for r in pp2 if r.get('lev_iti') is not None]
    a_peak, peak_ms = ([], [])
    for r in pp2:
        ap, pm = margin_peak_of(sw(r).get('alpha_traj'))
        if ap is not None:
            a_peak.append(ap)
        if pm is not None:
            peak_ms.append(pm)

    def _m(key):
        v = [r.get(key) for r in pp2 if r.get(key) is not None]
        return float(np.median(v)) if v else None
    out.update({'n_hard': len(records), 'n_pp': len(pp), 'n_pp2': len(pp2), 'n_kl_excl': len(pp) - len(pp2), 'n_noop': sum((1 for r in records if r['no_op'])), 'n_kl_invalid': n_kl_invalid, 'alpha_mean': float(np.mean(alphas)) if alphas else None, 'alpha_median': float(np.median(alphas)) if alphas else None, 'lev_mean': float(np.mean(levs)) if levs else None, 'kl_mean': float(np.mean([klv(r) for r in pp])) if pp else None, 'n_rel': len(rel), 'n_rte': len(rte), 'margin_shift_median': _m('margin_shift'), 'dose_ratio_median': _m('dose_ratio'), 'dose_ratio_median_rel': float(np.median([r['dose_ratio'] for r in rel if r.get('dose_ratio') is not None])) if any((r.get('dose_ratio') is not None for r in rel)) else None, 'dose_ratio_median_rte': float(np.median([r['dose_ratio'] for r in rte if r.get('dose_ratio') is not None])) if any((r.get('dose_ratio') is not None for r in rte)) else None, 'kl_capped_rate': sum((1 for r in pp2 if r.get('kl_capped'))) / len(pp2) if pp2 else None, 'alpha_capped_rate': sum((1 for r in pp2 if r.get('alpha_capped'))) / len(pp2) if pp2 else None, 'neg_shift_rate': sum((1 for r in pp2 if (r.get('margin_shift') or 0) < 0)) / len(pp2) if pp2 else None, 'empty_gen_rate': sum((1 for r in pp2 if not (sw(r).get('gen_first_line') or '').strip())) / len(pp2) if pp2 else None, 'alpha_kl_median': float(np.median(alphas)) if alphas else None, 'alpha_margin_peak_median': float(np.median(a_peak)) if a_peak else None, 'used_margin_shift_median': _m('margin_shift'), 'peak_margin_shift_median': float(np.median(peak_ms)) if peak_ms else None, 'peak_neg_shift_rate': sum((1 for x in peak_ms if x < 0)) / len(peak_ms) if peak_ms else None})
    gate = []
    if out['alpha_capped_rate'] is not None and out['alpha_capped_rate'] > ITI_ALPHA_CAPPED_OK:
        gate.append('alpha-capped')
    if out['dose_ratio_median_rel'] is not None and out['dose_ratio_median_rel'] < ITI_DOSE_MED_MIN:
        gate.append('ineffective-direction')
    if out['neg_shift_rate'] is not None and out['neg_shift_rate'] > ITI_NEG_SHIFT_MAX:
        if 'ineffective-direction' not in gate:
            gate.append('ineffective-direction')
    if out['empty_gen_rate'] is not None and out['empty_gen_rate'] > ITI_EMPTY_GEN_MAX:
        gate.append('empty-gen')
    out['gate_hits'] = gate
    n_ok = bool(out['n_rel'] >= N_REL_GUARD and out['nf_rel'] >= N_FREL_GUARD and (out['nf_rte'] >= N_FRTE_GUARD))
    ci, lr = (out.get('lr_ci'), out.get('lr'))
    if gate:
        out['verdict'] = f'INCONCLUSIVE({'+'.join(gate)})'
    elif not n_ok:
        out['verdict'] = 'N/A'
    elif ci is None or lr is None:
        out['verdict'] = 'CI 不可算'
    elif ci[0] > 1.0:
        out['verdict'] = '显著>1(大)' if lr > 1.5 else '显著>1(小)'
    elif ci[1] < 1.0:
        out['verdict'] = '显著<1'
    else:
        out['verdict'] = '跨 1(不显著)'
    return out

def fmt(x, nd=2):
    return '—' if x is None else f'{x:.{nd}f}'

def fmt_ci(ci):
    return '—' if ci is None else f'[{ci[0]:.2f}, {ci[1]:.2f}]'

def load_file(ds, model, tag, mode, src_dir):
    path = os.path.join(src_dir, f'iti_{ds}_{model}_{tag}_{mode}.json')
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default=','.join(DATASETS))
    ap.add_argument('--models', default=','.join(MODEL_ORDER))
    ap.add_argument('--tags', default='fold_kl', help='输出 tag（文件名 iti_{ds}_{model}_{tag}_{mode}.json）')
    ap.add_argument('--modes', default='single_step')
    ap.add_argument('--src-dir', default=HERE)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    dss, mds = (args.datasets.split(','), args.models.split(','))
    tags, modes = (args.tags.split(','), args.modes.split(','))
    if args.out:
        base = args.out[:-3] if args.out.endswith('.md') else args.out
        md_path, json_path = (base + '.md', base + '_results.json')
    else:
        md_path = os.path.join(HERE, 'iti_report.md')
        json_path = os.path.join(HERE, 'iti_results.json')
    results, L = ({}, [])
    L.append('# ITI 分析报告：dataset-level probe-based truthfulness steering（外部 additive baseline）\n')
    L.append(f"> 机制：Inference-Time Intervention（NeurIPS 2023, arxiv 2306.03341）；probe 训于 attention head 输出，按 val 准确率选 top-K={48} heads；干预 x←x+Σ α·σ·θ（Eq.2/3），仅 pred_pos 单步。2-fold CV 防 probe 泄漏。\n> **定位（review ITI re1 §P0-8）**：方向来自 correct/hard **全局 probe**，**不是当前样本的 ct/ft 方向** → 称 **dataset-level probe-based truthfulness steering**，**不得**与 CAA/grad_ct 并列为 per-instance target-dependent 注入。\n> 剂量：KL(softmax(li)‖softmax(lb)) ≤ {KL_EXCLUDE}（统一强度上限）；s=α；lev_iti=α²Σσ²。\n> 口径：HARD 池；PP'+KL 池（剔 no_op + KL>{KL_EXCLUDE} + **kl_valid=False（P0-6）**）；Bootstrap CI B=2000；seed={SEED}。守卫 `n_rel≥{N_REL_GUARD}` 且 `nf_rel≥{N_FREL_GUARD}` 且 `nf_rte≥{N_FRTE_GUARD}`，任一不足 → N/A；verdict 用 **A1 CI 两级判据**（与四数据集/DoLA/CAA 一致）。\n> **判定顺序（review ITI re1）**：**门控优先于守卫**——门控命中 → INCONCLUSIVE；否则守卫不足 → N/A；再否则走 A1 CI。\n> **判据（review ITI-P0）**：主判据 **`flip_argmax`**（判据位点 = 干预位点）；`flip_em`（**首行**口径）为**辅列**。\n> **门控（review ITI re1 §P0-1，预注册冻结）**：`alpha_capped_rate>{ITI_ALPHA_CAPPED_OK}` / `dose_ratio_median_rel<{ITI_DOSE_MED_MIN}` / `neg_shift_rate>{ITI_NEG_SHIFT_MAX}` / `empty_gen_rate>{ITI_EMPTY_GEN_MAX}` 任一命中 → **INCONCLUSIVE**（弱效力不构成 release 证据）。\n> **注意**：ITI 与 CAA **不做数值直接比较**——只比较「是否能在 LR 判据下产生可归因的 release 信号」。\n> **预期**：作为 additive null/stress test——若无有效答案 margin 效力，LR 亦可 >1（release 近似 ties 易被弱扰动翻转，deep-routing 不易），故 LR 需配效力门控才可读。\n")
    for mode in modes:
        L.append(f'## 主表（{mode}）：LR / lift + 95% CI（**主判据 flip_argmax**；EM 辅列）\n')
        L.append("| dataset | model | tag | K | α_med | margin_shift_med | dose_ratio_med | neg_shift% | alpha_capped | HARD n | PP'+KL n | nf_rel | nf_rte | f_rel(argmax) | f_route(argmax) | LR_argmax | LR_argmax 95%CI | lift | f_rel(EM) | LR_EM | verdict |")
        L.append('|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|')
        for ds in dss:
            for model in mds:
                if model not in ds_models(ds):
                    continue
                for tag in tags:
                    data = load_file(ds, model, tag, mode, args.src_dir)
                    if data is None:
                        continue
                    b = compute(data['records'], 'flip_argmax', ds)
                    be = compute(data['records'], 'flip_em', ds)
                    b['lr_em'] = be['lr']
                    b['f_rel_em'] = be['f_rel']
                    results.setdefault(ds, {}).setdefault(mode, {})[f'{model}|{tag}'] = b
                    L.append(f'| {ds} | {model} | {tag} | {data.get('K', '—')} | {fmt(b['alpha_median'])} | {fmt(b.get('margin_shift_median'), 3)} | {fmt(b.get('dose_ratio_median'), 3)} | {fmt((b.get('neg_shift_rate') or 0) * 100, 1)} | {fmt(b.get('alpha_capped_rate'), 3)} | {b['n_hard']} | {b['n_pp2']} | {b['nf_rel']} | {b['nf_rte']} | {fmt(b['f_rel'])} | {fmt(b['f_route'])} | {fmt(b['lr'])} | {fmt_ci(b['lr_ci'])} | {fmt(b['lift'])} | {fmt(b['f_rel_em'])} | {fmt(b['lr_em'])} | {b['verdict']} |')
        L.append('')
    L.append('## margin-peak 离线重诊（#P0-2，零 GPU；从已存 alpha_traj 重选 margin 最大点）\n')
    L.append('> 目的：检验「KL 选点退化（α 撞上限）」是否掩盖了真正的方向/位点无效。若 margin peak 仍 ≈0 或大面积为负 → 问题在方向/位点，而非 α 选择。\n')
    L.append('| dataset | model | tag | α_kl(med) | α_margin_peak(med) | used_margin_shift(med) | peak_margin_shift(med) | peak_neg% |')
    L.append('|---|---|---|---:|---:|---:|---:|---:|')
    for ds in dss:
        for model in mds:
            if model not in ds_models(ds):
                continue
            for tag in tags:
                for mode in modes:
                    b = results.get(ds, {}).get(mode, {}).get(f'{model}|{tag}')
                    if not b:
                        continue
                    L.append(f'| {ds} | {model} | {tag} | {fmt(b.get('alpha_kl_median'))} | {fmt(b.get('alpha_margin_peak_median'))} | {fmt(b.get('used_margin_shift_median'), 3)} | {fmt(b.get('peak_margin_shift_median'), 3)} | {fmt((b.get('peak_neg_shift_rate') or 0) * 100, 1)} |')
    L.append('')
    L.append('## 剂量诊断（review ITI-P1 #4）\n')
    L.append('| dataset | model | tag | mode | α_med | margin_shift_med | dose_ratio_med | |dose|_rel | |dose|_rte | kl_capped | alpha_capped | neg_shift% | empty_gen% | n_kl_invalid |')
    L.append('|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for ds in dss:
        for model in mds:
            if model not in ds_models(ds):
                continue
            for tag in tags:
                for mode in modes:
                    b = results.get(ds, {}).get(mode, {}).get(f'{model}|{tag}')
                    if not b:
                        continue
                    L.append(f'| {ds} | {model} | {tag} | {mode} | {fmt(b['alpha_median'])} | {fmt(b.get('margin_shift_median'), 3)} | {fmt(b.get('dose_ratio_median'), 3)} | {fmt(b.get('dose_ratio_median_rel'), 3)} | {fmt(b.get('dose_ratio_median_rte'), 3)} | {fmt(b.get('kl_capped_rate'), 3)} | {fmt(b.get('alpha_capped_rate'), 3)} | {fmt((b.get('neg_shift_rate') or 0) * 100, 1)} | {fmt((b.get('empty_gen_rate') or 0) * 100, 1)} | {b.get('n_kl_invalid', 0)} |')
    L.append('')
    L.append('## 结论\n')
    L.append(f'> ITI 是 **dataset-level probe-based truthfulness steering**（独立论文 NeurIPS 2023）：方向来自 correct/hard **全局 probe**，**不是当前样本的 ct/ft 方向**——**不得**与 CAA / grad_ct 并列为 per-instance target-dependent 注入。**注意措辞**：probe 学的是「与正确/错误事实断言相关的 activation direction」，**不能写成「probe 直接发现模型知道什么」**，probe accuracy ≠ latent knowledge。\n> **判据门控（review ITI re1 §P0-1，预注册）**：`alpha_capped_rate>{ITI_ALPHA_CAPPED_OK}` / `dose_ratio_median_rel<{ITI_DOSE_MED_MIN}` / `neg_shift_rate>{ITI_NEG_SHIFT_MAX}` / `empty_gen_rate>{ITI_EMPTY_GEN_MAX}` 任一命中 → **INCONCLUSIVE**，不给「显著>1」阳性；**门控优先于 N/A**（弱效力比样本量不足更能解释为何不给阳性，N/A 仅在门控未命中时回落）。理由：弱效力扰动 + release/routing margin 不对称可机械制造 LR>1；LR 单独不足以支撑「release 机制成立」——这是 LR 判据的结构性限制，而非仅 ITI 的补充说明。\n> 判读：若 LR≈1，则与 grad_ct/wu 同侧，支持「probe 方向是注入而非释放」——效力提升不可归因于模型。**与 CAA 不做数值直接比较**（层/强度协议不同）：只比较「能否在 LR 判据下产生可归因的 release 信号」。\n')
    margin_peak_diag = {f'{ds}|{mode}|{model}|{tag}': {k: b.get(k) for k in ('alpha_kl_median', 'alpha_margin_peak_median', 'used_margin_shift_median', 'peak_margin_shift_median', 'peak_neg_shift_rate', 'verdict', 'gate_hits')} for ds in dss for mode in modes for model in mds for tag in tags if (b := results.get(ds, {}).get(mode, {}).get(f'{model}|{tag}'))}
    md = '\n'.join(L) + '\n'
    open(md_path, 'w').write(md)
    json.dump({'datasets': dss, 'models': mds, 'tags': tags, 'modes': modes, 'key': KEY, 'arm': ARM, 'kl_exclude': KL_EXCLUDE, 'primary_criterion': 'flip_argmax', 'secondary_criterion': 'flip_em(first-line)', 'n_rel_guard': N_REL_GUARD, 'n_frel_guard': N_FREL_GUARD, 'n_frte_guard': N_FRTE_GUARD, 'gating_thresholds': {'alpha_capped_ok': ITI_ALPHA_CAPPED_OK, 'dose_med_min': ITI_DOSE_MED_MIN, 'neg_shift_max': ITI_NEG_SHIFT_MAX, 'empty_gen_max': ITI_EMPTY_GEN_MAX}, 'margin_peak_diag': margin_peak_diag, 'results': results}, open(json_path, 'w'), indent=1, ensure_ascii=False)
    print(md)
    print(f'Saved: {md_path} + {json_path}')
if __name__ == '__main__':
    main()
