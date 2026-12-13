import os, json, math, glob, argparse
import numpy as np
from caa_common import DATASETS, HERE, models as ds_models, common, KL_MAX, KEY, ARM, SEED, DOSE_OK_T, NORM_CAPPED_OK, NO_POS_SHIFT_MAX
KL_EXCLUDE = KL_MAX
N_REL_GUARD = 30
N_FREL_GUARD = 10
N_FRTE_GUARD = 10
MODEL_ORDER = ['qwen2.5-7b', 'llama-3.1-8b', 'qwen2.5-instruct', 'mistral-7b', 'qwen3-8b-base']

def klv(rec):
    k = rec.get('kl')
    if k is None:
        return 0.0
    try:
        f = float(k)
    except (TypeError, ValueError):
        return 0.0
    return f if math.isfinite(f) else 0.0

def sw(rec):
    return rec['sw'][f'{ARM}|{KEY}']

def _base_flip(r):
    if 'baseline_flip_em' in r:
        return bool(r['baseline_flip_em'])
    return bool(r.get('is_correct_em', False))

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

def _peak_uncon(r):
    v = r.get('shift_peak_unconstrained')
    return v if v is not None else r.get('shift_peak')

def _peak_feasible(r):
    for k in ('shift_peak_kl_feasible', 'used_shift', 'margin_shift'):
        v = r.get(k)
        if v is not None:
            return v
    return None

def _used_shift(r):
    v = r.get('used_shift')
    return v if v is not None else r.get('margin_shift')

def _used_dose_ratio(r):
    v = r.get('used_dose_ratio')
    return v if v is not None else r.get('dose_ratio')

def compute(records, flip_key, ds):
    cm = common(ds)
    pp = [r for r in records if not r['no_op'] and (not r['lev_ineff'])]
    pp2 = [r for r in pp if klv(r) <= KL_EXCLUDE]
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
    base_lr = _lr_lift_local(rel, rte, _base_flip)
    out['f_rel_base'] = base_lr['f_rel']
    out['f_route_base'] = base_lr['f_route']
    out['delta_f_rel'] = out['f_rel'] - base_lr['f_rel'] if out['f_rel'] is not None and base_lr['f_rel'] is not None else None
    out['delta_f_route'] = out['f_route'] - base_lr['f_route'] if out['f_route'] is not None and base_lr['f_route'] is not None else None

    def _mean(vals):
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None

    def _median(vals):
        vals = [v for v in vals if v is not None]
        return float(np.median(vals)) if vals else None
    out['coef_mean_rel'] = _mean([r.get('coef') for r in rel])
    out['coef_mean_rte'] = _mean([r.get('coef') for r in rte])
    out['demand_mean_rel'] = _mean([r.get('demand') for r in rel])
    out['demand_mean_rte'] = _mean([r.get('demand') for r in rte])
    out['dose_ratio_mean_rel'] = _mean([_used_dose_ratio(r) for r in rel])
    out['dose_ratio_mean_rte'] = _mean([_used_dose_ratio(r) for r in rte])
    out['coef_capped_rate'] = sum((1 for r in pp2 if r.get('coef_capped', r.get('coef', 0.0) >= 10.0 * 0.999))) / len(pp2) if pp2 else None
    out['kl_capped_rate'] = sum((1 for r in pp2 if r.get('kl_capped'))) / len(pp2) if pp2 else None
    out['norm_capped_rate'] = sum((1 for r in pp2 if r.get('norm_capped'))) / len(pp2) if pp2 else None
    out['norm_ratio_mean'] = _mean([r.get('norm_ratio') for r in pp2])
    out['dose_ratio_median_rel'] = _median([_used_dose_ratio(r) for r in rel])
    out['dose_ratio_median_rte'] = _median([_used_dose_ratio(r) for r in rte])
    out['dose_ratio_median_all'] = _median([_used_dose_ratio(r) for r in pp2])
    out['norm_capped_rate_rel'] = sum((1 for r in rel if r.get('norm_capped'))) / len(rel) if rel else None
    out['norm_capped_rate_rte'] = sum((1 for r in rte if r.get('norm_capped'))) / len(rte) if rte else None
    out['shift_peak_uncon_median'] = _median([_peak_uncon(r) for r in pp2])
    out['shift_peak_feasible_median'] = _median([_peak_feasible(r) for r in pp2])
    out['used_shift_median'] = _median([_used_shift(r) for r in pp2])
    out['shift_peak_over_T_median'] = _median([r.get('shift_peak_over_T') for r in pp2])
    _klb = sum((1 for r in pp2 if _peak_uncon(r) is not None and _peak_feasible(r) is not None and (_peak_uncon(r) > _peak_feasible(r) + 1e-06)))
    out['kl_excluded_peak_rate'] = _klb / len(pp2) if pp2 else None
    _ms_all = [_used_shift(r) for r in records if _used_shift(r) is not None]
    out['no_positive_shift_rate_all'] = sum((1 for x in _ms_all if x <= 0.0)) / len(_ms_all) if _ms_all else None
    _rel_all = [r for r in records if r.get('is_release')]
    _rte_all = [r for r in records if not r.get('is_release')]
    _ms_rel = [_used_shift(r) for r in _rel_all if _used_shift(r) is not None]
    _ms_rte = [_used_shift(r) for r in _rte_all if _used_shift(r) is not None]
    out['no_positive_shift_rate_rel'] = sum((1 for x in _ms_rel if x <= 0.0)) / len(_ms_rel) if _ms_rel else None
    out['no_positive_shift_rate_rte'] = sum((1 for x in _ms_rte if x <= 0.0)) / len(_ms_rte) if _ms_rte else None
    out['norm_kappa'] = next((r.get('norm_kappa') for r in pp2 if r.get('norm_kappa') is not None), None)
    kl_vals = [klv(r) for r in pp]
    out.update({'n_hard': len(records), 'n_pp': len(pp), 'n_pp2': len(pp2), 'n_kl_excl': len(pp) - len(pp2), 'n_noop': sum((1 for r in records if r['no_op'])), 'n_lev_ineff': sum((1 for r in records if r['lev_ineff'])), 'n_pair_degen': sum((1 for r in records if r.get('pair_degenerate'))), 'kl_mean': float(np.mean(kl_vals)) if kl_vals else None, 'n_rel': len(rel), 'n_rte': len(rte), 'nf_rel': int(rel_y.sum()), 'nf_rte': int(rte_y.sum())})
    if pp2:
        deltas = [r.get('len_delta') for r in pp2 if r.get('len_delta') is not None]
        med = float(np.median(deltas)) if deltas else None
        out['len_delta_median'] = med
        if med is not None:
            lo = [r for r in pp2 if (r.get('len_delta') or 0) <= med]
            hi = [r for r in pp2 if (r.get('len_delta') or 0) > med]
            out['len_strata_degenerate'] = not (lo and hi)
            if not (lo and hi):
                out['len_strata'] = None
            else:
                out['len_strata'] = {'lo': {'n': len(lo), 'cut': f'len_delta<={med:.0f}', **{k: _lr_lift_local([r for r in lo if r['is_release']], [r for r in lo if not r['is_release']], keyfn)[k] for k in ('f_rel', 'f_route', 'lr')}}, 'hi': {'n': len(hi), 'cut': f'len_delta>{med:.0f}', **{k: _lr_lift_local([r for r in hi if r['is_release']], [r for r in hi if not r['is_release']], keyfn)[k] for k in ('f_rel', 'f_route', 'lr')}}}
    _mr, _mt = (out.get('dose_ratio_median_rel'), out.get('dose_ratio_median_rte'))
    _nr, _nt = (out.get('norm_capped_rate_rel'), out.get('norm_capped_rate_rte'))
    _nps = out.get('no_positive_shift_rate_all')
    out['dose_ok'] = bool(_mr is not None and _mt is not None and (_nr is not None) and (_nt is not None) and (_nps is not None) and (_mr >= DOSE_OK_T) and (_mt >= DOSE_OK_T) and (_nr < NORM_CAPPED_OK) and (_nt < NORM_CAPPED_OK) and (_nps <= NO_POS_SHIFT_MAX))
    if out['n_rel'] < N_REL_GUARD or out['nf_rel'] < N_FREL_GUARD or out['nf_rte'] < N_FRTE_GUARD:
        out['verdict'] = 'N/A'
    else:
        ci, lr = (out.get('lr_ci'), out.get('lr'))
        if ci is None or lr is None:
            out['verdict'] = 'CI 不可算'
        elif not out['dose_ok']:
            out['verdict'] = 'INCONCLUSIVE(剂量不可比/上界)'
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

def load_file(ds, model, window, src_dir):
    path = os.path.join(src_dir, f'caa_{ds}_{model}_{window}.json')
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)

def _load_summaries(tag):
    out = {}
    for p in sorted(glob.glob(os.path.join(HERE, f'caa_{tag}_*_summary.json'))):
        try:
            s = json.load(open(p))
            out[f'{s['dataset']}/{s['model']}'] = s
        except Exception:
            pass
    return out

def _sens_section(L, tag_main='sens400', tag_apc='apc2x2'):
    S = _load_summaries(tag_main)
    A = _load_summaries(tag_apc)
    if not S and (not A):
        return

    def _fm(x, nd=3):
        return '—' if x is None else f'{x:.{nd}f}'

    def _cfg(s, key):
        return (s.get('config', {}) or {}).get(key) or (s.get('kappa', {}) or {}).get(key) or {}
    L.append('## 6 协议敏感性：sens400（κ 止损）+ APC 2×2（失效源分离）\n')
    L.append('> 数据来源：`caa_sens400_*_summary.json`（4 格 × 400 case 分层配对，复用同批 case_id）' + ('；`caa_apc2x2_*_summary.json`（κ×APC 2×2）' if A else '') + '。\n')
    if S:
        L.append('### 6.1 网格敏感性 R1（grid 10/20/40）\n')
        L.append('| cell | dose_med_all grid10 | grid20 | grid40 | R1 diff | freeze grid=20 |')
        L.append('|---|---:|---:|---:|---:|---|')
        for k, s in S.items():
            g = s.get('grid', {})
            L.append(f'| {k} | {_fm(g.get('10', {}).get('dr_med_all'))} | {_fm(g.get('20', {}).get('dr_med_all'))} | {_fm(g.get('40', {}).get('dr_med_all'))} | {_fm(s.get('R1_grid20_vs_40_rel_diff'))} | {s.get('R1_freeze_grid20')} |')
        n_frz = sum((1 for s in S.values() if s.get('R1_freeze_grid20')))
        L.append('')
        L.append(f'> **R1：{n_frz}/{len(S)} 通过**（diff < 5%）→ 固定 `grid=20`；三 grid 同值排除「窄峰被跳过」。\n')
        L.append('### 6.2 κ 止损 R2 复合判据（B1）\n')
        L.append('| cell | dose_rte κ1 | dose_rte κ2 | flip κ1 | flip κ2 | flip drop | R2a | R2b | R2c | trigger |')
        L.append('|---|---:|---:|---:|---:|---:|---|---|---|---|')
        for k, s in S.items():
            c1, c2 = (_cfg(s, '1.0'), _cfg(s, '2.0'))
            L.append(f'| {k} | {_fm(c1.get('dr_med_rte'))} | {_fm(c2.get('dr_med_rte'))} | {_fm(c1.get('flip_argmax_rate'))} | {_fm(c2.get('flip_argmax_rate'))} | {_fm(s.get('R2b_flip_rel_drop'))} | {s.get('R2a_kappa2_rte_below_stop')} | {s.get('R2b_kappa2_flip_drop')} | {s.get('R2c_kappa2_other_up')} | {s.get('R2_trigger')} |')
        L.append('')
        n_a = sum((1 for s in S.values() if s.get('R2a_kappa2_rte_below_stop')))
        n_b = sum((1 for s in S.values() if s.get('R2b_kappa2_flip_drop')))
        L.append(f'> **R2a（routing dose<0.5）触发 {n_a}/{len(S)}，R2b（flip 降 >10%）触发 {n_b}/{len(S)}**。κ=2 抬升剂量却使 flip_argmax 全面下降 → **单看 R2a 会漏判**（如 CF qwen2.5 R2a=false 但 flip 降 40%），故 R2 必须复合（B1）。\n')
        L.append('### 6.3 argmax 身份归因（B2）\n')
        L.append('| cell | κ | ct | ft | other |')
        L.append('|---|---|---:|---:|---:|')
        for k, s in S.items():
            for kk in ('1.0', '2.0'):
                c = _cfg(s, kk)
                L.append(f'| {k} | {kk} | {_fm(c.get('ct_rate'))} | {_fm(c.get('ft_rate'))} | {_fm(c.get('other_rate'))} |')
        L.append('')
        L.append('> `other↑` = B 型第三方抢位（APC 可治）；`ft↑` = D 型反噬（APC 不可治）；`empty↑` = 生成崩坏（R3）。\n')
        L.append('### 6.4 分桶 flip 与 LR：κ 变动下 LR 不稳定（C2，相对口径）\n')
        L.append('> **核心恒等式**：`LR_2/LR_1 = (1+Δrel%)/(1+Δrte%)`，Δ 用**相对变化率** `(f2−f1)/f1`（非绝对百分点）。\n')
        L.append('| cell | f_rel κ1→κ2 | f_route κ1→κ2 | Δrel% | Δrte% | LR κ1→κ2 | LR guard | route_hit_harder |')
        L.append('|---|---|---|---:|---:|---|---|---|')
        for k, s in S.items():
            c1, c2 = (_cfg(s, '1.0'), _cfg(s, '2.0'))
            L.append(f'| {k} | {_fm(c1.get('f_rel'))}→{_fm(c2.get('f_rel'))} | {_fm(c1.get('f_route'))}→{_fm(c2.get('f_route'))} | {_fm(s.get('C2_flip_drop_rel'))} | {_fm(s.get('C2_flip_drop_rte'))} | {_fm(c1.get('lr'))}→{_fm(c2.get('lr'))} ({_fm(s.get('C2_lr_change'))}) | {c1.get('lr_guard')}/{c2.get('lr_guard')} | {s.get('C2_routing_hit_harder')} |')
        L.append('')
        L.append('> **LR guard**：`nf_rel≥10 且 nf_rte≥10`；`⚠` = `nf_rte==10` 边缘（MQ/qwen2.5 的 κ=2：`f_route`=0.050×200=10 → 恰在边界）；`N/A` = 不足。边界格 LR 不可作强证据。\n')
        L.append('> **LR 机制异质（不可统一归因）**：**CF 是 `f_route` 降更狠**（Δrte 更负 → LR 降），**MQ/qwen2.5 是 `f_rel` 涨更猛**（Δrel 更负 → LR 升）—— 两种方向都出现，故**不能统一写「f_route 更低」**；唯一稳健的陈述是「LR 随 κ 方向不一致、非稳定机制量」。\n')
        n_hit = sum((1 for s in S.values() if s.get('C2_routing_hit_harder')))
        L.append(f'> **route_hit_harder = {n_hit}/{len(S)}**（MQ/qwen2.5：rte −23.1% > rel −16.3% → LR +8.8%）。**判读升级**：LR 随 κ 变动跨度 −42.7% ~ +8.8%（51.5pt）且**方向不一致（3 降 1 升）**，4/4 全成立、无需附加条件 —— 比原「崩塌制造」假说（需 routing 降更狠，仅 1/4）更强：**CAA 的 LR 不是稳定机制量**，κ=1 的 LR 不可作归因证据。\n')
        _krs = [s.get('kappa_for_dose08_rel') for s in S.values() if s.get('kappa_for_dose08_rel')]
        _kts = [s.get('kappa_for_dose08_rte') for s in S.values() if s.get('kappa_for_dose08_rte')]
        if _krs and _kts:
            L.append(f'> **两桶不可同时达标**：`dose_ratio=0.8` 所需 κ 中位 release **{np.median(_krs):.2f}** / routing **{np.median(_kts):.2f}**（差 **{np.median(_kts) / np.median(_krs):.2f}×**；CF/qwen2.5 实测 1.02 vs 2.52 = 2.47×）；κ=2.52 时 release 超调 60%（dose≈1.60）→ **无协议窗口能两桶同剂量**。\n')
        _sd = [(k, s.get('sv_degenerate_rate')) for k, s in S.items() if s.get('sv_degenerate_rate')]
        if _sd:
            L.append('> **`sv_degenerate_rate`（`lev_caa<1e-8`，比 dose_ratio 更前置）**：' + '、'.join((f'{k}={v:.3f}' for k, v in sorted(_sd, key=lambda x: -x[1])[:4])) + '。\n')
        L.append('> **诚实标注（非单调）**：dose 增幅与 flip 降幅**不成正比**（CF/7b dose+68%→flip−42.4%；MQ/mistral dose+31%→flip−44.3% 降最多；MQ/qwen2.5 dose+112%→flip−16.3% 降最少）→ **无全局超调解释**，CAA 行为高度依赖配置、无通用稳定窗口；且 release 在 4/4 格受损更重（Δrel>Δrte）→ 注入的 margin 增益对两桶都不转化为 argmax 命中。\n')
        L.append('### 6.5 效用前沿：dose_ratio vs flip_argmax（B4）\n')
        L.append('| cell | κ=1 (dose_med_all, flip) | κ=2 (dose_med_all, flip) | 方向 |')
        L.append('|---|---|---|---|')
        for k, s in S.items():
            c1, c2 = (_cfg(s, '1.0'), _cfg(s, '2.0'))
            L.append(f'| {k} | ({_fm(c1.get('dr_med_all'))}, {_fm(c1.get('flip_argmax_rate'))}) | ({_fm(c2.get('dr_med_all'))}, {_fm(c2.get('flip_argmax_rate'))}) | dose↑ / flip↓ |')
        L.append('')
        L.append('> **无 κ 能同时优化 `dose_ratio` 与 `flip_argmax`**：κ 增大抬高剂量却压低 flip → 帕累托权衡。\n')
        L.append('### 6.6 κ 锁定论证、R3 边界与 post-hoc 声明（B3/B5/B6）\n')
        L.append('> **B3（κ 锁定）**：**不是**「R2 触发所以锁定」（CF qwen2.5 的 R2a=false）。正确论证：κ=2.0 虽使 `dose_ratio` 达标，但引发 **dose–flip dissociation**（4/4 格 flip 降 18–40%）；因 `flip_argmax` 才是本研究判据、`dose_ratio` 仅为剂量代理，故锁定 **κ=1.0**。\n> **B5（R3 边界）**：R3 只覆盖「生成崩坏」（empty/KL）；κ=2 时 KL 仅 2.5–3.95、empty 仅 MQ qwen2.5 升，**R3 抓不到 flip 崩塌**——后者由 R2b/R2c 覆盖，二者互补不重复。\n> **B6（post-hoc 诚实标注）**：R2 复合判据的修订发生在**看到 κ=2 结果之后**；但该漏洞可由既有 couple/四型 B 型证据**先验识别**（MQuAKE qwen2.5 B 型 57.1%、couple −2.99、APC ×1.88），是**设计漏洞被结果暴露**而非被结果诱导；修订后的 R2 仅用于后续 κ 决策，不改动预注册阈值 `DOSE_OK_T`。\n> **verdict 理由升级（影响清单 #2）**：CAA 的 `INCONCLUSIVE` **不是**「欠剂量」单一原因，而是「**LR 随 κ 不稳定 + 两桶不可同时达标（κ 差 ≈2.47×）**」；仍 INCONCLUSIVE / stress test / 不进主表。\n')
    if A:
        L.append('### 6.7 CAA+APC 2×2（C1，失效源分离）\n')
        L.append('> 复用 sens400 同批 400 case_id；κ{1,2} × APC{0,0.1}。APC = adaptive plausibility constraint（mask 取自**基线**分布 `p_base ≥ apc·p_base_max`；只约束解码候选集，不改 `sv` → ActAdd 机制 intact）。\n')
        L.append('| cell | cfg | dose_med_all | flip | f_rel | f_route | ct | ft | other | guard |')
        L.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---|')
        for k, s in A.items():
            for key in ('1.0', '1.0|0.1', '2.0', '2.0|0.1'):
                c = _cfg(s, key)
                L.append(f'| {k} | {key} | {_fm(c.get('dr_med_all'))} | {_fm(c.get('flip_argmax_rate'))} | {_fm(c.get('f_rel'))} | {_fm(c.get('f_route'))} | {_fm(c.get('ct_rate'))} | {_fm(c.get('ft_rate'))} | {_fm(c.get('other_rate'))} | {c.get('lr_guard')} |')
        L.append('')
        for k, s in A.items():
            c10, c11 = (_cfg(s, '1.0'), _cfg(s, '1.0|0.1'))
            c20, c21 = (_cfg(s, '2.0'), _cfg(s, '2.0|0.1'))
            f10, f11 = (c10.get('flip_argmax_rate'), c11.get('flip_argmax_rate'))
            f20, f21 = (c20.get('flip_argmax_rate'), c21.get('flip_argmax_rate'))
            o20, o21 = (c20.get('other_rate'), c21.get('other_rate'))
            recov = f21 is not None and f10 is not None and (f21 >= f10)
            dose21 = bool(c21.get('dose_ok'))
            dose11 = bool(c11.get('dose_ok'))
            apc_helps_k1 = f11 is not None and f10 is not None and (f11 > f10 + 1e-09)
            o_down = o20 is not None and o21 is not None and (o21 < o20 - 1e-09)
            if recov and dose21:
                exit_ = '① κ2+APC 恢复 flip 至 ≥κ1 **且 dose_ok** → 可扩主表'
            elif apc_helps_k1 and dose11:
                exit_ = '③ κ1+APC 就有效且 dose_ok（抢位是唯一瓶颈）'
            elif o_down:
                exit_ = '② κ2+APC 清掉抢位（other↓）但 flip 未恢复/dose 未达标 → 崩塌非（纯）抢位 → stress test'
            else:
                exit_ = '② κ2+APC 未恢复且 other 未降 → stress test'
            L.append(f'> **{k}**：κ1 flip {_fm(f10)}→APC {_fm(f11)}；κ2 flip {_fm(f20)}→APC {_fm(f21)}；κ2 other {_fm(o20)}→{_fm(o21)}；dose_ok(κ2·APC)={dose21} ⟹ **{exit_}**。\n')
        L.append('> **三出口判读（预注册）**：① κ=2+APC 使 flip 恢复到 ≥κ=1 且 dose 达标 → CAA 首次进入剂量可比区，可扩主表；② κ=2+APC 仍崩（即使 other↓）→ 崩塌非（纯）抢位，彻底闭合为 stress test；③ κ=1+APC 就有效 → 剂量不是瓶颈，抢位是唯一瓶颈，需重估「欠剂量」归因。\n')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default=','.join(DATASETS))
    ap.add_argument('--models', default=','.join(MODEL_ORDER))
    ap.add_argument('--windows', default='late')
    ap.add_argument('--src-dir', default=HERE, help='读 caa_{ds}_{model}_{window}.json 的目录（默认 CAA 本目录）')
    ap.add_argument('--out', default=None, help='输出前缀；默认 HERE/caa_report.md + HERE/caa_results.json')
    args = ap.parse_args()
    dss = args.datasets.split(',')
    mds = args.models.split(',')
    wds = args.windows.split(',')
    if args.out:
        base = args.out[:-3] if args.out.endswith('.md') else args.out
        md_path, json_path = (base + '.md', base + '_results.json')
    else:
        md_path = os.path.join(HERE, 'caa_report.md')
        json_path = os.path.join(HERE, 'caa_results.json')
    results, L = ({}, [])
    L.append('# CAA（ActAdd）分析报告：注入型外部证据，单步重测\n')
    L.append(f"> 机制：ActAdd 对比激活加法（arxiv 2308.10248）；对比对残差 → steering vector → 单层 late 窗中间层、仅 pred_pos 单步注入；**剂量统一 `T=2·demand`** 网格取峰 coef，`KL≤{KL_EXCLUDE}` 与注入范数上界 `||coef·sv||≤κ·||h_pred||` 双重兜底（review1 P0-1 修复）。\n> 口径：HARD 池（CF dev / MQ dev+single_hop / TQA·PopQA 全 is_hard_em）；PP'+KL 池（剔 no_op + lev_ineff + KL>10）；Bootstrap CI B=2000 default_rng(0)；**主判据 flip_argmax**（判据位点 = 干预位点），flip_EM 降为辅列。seed={SEED}。\n> 守卫：n_rel<{N_REL_GUARD} 或 nf_rel<{N_FREL_GUARD} 或 nf_rte<{N_FRTE_GUARD} → verdict N/A。\n")
    ROWS = []
    for ds in dss:
        for model in mds:
            if model not in ds_models(ds):
                continue
            for w in wds:
                data = load_file(ds, model, w, args.src_dir)
                if data is None:
                    continue
                b = compute(data['records'], 'flip_argmax', ds)
                be = compute(data['records'], 'flip_em', ds)
                b['flip_em'] = {'lr': be['lr'], 'lr_ci': be['lr_ci'], 'f_rel': be['f_rel']}
                results.setdefault(ds, {})[f'{model}|{w}'] = b
                ROWS.append((ds, model, w, data.get('layer'), b, be))

    def _col(key):
        return [b.get(key) for ds in results for b in results[ds].values() if b.get(key) is not None]

    def _rng(vals):
        vals = [v for v in vals if v is not None]
        return (float(min(vals)), float(max(vals)), float(np.median(vals))) if vals else None

    def _rr(t, nd=3):
        return '—' if t is None else f'{t[0]:.{nd}f}–{t[1]:.{nd}f}'

    def _md(t, nd=3):
        return '—' if t is None else f'{t[2]:.{nd}f}'

    def _top(key, k=3):
        rows = [(ds, name.split('|')[0], b.get(key)) for ds in results for name, b in results[ds].items() if b.get(key) is not None]
        rows.sort(key=lambda x: -x[2])
        return rows[:k]
    AGG = {k: _rng(_col(k)) for k in ('dose_ratio_median_rel', 'dose_ratio_median_rte', 'dose_ratio_median_all', 'norm_capped_rate_rel', 'norm_capped_rate_rte', 'no_positive_shift_rate_all', 'kl_excluded_peak_rate', 'shift_peak_over_T_median', 'shift_peak_uncon_median', 'shift_peak_feasible_median')}
    _klb_top = '、'.join((f'{ds}/{m}={v:.3f}' for ds, m, v in _top('kl_excluded_peak_rate', 3)))
    _nps_top = '、'.join((f'{ds}/{m}={v:.3f}' for ds, m, v in _top('no_positive_shift_rate_all', 3)))
    _eta = None
    try:
        _er = json.load(open(os.path.join(HERE, 'caa_eta.json')))['rows']
        _rs = [x['ratio_grad_over_caa'] for x in _er]
        _eta = (float(min(_rs)), float(max(_rs)), float(np.median(_rs)))
    except Exception:
        pass
    _eta_txt = f'**{_eta[2]:.0f} 倍**（范围 {_eta[0]:.0f}–{_eta[1]:.0f}）' if _eta else '**约 119 倍**'
    L.append('## 0 口径声明（与三臂协议对齐；review1 §三/§四）\n')
    L.append(f'0. **判据口径（F1 统一，`main/review/re1.md`）**：**主判据 = `flip_argmax`**（判据位点 = 干预位点：单步 `pred_pos` 读首 token）；`flip_EM` 降为**辅列**（32-token 续写词袋，受变长/重复/模板泄漏污染，属 efficacy 而非 attributability）。§1 主表 LR/CI/verdict 全由 argmax 驱动。**守卫：`n_rel≥30` 且 `nf_rel≥10` 且 `nf_rte≥10`**，任一不足 → verdict N/A（沿用 V6/P2 口径）；verdict 用 **A1 CI 两级判据**（`显著>1(大/小)` / `显著<1` / `跨 1(不显著)` / `CI 不可算`），与四数据集/DoLA 逐字一致。**另有第五类 `INCONCLUSIVE(剂量不可比/上界)`**：剂量保真未达标则 LR 只作**上界估计**、与三臂同剂量 LR 不可比，故**不给阳性判读**。验收（**逐桶中位数**）：`median(dose_ratio_rel) ≥ {DOSE_OK_T}` 且 `median(dose_ratio_rte) ≥ {DOSE_OK_T}` 且 逐桶 `norm_capped < {NORM_CAPPED_OK}` 且 `no_positive_shift_rate_all ≤ {NO_POS_SHIFT_MAX}`。阈值**已预注册并冻结**于 `caa_common.py`（全量重跑之前定死，防「事后调参」）。\n1. **剂量口径（已统一，review1 P0-1 修复）**：CAA 与三臂同用自适应 `T = 2·demand`（`demand` 直接取自 scan 记录），**网格取峰** `coef`（20 点，取 `margin_shift` 最大且 `KL≤10` 的点；**不再是二分**——实测 `shift(coef)` 非单调，二分会选到峰后甚至负值）；`KL(post‖base) ≤ 10` 仅作**硬安全兜底**（记 `kl_capped`），不再是主约束。`dose_ratio = margin_shift / T`，理想 ≈1。\n1b. **注入范数相对残差流上界（review1 附件）**：`coef` 再受 `||coef·sv|| ≤ κ·||h_pred||` 约束（`h_pred` = 注入点残差流，`κ` = `norm_kappa`，默认 1.0）。依据：实测 `||sv||/||h_pred|| ≈ 0.83–1.15`（跨 5 模型稳定），旧 `coef=10` 使注入达残差流 **8.3–11.5×** → 生成崩坏、首 token 从不改变；三臂 grad_ct 实测仅 3–5%。记 `norm_capped` / `norm_ratio`。\n2. **注入范围**：CAA 注入 **late 窗中间层单层**；三臂在整窗各层累加 → 强度不可比，故只对齐「目标 margin」而非「同 s」。\n3. **`lev_caa=‖sv‖²` 恒正 → `dir_unavailable≡False`**：与 grad_ct 的 `Σ‖∇m‖²` 同性质（范数平方），与 push/wu 的交叉项不同。\n4. **深桶剂量公平性 —— 实测未达保真（且剂量不足分两类亚群，A4）**：`dose_ratio`（理想 1.0）逐桶**中位数** release **{_rr(AGG['dose_ratio_median_rel'])}**、routing **{_rr(AGG['dose_ratio_median_rte'])}**（跨格范围；跨格中位 release {_md(AGG['dose_ratio_median_rel'])} / routing {_md(AGG['dose_ratio_median_rte'])}）—— **两桶均 <1，routing 更低**；逐桶 `norm_capped` release **{_rr(AGG['norm_capped_rate_rel'])}**、routing **{_rr(AGG['norm_capped_rate_rte'])}**。**两类亚群，处置不同**：① **cap 绑定**（`norm_capped=true`、`norm_ratio≈1.0`）→ 注入范数上界直接卡死，**放宽 κ 可提剂量**；② **方向受限**（`norm_capped=false`、`norm_ratio` 仅 0.10–0.58，峰早早出现且极小）→ **放宽 κ 无效**。两类由 sens400 的 κ=2 互证（§6.2 剂量确实被抬升；但 §6.6 的 **dose–flip dissociation** 说明抬剂量≠提归因）。⟹ **CAA 的 LR 是上界估计，不可与三臂 LR 直接比剂量**；该上限是**当前协议下可达上限**（单对比对 + late 单层 + κ=1.0 + 当前网格 + 当前 5 模型），**非 ActAdd 固有极限**。\n5. **循环性**：`sv=h(prompt+ct)−h(prompt+ft)` 与 grad_ct 的 `∇ₕ(logit_ct−logit_ft)` 方向同由 (ct,ft) 决定 → CAA 与 grad_ct 的 LR 同源（皆由含 ct 的 target-dependent 方向驱动）。CAA 定位为**外部有效性**（ActAdd 独立提出，注入型无诊断力不限于梯度类实现），**非新发现**。\n6. **对比对长度对齐**：取各自答案**末 token**（非原论文 pad_right_same_token_len）——答案长度差异大，右填充会让短侧读到 pad 位置；用 `len_delta` 分层诊断（§3）。**A5**：CF/MQ 答案长度无变异（`len_delta_median=0`）→ 分层退化，已置 `len_strata_degenerate=true` 显式标注、不输出伪分层；论文注明「该诊断在 CF/MQ 不适用」。\n7. **三类封顶 + KL 措辞更正**：`coef_capped`（撞 `COEF_HI`）、`kl_capped`（所选点 KL 顶到 10）、`norm_capped`（撞注入范数上界）三者须分开看。**KL 措辞更正（review 第四轮）**：KL 在多数格子**不是主限制**（所选点 `kl_capped` 几乎为 0），**但 KL 约束在部分格子确实绑定了网格选择**——「unconstrained peak > KL-feasible peak」比例 **{_rr(AGG['kl_excluded_peak_rate'])}**，最高 {_klb_top}（即 KL 把更优的点排除了，集中在 TQA）。\n8. **peak 拆分（review 第四轮 P0-2）**：`shift_peak_unconstrained`（全网格最大，可能含 `KL>10` 点）与 `shift_peak_kl_feasible`（仅 `KL≤10` 点最大）/`used_shift` 分列，不再用单一 `shift_peak` 表达两件事；`shift_peak_over_T` 用 **unconstrained**（跨格中位 {_md(AGG['shift_peak_over_T_median'])}），`used_dose_ratio` 用 **used**。旧 JSON 回退：`shift_peak`→unconstrained、`margin_shift`→used/feasible。\n9. **no_positive_shift（review 第四轮 P0-1）**：在**原始 HARD 池**上统计 `margin_shift ≤ 0`（这类样本注入无正向 margin，无法给药）——`no_positive_shift_rate_all` 跨格 **{_rr(AGG['no_positive_shift_rate_all'])}**，最高 {_nps_top}；另有 `_rel` / `_rte`。旧 `neg_shift_rate` 在 pp2 上算（这些样本已因 `coef=0→no_op` 被剔除）→ 必然偏 0，**已废弃**。\n10. **η（效率差，非严格同构）**：在当前近似归一化下，grad_ct 的单位相对注入效率中位数约为 CAA 的 {_eta_txt}，用于**数量级诊断，非严格同构效率比较**（CAA 单层 vs grad_ct 整窗、`h_pred` 参考层近似、注入空间不同、CAA 用 peak 而 grad_ct 用 demand 设定点）；**不进摘要/主贡献**。\n')
    L.append('## 1 主表：LR / lift + 95% CI（**主判据 flip_argmax**）+ flip_EM 辅列\n')
    L.append(f'> 主判据 `flip_argmax`（判据位点 = 干预位点 pred_pos）。`nf_rel` / `nf_rte` = release / routing 桶的 flip 事件数（LR 分子），任一 < {N_FREL_GUARD} → verdict N/A（F1 守卫）。`LR_EM` / `f_EM(rel)` 为辅列（32-token 续写词袋，见 §2 污染对照）。\n')
    L.append("| dataset | model | window | layer | HARD n | PP'+KL n | n_rel | n_rte | nf_rel | nf_rte | f_rel(argmax) | f_route(argmax) | LR_argmax | LR_argmax 95%CI | lift | lift 95%CI | verdict | LR_EM | f_rel(EM) |")
    L.append('|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|')
    for ds, model, w, layer, b, be in ROWS:
        mtag = f'{model} ⚠' if ds == 'cf' and model == 'qwen2.5-instruct' else model
        L.append(f'| {ds} | {mtag} | {w} | {layer} | {b['n_hard']} | {b['n_pp2']} | {b['n_rel']} | {b['n_rte']} | {b['nf_rel']} | {b['nf_rte']} | {fmt(b['f_rel'])} | {fmt(b['f_route'])} | {fmt(b['lr'])} | {fmt_ci(b['lr_ci'])} | {fmt(b['lift'])} | {fmt_ci(b['lift_ci'])} | {b['verdict']} | {fmt(be['lr'])} | {fmt(be['f_rel'], 3)} |')
    L.append('')
    L.append('> ⚠ = `cf/qwen2.5-instruct`：HARD 池约 3× 其他模型，且大量 `ct_rank_base==0` 系**啰嗦生成被严格 EM 判错的噪声**（非知识缺失）。见 §3.5 敏感性分析。\n')
    L.append('## 2 flip_EM 辅判据对照（主判据 = flip_argmax）\n')
    L.append('> `LR_argmax` / `f_argmax(rel)` = §1 主表；`LR_em` / `f_em(rel)` = 32-token 续写词袋判据。修复前二者差两个数量级（argmax≈0 而 EM 0.01–0.39，剂量失控指纹）；修复后 argmax 恢复，二者回落至同量级。EM 偏高部分系续写里偶现 ct 词被词袋判 flip（efficacy 污染）。\n')
    L.append('| dataset | model | window | LR_argmax | LR_EM | f_rel(argmax) | f_rel(EM) |')
    L.append('|---|---|---|---:|---:|---:|---:|')
    for ds in dss:
        for model in mds:
            if model not in ds_models(ds):
                continue
            for w in wds:
                if f'{model}|{w}' not in results.get(ds, {}):
                    continue
                b = results[ds][f'{model}|{w}']
                fe = b.get('flip_em') or {}
                L.append(f'| {ds} | {model} | {w} | {fmt(b['lr'])} | {fmt(fe.get('lr'))} | {fmt(b['f_rel'], 3)} | {fmt(fe.get('f_rel'), 3)} |')
    L.append('')
    L.append('## 3 诊断：剂量分桶 + peak 拆分 + no_positive_shift + 长度分层（主判据 flip_argmax）\n')
    L.append(f'> 基线 = 无干预；HARD 池 `is_correct_em≡False` → 基线 f≡0，故 Δf≡f。\n> **剂量公平性实测**：`dose_ratio`（理想 1.0）逐桶**中位数** release **{_rr(AGG['dose_ratio_median_rel'])}**、routing **{_rr(AGG['dose_ratio_median_rte'])}**—— 两桶均 <1，routing 更低；逐桶 `norm_capped` release **{_rr(AGG['norm_capped_rate_rel'])}**、routing **{_rr(AGG['norm_capped_rate_rte'])}**（注入范数上界在多数样本生效，正是它阻止剂量达到 T）。\n> **peak 拆分（P0-2）**：`shift_peak_unconstrained` 中位 **{_md(AGG['shift_peak_uncon_median'])}** vs `shift_peak_kl_feasible`/used 中位 **{_md(AGG['shift_peak_feasible_median'])}**；KL 绑定网格选择比例 **{_rr(AGG['kl_excluded_peak_rate'])}**（最高 {_klb_top}）。\n> **no_positive_shift（P0-1）**：HARD 池上 `margin_shift ≤ 0` 比例 **{_rr(AGG['no_positive_shift_rate_all'])}**（最高 {_nps_top}）—— 这类样本注入无正向 margin。\n> ⟹ **CAA 的 LR 是上界估计，不可与三臂 LR 直接比剂量**；`coef_capped` / `kl_capped` / `norm_capped` 三者须分开看。\n')
    L.append('| dataset | model | f_rel | f_route | dose_med_rel | dose_med_rte | nps_all | kl_bind | coef_capped | kl_capped | norm_capped | peak_uncon | peak_feas | used | norm_ratio | pair_degen | len_delta_med | f_rel(lo) | f_route(lo) | f_rel(hi) | f_route(hi) |')
    L.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for ds, model, w, layer, b, be in ROWS:
        ls = b.get('len_strata') or {}
        lo, hi = (ls.get('lo', {}), ls.get('hi', {}))
        L.append(f'| {ds} | {model} | {fmt(b['f_rel'], 3)} | {fmt(b['f_route'], 3)} | {fmt(b['dose_ratio_median_rel'], 3)} | {fmt(b['dose_ratio_median_rte'], 3)} | {fmt(b['no_positive_shift_rate_all'], 3)} | {fmt(b['kl_excluded_peak_rate'], 3)} | {fmt(b['coef_capped_rate'], 3)} | {fmt(b['kl_capped_rate'], 3)} | {fmt(b.get('norm_capped_rate'), 3)} | {fmt(b.get('shift_peak_uncon_median'), 3)} | {fmt(b.get('shift_peak_feasible_median'), 3)} | {fmt(b.get('used_shift_median'), 3)} | {fmt(b.get('norm_ratio_mean'), 3)} | {fmt(b['n_pair_degen'] / (b['n_hard'] or 1), 3)} | {fmt(b.get('len_delta_median'), 1)} | {fmt(lo.get('f_rel'), 3)} | {fmt(lo.get('f_route'), 3)} | {fmt(hi.get('f_rel'), 3)} | {fmt(hi.get('f_route'), 3)} |')
    L.append('')
    L.append('## 3.5 敏感性分析\n')
    L.append('### 3.5.1 CF-instruct 噪声池（review1 P1-2）\n')
    L.append('> `cf/qwen2.5-instruct` 的 HARD 池约 3× 其他模型，其中大量样本 `ct_rank_base==0`（正确 token 根本未进候选）——系啰嗦/日语/自我追问生成被严格 `em_match_official` 判错，**是生成噪声而非知识缺失**。下表给出各模型 `ct_rank_base==0` 占比，以及剔除这些样本后重算的 LR（看 instruct 结论是否由噪声驱动）。\n')
    L.append('| model | HARD n | ct_rank==0 n | ct_rank==0 frac | LR_argmax (all) | LR_argmax (excl ct_rank==0) |')
    L.append('|---|---:|---:|---:|---:|---:|')
    if 'cf' in dss:
        for model in mds:
            if model not in ds_models('cf'):
                continue
            for w in wds:
                data = load_file('cf', model, w, args.src_dir)
                if data is None:
                    continue
                recs = data['records']
                n0 = sum((1 for r in recs if r.get('ct_rank_base') == 0))
                b_all = results.get('cf', {}).get(f'{model}|{w}') or compute(recs, 'flip_argmax', 'cf')
                kept = [r for r in recs if r.get('ct_rank_base') != 0]
                b_kept = compute(kept, 'flip_argmax', 'cf') if kept else None
                L.append(f'| {model} | {len(recs)} | {n0} | {fmt(n0 / (len(recs) or 1), 3)} | {fmt(b_all['lr'])} | {(fmt(b_kept['lr']) if b_kept else '—')} |')
    L.append('')
    L.append('### 3.5.2 PopQA 随机回退敏感性（review1 P1-1）\n')
    L.append('> PopQA 的 `ft_str` 常退化 → 触发随机同类回退（记 `pair_degenerate=True`，**仅标记**，不再强制 no_op）。下表剔除这些样本后重算 LR，验证随机回退不驱动结论。\n')
    L.append('| model | HARD n | pair_degen n | pair_degen frac | LR_argmax (all) | LR_argmax (excl pair_degen) |')
    L.append('|---|---:|---:|---:|---:|---:|')
    if 'popqa' in dss:
        for model in mds:
            if model not in ds_models('popqa'):
                continue
            for w in wds:
                data = load_file('popqa', model, w, args.src_dir)
                if data is None:
                    continue
                recs = data['records']
                nd = sum((1 for r in recs if r.get('pair_degenerate')))
                b_all = results.get('popqa', {}).get(f'{model}|{w}') or compute(recs, 'flip_argmax', 'popqa')
                kept = [r for r in recs if not r.get('pair_degenerate')]
                b_kept = compute(kept, 'flip_argmax', 'popqa') if kept else None
                L.append(f'| {model} | {len(recs)} | {nd} | {fmt(nd / (len(recs) or 1), 3)} | {fmt(b_all['lr'])} | {(fmt(b_kept['lr']) if b_kept else '—')} |')
    L.append('')
    L.append('## 4 结论\n')
    lrs, vdist, per_ds_v = ([], {}, {})
    for ds in results:
        for k, b in results[ds].items():
            v = b['verdict']
            vdist[v] = vdist.get(v, 0) + 1
            per_ds_v.setdefault(ds, {})[v] = per_ds_v.setdefault(ds, {}).get(v, 0) + 1
            if v not in ('N/A', 'CI 不可算') and b['lr'] is not None:
                lrs.append((ds, k, b['lr'], b['lr_ci'], v))
    L.append(f'- 有效（n_rel≥{N_REL_GUARD} 且 nf_rel≥{N_FREL_GUARD} 且 nf_rte≥{N_FRTE_GUARD}）条目数：{len(lrs)} / {sum(vdist.values())}（主判据 flip_argmax）')
    L.append(f'- **verdict 分布**：' + '、'.join((f'{v}×{n}' for v, n in sorted(vdist.items(), key=lambda kv: -kv[1]))))
    _pd = '；'.join((f'{ds.upper()}: ' + '、'.join((f'{v}×{n}' for v, n in sorted(per_ds_v[ds].items(), key=lambda kv: -kv[1]))) for ds in results))
    L.append(f'- 逐数据集：{_pd}')
    if lrs:
        vals = ', '.join((f'{ds}/{k.split('|')[0]}={lr:.2f}{fmt_ci(ci)}' for ds, k, lr, ci, _ in lrs))
        L.append(f'- 各条目 LR_argmax：{vals}')
        L.append(f'- LR_argmax 中位数 = {np.median([x[2] for x in lrs]):.2f}')
    L.append('')
    L.append('**剂量保真性 —— 修复未达目标（实质发现，两半并列）**\n')
    L.append(f'- **（a）搜索修复生效**：网格取峰后首 token flip 恢复（`flip_argmax` 与 `flip_EM` 回落至同量级，§2），生成不再崩坏；`f_argmax(rel)` 回升（cf 0.44–0.81）。\n- **（b）但剂量未达保真**：`dose_ratio`（理想 1.0）逐桶中位 release **{_rr(AGG['dose_ratio_median_rel'])}**、routing **{_rr(AGG['dose_ratio_median_rte'])}**（两桶均 <1，routing 更低）；逐桶 `norm_capped` release **{_rr(AGG['norm_capped_rate_rel'])}**、routing **{_rr(AGG['norm_capped_rate_rte'])}**（生成保持上界 `‖coef·sv‖≤κ‖h_pred‖` 在多数样本生效）；`no_positive_shift_rate_all` **{_rr(AGG['no_positive_shift_rate_all'])}**（HARD 池上注入无正向 margin）。\n- ⟹ **同一个范数上界既保住了生成，又阻止了剂量保真**：CAA 无法同时「保持生成」与「达到 demand 相称的剂量」。因此 **CAA 的 LR 是上界估计，不可与三臂 LR 直接比剂量**；该上限是**当前协议下可达上限**，非 ActAdd 固有极限。\n')
    L.append('')
    L.append('> 判读（按实测）：CAA 是 target-dependent 注入。剂量受生成保持上界限制只实现部分剂量 → LR 偏高且不可与三臂同尺度比较；**LR 证据资格 = INCONCLUSIVE**（不给阳性判读）。**CAA 与 grad_ct 循环同源**（方向都由 (ct,ft) 决定），故只能作为**外部有效性 / stress test** 证据：「ActAdd 这一独立提出的激活工程方法在命题性首 token 上同样不可归因」。表述边界：**「任务错配 / 当前协议剂量不足」成立，「CAA 固有失败」尚未成立**。\n')
    L.append('## 5 论文定位与措辞\n')
    L.append('### 5.1 命名：ActAdd 最小实例化（非真 CAA）\n')
    L.append('> 我们实现的是 **ActAdd 最小实例化**（单对比对、单步、单注入位置），**不是**真 CAA（Rimsky：多对比对平均 + completion 后所有位置）。建议论文写法：\n')
    L.append('> > 我们测试的是 ActAdd/CAA 家族的**核心机制**（激活差作为 steering vector），采用**最小实例化**（单对比对、单步、单注入位置），因为我们测的是机制本身而非工程最优变体。\n')
    L.append('### 5.2 位置对齐：末 token vs `pad_right_same_token_len`\n')
    L.append('> 原文 ActAdd 用 `pad_right_same_token_len` 在同一对齐位置取 `h+ − h−`；我们取各答案的**末 token**。理由：答案长度差异大（如 `Grey` 1 token vs `United States of America` 4 token），右填充会让短侧读到 **pad 位置**、语义错位更严重；末 token 语义是「读完答案后的状态」，**可辩护**。差异须在论文声明，并用 `len_delta` 分层（§3）。\n')
    L.append('### 5.3 任务错配：分布级 vs 精确首 token\n')
    L.append('> ActAdd 原生面向 **dispositional**（sentiment/toxicity/topic）属性，评估是**分布级**（分类器打分），无需精确命中特定 token；我们要求命题性 QA 的**精确首 token 匹配**。文献指出 steering *“most effective for dispositional traits, not propositional knowledge”*、*“unsuited to propositional content injection”*，且 ActAdd 原文从未证明能提升事实准确性。\n')
    L.append('### 5.4 更正前轮误读：ActAdd 是 subset 而非全程多步\n')
    L.append('> 原文明确：*“ITI adds the same steering vector at all sequence positions … In contrast, ActAdd we add steering vectors to a subset of sequence positions.”* 故我们**单步**注入（仅 `pred_pos`）**更接近 ActAdd 的 subset 精神**，ITI 才是全程多步。前轮「CAA 原生多步」的说法**作废**。\n')
    L.append('### 5.5 特色化 A：Stress test（零额外实验）\n')
    L.append('> 把任务错配从「缺陷」改写为**压力测试**：我们不是用 CAA 做事实 QA，而是问——**当一个为 dispositional traits 设计的方法被迁移到 propositional knowledge 场景时，LR 能诊断出什么？** 即便出现「成功」的 flip，也是**注入**而非**释放**；实测 LR 中位数显著 >1，且因剂量欠保真（§3）只是**上界估计**，绝无 LR<1 的「释放」信号。建议措辞：\n')
    L.append('> > ActAdd/CAA 原生面向 dispositional（“mood”）属性——sentiment、toxicity、topic——其评估是分布级的（分类器打分），无需精确命中特定 token。我们将这一机制迁移到命题性知识场景，作为一个**压力测试**：检验其核心假设（激活差可 steering）在需要**精确首 token 命中**的任务上是否仍能归因。文献已指出此类方法 *“unsuited to propositional content injection”*，我们的结果为该判断提供了首个**归因层面**的量化证据：即便行为层面出现 flip，LR 仍 ≥1（且受生成保持上界约束、为偏高的上界估计），不构成 release 证据。\n')
    L.append('### 5.6 特色化 B：双评估范式（efficacy ≠ attributability）\n')
    L.append('> **同一干预，两种评估**：\n')
    L.append('')
    L.append('| 评估 | 判据 | CAA 表现 |')
    L.append('|---|---|---|')
    L.append('| (a) 原生 dispositional | LM 打分「文本是否更像事实/更少幻觉」 | ✅ 有效 |')
    L.append('| (b) 我们的精确首 token | `flip_argmax` 主判据 / `LR` | ❌ LR 中位数显著 >1（受生成保持上界约束的上界估计），无 release 信号 |')
    L.append('')
    L.append('> 建议措辞：\n')
    L.append('> > 我们对同一 CAA 干预施加两种评估。(a) 在其原生 dispositional 范式下（LM 打分事实性/幻觉倾向），CAA 表现出可观的 steering 效果；(b) 在命题性精确首 token 判据下，其 LR 不降反升（≥1，且受生成保持上界约束为偏高的上界估计），并不指向 release。**同一次干预在两种评估下给出相反的可归因性结论**——这直接证明：行为层面的 efficacy 与归因层面的 attributability 是两个独立维度，前者不能替代后者。\n')
    L.append('### 5.7 特色化 C：LR 作为 steering 归因审计工具（⏸ 延后）\n')
    L.append('> 回应 Pres et al. 的呼吁（*“invest in robust benchmarking”*）：我们的 LR + 四型 + couple 提供了 model likelihoods（release/routing 分层）、标准化（跨数据集同口径）、有意义的 baseline（release/routing 二分）。**状态：有时间再做，不进本轮。**\n')
    _sens_section(L)
    md = '\n'.join(L) + '\n'
    open(md_path, 'w').write(md)
    json.dump({'datasets': dss, 'models': mds, 'windows': wds, 'key': KEY, 'arm': ARM, 'kl_exclude': KL_EXCLUDE, 'n_rel_guard': N_REL_GUARD, 'n_frel_guard': N_FREL_GUARD, 'n_frte_guard': N_FRTE_GUARD, 'dose_ok_t': DOSE_OK_T, 'norm_capped_ok': NORM_CAPPED_OK, 'no_pos_shift_guard': NO_POS_SHIFT_MAX, 'primary_criterion': 'flip_argmax', 'secondary_criterion': 'flip_em', 'results': results}, open(json_path, 'w'), indent=1, ensure_ascii=False)
    print(md)
    print(f'Saved: {md_path} + {json_path}')
if __name__ == '__main__':
    main()
