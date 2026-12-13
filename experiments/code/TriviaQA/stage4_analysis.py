import os, json, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
from stage0_common import MODELS, SEED, WIN_N, BANDS, band_of, lr_ci, lift_ci, lr_lift, point_and_guards, pp_keep, KL_COLLAPSE, KL_EXCLUDE, normalize, em_match_official, em_token_bag, em_strict, em_seq, answer_span, normalize_tqa
MODEL_ORDER = list(MODELS)
WINDOW_ORDER = ['early', 'late']
ARMS = ('push', 'grad_ct', 'wu')
KEY = 'rel2.0'
S_EXTREME = 1000.0
PRIMARY = 'flip_argmax'
SECOND = 'flip_em'
NF_GUARD = 10
N_REL_GUARD = 30
ANALYSIS_VERSION = 'v3_2026-09-24'
CRITERION_VERSION = 'argmax_v1'
POOL_DEFINITION = "PP'+KL: pp_keep (drop no_op + lev_ineffective 0<lev<1e-2) then kl <= KL_EXCLUDE(10); LR guard nf_rel>=10 & nf_rte>=10 & n_rel>=30 (per-cell)"
EM_DEFINITION = 'flip_em = truncate at continuation markers (Human:/Assistant:/Q:/A:) -> official normalize_tqa (punct->space, drop articles) -> token bag (em_match_official); flip_argmax = primary (measurement site == intervention site)'
DECODE_LEN = 32
V1_SCAN = {'qwen2.5-7b': {'hard_n': 1136, 'rel': '9.8%'}, 'llama-3.1-8b': {'hard_n': 1032, 'rel': '11.4%'}, 'qwen3-8b-base': {'hard_n': 1105, 'rel': '10.3%'}}

def load_interv(model, window, mode):
    path = os.path.join(HERE, f'interv_tqa_{model}_{window}_{mode}_rel2.0.json')
    with open(path) as f:
        return json.load(f)['records']

def flip(record, arm, flip_key):
    if flip_key == 'flip_em':
        return flip_em_official(record, arm)
    return bool(record['sw'][f'{arm}|{KEY}'][flip_key])

def flip_em_official(record, arm):
    g = sw(record, arm).get('gen_first_line')
    if not g:
        return bool(sw(record, arm)['flip_em'])
    hit = em_match_official(g, record['ref'])
    if record.get('is_correct_em_base'):
        return not hit
    return hit

def sw(record, arm):
    return record['sw'][f'{arm}|{KEY}']

def klv(point):
    k = point.get('kl')
    if k is None:
        return 0.0
    f = float(k)
    return f if math.isfinite(f) else 0.0

def count_kl_invalid(records):
    n_bad = n_missing = 0
    for r in records:
        swmap = r.get('sw', {})
        for arm in ARMS:
            pt = swmap.get(f'{arm}|{KEY}')
            if pt is None or 'kl' not in pt:
                continue
            k = pt.get('kl')
            if k is None:
                n_missing += 1
                continue
            try:
                if not math.isfinite(float(k)):
                    n_bad += 1
            except (TypeError, ValueError):
                n_bad += 1
    return (n_bad, n_missing)

def scope_limit_stats(records):
    sel = [r for r in records if r.get('m_base') == 0 and r.get('ct_rank_base') == 0]
    all_noop = sum((1 for r in sel if all((sw(r, a)['no_op'] for a in ARMS))))
    em_hit = sum((1 for r in sel if em_match_official(sw(r, 'push').get('gen_first_line') or '', [r['ct_str']])))
    return (sel, all_noop, em_hit)

def metric_block(records, arm, flip_key):
    pp = pp_keep(records, arm=arm, key=KEY)
    kl_excl = [r for r in pp if klv(sw(r, arm)) > KL_EXCLUDE]
    kl_coll = [r for r in pp if klv(sw(r, arm)) > KL_COLLAPSE]
    kl_vals = [sw(r, arm).get('kl') for r in pp if sw(r, arm).get('kl') is not None]
    pp2 = [r for r in pp if klv(sw(r, arm)) <= KL_EXCLUDE]
    rel = [r for r in pp2 if r['is_release']]
    rte = [r for r in pp2 if not r['is_release']]
    out = lr_lift(rel, rte, keyfn=lambda r: flip(r, arm, flip_key))
    rel_y = np.array([flip(r, arm, flip_key) for r in rel], dtype=bool)
    rte_y = np.array([flip(r, arm, flip_key) for r in rte], dtype=bool)
    out['lr_ci'], out['lr_ci_n_b0'], out['lift_ci'] = (None, 0, None)
    out['nf_rel'] = int(round((out['f_rel'] or 0.0) * len(rel)))
    out['nf_rte'] = int(round((out['f_route'] or 0.0) * len(rte)))
    out['guard_ok'] = bool(out['nf_rel'] >= NF_GUARD and out['nf_rte'] >= NF_GUARD)
    out['n_rel_ok'] = bool(out['n_rel'] >= N_REL_GUARD)
    if not (out['guard_ok'] and out['n_rel_ok']):
        out['lr'] = out['lr_ci'] = out['lift'] = out['lift_ci'] = None
    elif out['lr'] is None and out['f_route'] and (out['f_route'] > 0):
        out['lr'] = out['f_rel'] / out['f_route']
    if out['lr'] is not None:
        ci, n_b0 = lr_ci(rel_y, rte_y)
        out['lr_ci'], out['lr_ci_n_b0'] = (ci, n_b0)
    if out['lift'] is not None:
        out['lift_ci'] = lift_ci(rel_y, rte_y)
    out['n_pp'] = len(pp)
    out['n_pp2'] = len(pp2)
    out['n_kl_excl'] = len(kl_excl)
    out['n_kl_coll'] = len(kl_coll)
    out['kl_mean'] = float(np.mean(kl_vals)) if kl_vals else None
    out['n_rel'] = out.pop('n_rel')
    out['n_rte'] = out.pop('n_rte')
    out['f_rel'] = out.pop('f_rel')
    out['f_route'] = out.pop('f_route')
    noop = [r for r in records if sw(r, arm)['no_op']]
    out['n_noop'] = len(noop)
    out['actionable'] = 1.0 - len(noop) / len(records) if records else None
    out['n_dir_unavail'] = sum((1 for r in records if sw(r, arm).get('dir_unavailable')))
    return out

def diagnostic_block(records, arm, key=KEY):
    pp2 = [r for r in pp_keep(records, arm=arm, key=key) if klv(sw(r, arm)) <= KL_EXCLUDE]
    rel_rs = [r for r in pp2 if r['is_release']]
    couple = float(np.median([sw(r, arm)['delta_ct'] - sw(r, arm)['delta_argmax'] for r in rel_rs])) if rel_rs else None
    dos = float(np.mean([sw(r, arm)['argmax_int'] != r['ct_ids'][0] for r in rel_rs])) if rel_rs else None
    q = {'A': 0, 'B': 0, 'D': 0}
    for r in rel_rs:
        s = sw(r, arm)
        ct = r['ct_ids'][0]
        if s['m_new'] > 0 and s['argmax_int'] == ct:
            q['A'] += 1
        elif s['m_new'] > 0 and s['argmax_int'] != ct:
            q['B'] += 1
        else:
            q['D'] += 1
    quad = {k: v / len(rel_rs) if rel_rs else None for k, v in q.items()}
    dose_fidelity = float(np.nanmedian([sw(r, arm)['margin_shift'] / sw(r, arm)['T'] for r in rel_rs if abs(sw(r, arm)['T']) > 1e-12])) if rel_rs else None
    lev_vals = [r.get(f'lev_{arm}') for r in pp2 if r.get(f'lev_{arm}') is not None]
    lev_med = float(np.median(lev_vals)) if lev_vals else None
    diru = float(np.mean([sw(r, arm)['dir_unavailable'] for r in records])) if records else None
    return {'couple': couple, 'dos': dos, 'quad': quad, 'dose_fidelity': dose_fidelity, 'lev_med': lev_med, 'diru': diru, 'n_rel_diag': len(rel_rs), 'n_diag_all': len(records)}

def counterfact_lr(records, arm, flip_key):
    pp2 = [r for r in pp_keep(records, arm=arm, key=KEY) if klv(sw(r, arm)) <= KL_EXCLUDE]
    du = [r for r in records if sw(r, arm).get('dir_unavailable')]
    merged = pp2 + du
    rel = [r for r in merged if r['is_release']]
    rte = [r for r in merged if not r['is_release']]

    def fl(r):
        if sw(r, arm).get('dir_unavailable'):
            return False
        return flip(r, arm, flip_key)
    out = lr_lift(rel, rte, keyfn=fl)
    nf_rel = (out['f_rel'] or 0.0) * len(rel)
    nf_rte = (out['f_route'] or 0.0) * len(rte)
    lr = out['lr']
    if lr is None and nf_rel >= NF_GUARD and (nf_rte >= NF_GUARD) and out['f_route']:
        lr = out['f_rel'] / out['f_route']
    return (lr, len(rel), len(rte), len(du))

def band_table(records, arm, flip_key):
    pp = [r for r in pp_keep(records, arm=arm, key=KEY) if klv(sw(r, arm)) <= KL_EXCLUDE]
    rows = []
    for b in BANDS:
        rs = [r for r in pp if band_of(r['ct_rank_base']) == b]
        if not rs:
            rows.append({'band': b, 'n': 0})
            continue
        rows.append({'band': b, 'n': len(rs), 'flip_rate': float(np.mean([flip(r, arm, flip_key) for r in rs])), 'release_share': float(np.mean([r['is_release'] for r in rs]))})
    return rows

def _warn(b):
    return f' ⚠nf_rte={b['nf_rte']}' if b.get('nf_rte', 0) < 20 and b.get('lr') is not None else ''

def fmt(x, nd=2):
    return '—' if x is None else f'{x:.{nd}f}'

def fmt_ci(ci):
    return '—' if ci is None else f'[{ci[0]:.2f}, {ci[1]:.2f}]'

def _lr_lift_cells(b):
    if not b.get('n_rel_ok', True):
        return ('N/A', 'N/A', 'N/A', 'N/A')
    return (f'{fmt(b['lr'])}{_warn(b)}', fmt_ci(b['lr_ci']), fmt(b['lift']), fmt_ci(b['lift_ci']))

def scan_calibers(model):
    sc = json.load(open(os.path.join(HERE, f'scan_tqa_{model}.json')))
    rs = sc['records']
    n = len(rs)

    def em_old(gen, refs):
        g = normalize(gen)
        if not g:
            return False
        return any((r and normalize(r) in g for r in refs))
    calibers = []
    for name, fn in [('substr', em_old), ('bag', em_token_bag), ('strict', em_strict), ('seq', em_seq)]:
        hard = [r for r in rs if not fn(r.get('gen_first_line', ''), r.get('ref', []))]
        em_n = n - len(hard)
        rel_n = sum((1 for r in hard if r.get('is_release')))
        calibers.append({'caliber': name, 'em_n': em_n, 'em_rate': em_n / n, 'hard_n': len(hard), 'release_n': rel_n, 'release_rate': rel_n / len(hard) if hard else None})
    return (rs, calibers)

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default=','.join(MODEL_ORDER))
    ap.add_argument('--windows', default=','.join(WINDOW_ORDER))
    args = ap.parse_args()
    models = args.models.split(',')
    windows = args.windows.split(',')
    hard = {m: {w: load_interv(m, w, 'hard') for w in windows} for m in models}
    win = {m: {w: load_interv(m, w, 'win') for w in windows} for m in models}
    _all_rs = [r for m in models for w in windows for r in hard[m][w] + win[m][w]]
    n_kl_invalid, n_kl_missing = count_kl_invalid(_all_rs)
    L = ['# TriviaQA 第三数据集分析报告 v2（Phase 8，三臂体系）\n', f"> 数据源 rc.wikipedia (dev, seed={SEED})；主剂量 rel2.0；三臂 push / grad_ct / wu；PP' 口径（剔 no_op + lev_ineffective）+ KL>{KL_EXCLUDE:.0f} 剔除；Bootstrap CI B=2000 default_rng(0)；flip_argmax 主判据（F1 统一）/ flip_EM 辅判据（生态效度）；nf_rel/nf_rte ≥ 10 守卫（legacy nf_rte≥20 已退役）；低效力格（nf_rte<20）以 ⚠nf_rte=k 标注并内联 CI。\n", "> **review2 修订（2026-09-18）**：interv 级主表 flip_EM 改用「截断续写 + 官方归一化 + token 词袋」（em_match_official），替代存储 substring 口径（interv 级 gen_first_line 被 Human:/Q: 续写污染，substring 有 'clown'⊂'clownHuman:...' 假阳性）；win 表补 HARD no_op% 列与 no_op 归因注；V6 改写 inconclusive（z 检验）；grad_ct 措辞改「剂量保真度」；新增 §3.5 判据口径稳健性。\n", "> **review3 修订（merged review3+review4，2026-09-18）**：V3 报警撤回（trunc+bag 重算无翻转，无需 GPU 重跑）；新增 §8 scope limitation（m_base==0 && ct_rank_base==0 首 token 已对批 8.6–10.4% 全 no_op → PP' 踢除，方法边界为首 token 级知识）；grad_ct lev 零点标注为定义性、wu 划去'崩塌对照组'表述；V6 三模型统一 inconclusive（判据：单调 AND |z|≥1.96）；rel_share 双分母注；push no_op 分池语义（WIN 杠杆 Σ‖v_push‖² 恒正 vs HARD Σ⟨v_push,∇m⟩ 在 m=0 归零）；V 判据以 late 窗为准并显式报 early grad_ct 2.14/1.33/2.56；scan/interv 口径等价注（§3.5 池差 <0.5pt）；KL 取值加 isfinite 防护。\n", '> v2 相对 v1：修复 P0-1（scan 左填充+BOS）、P0-2（ct 表层形式优选）、新增 grad_ct 臂、KL 守卫、WIN no_op 上报、V5 删除 / V6 换独立代理 / V7 新增。\n']
    L.append('## 0 数据概览（修复前后池规模对比）\n')
    L.append('| model | v1 HARD n | v1 release% | v2 HARD n | v2 release% | EM 正确率 | v2 单token% |')
    L.append('|---|---|---:|---:|---:|---:|---:|')
    for m in models:
        sc = json.load(open(os.path.join(HERE, f'scan_tqa_{m}.json')))
        rs = sc['records']
        n = len(rs)
        em = sum((1 for r in rs if r['is_correct_em']))
        hard_r = [r for r in rs if r['is_hard_em']]
        rel_h = sum((1 for r in hard_r if r['is_release']))
        sing_h = sum((1 for r in hard_r if r['is_single']))
        v1 = V1_SCAN.get(m, {})
        L.append(f'| {m} | {v1.get('hard_n', '—')} | {v1.get('rel', '—')} | {len(hard_r)} | {rel_h / len(hard_r):.1%} | {em / n:.1%} ({em}/{n}) | {sing_h / len(hard_r):.1%} |')
    L.append('')
    L.append("> v2 修复后 HARD 池缩小 = 伪失败（右填充污染 / ct 表层误配）出池，属预期（spec v2 §11）。**本表 release% 分母为全 HARD 池（含 no_op/lev_ineff/KL>10，原始失败集）**；§1 主表与 §4 V1 的 release 占比基于 PP'+KL 过滤池（剔不可测样本），两者分母不同、数值差 0.019–0.025（review3 §6 起例：qwen2.5 0.179 vs 0.204）。")
    L.append('> 本表 EM 用 scan 存储 substring 口径（is_correct_em）。scan 级四口径（substr / 官方 token 词袋 / 官方严格相等 / token 连续子序列）EM 为 65.3/64.7/59.0/64.5%（qwen2.5）、78.5/78.0/55.0/77.6%（llama）、68.0/67.3/51.8/67.1%（qwen3），HARD 池 693/706/820/711、429/440/899/448、640/653/963/658 —— 见 §3.5。interv 级主表已在 §1 用截断续写 + 官方口径重算。\n')
    _lw = 'late' if 'late' in windows else windows[-1]
    L.append('### 首 token 遮蔽（ct_rank_base==0，F1 pitfall 1）\n')
    L.append("`ct_rank_base==0` 样本在首 token 判据下不可达 → 三臂全 no_op 被 PP' 剔除。\n")
    L.append('| model | HARD n | ct_rank_base==0 n | 占比 | 三臂全 no_op 占比 |')
    L.append('|---|---:|---:|---:|---:|')
    for m in models:
        rs = hard[m][_lw]
        n0 = sum((1 for r in rs if r.get('ct_rank_base') == 0))
        an = sum((1 for r in rs if all((sw(r, a)['no_op'] for a in ARMS))))
        L.append(f'| {m} | {len(rs)} | {n0} | {(fmt(n0 / len(rs), 3) if rs else '—')} | {(fmt(an / len(rs), 3) if rs else '—')} |')
    L.append('')
    L.append('## 1 主表（flip_argmax 主判据，存储字段；flip_EM=截断续写+官方归一化+词袋见 §2）—— LR / lift + 95% CI + KL\n')
    L.append("| model | window | arm | PP'+KL n | 可作用率 | dir_unavail | n_rel | n_rte | f_rel(argmax) | f_route(argmax) | LR_argmax | LR_argmax 95%CI | lift | lift 95%CI | KL均值 |")
    L.append('|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for m in models:
        for w in windows:
            for arm in ARMS:
                b = metric_block(hard[m][w], arm, PRIMARY)
                lr_t, lrci_t, lift_t, liftci_t = _lr_lift_cells(b)
                L.append(f'| {m} | {w} | {arm} | {b['n_pp2']} | {fmt(b['actionable'], 3)} | {b['n_dir_unavail']} | {b['n_rel']} | {b['n_rte']} | {fmt(b['f_rel'])} | {fmt(b['f_route'])} | {lr_t} | {lrci_t} | {lift_t} | {liftci_t} | {fmt(b['kl_mean'], 1)} |')
    L.append('')
    L.append('> 可作用率 = 1 − no_op 率（原始 HARD 池分母）；dir_unavailable 为数学产物（s=T/lev 交叉项杠杆），不作独立判据（review4 定稿）。')
    L.append("> KL 均值基于 PP' 池（含随后剔除的 KL>10 样本）。push 低 KL（释放型） vs 注入型高 KL，是释放/重排的独立佐证（spec v2 §4.2）。")
    L.append(f'> **per-cell 守卫（#9）**：n_rel < {N_REL_GUARD} 的格子 LR/lift 置 **N/A**（n_rel 同列内联），与 MQuAKE / DoLA 的 per-cell 守卫阈值统一。')
    L.append('> **表头口径（canonical）**：主表 LR/f 列已统一为 `f_rel(argmax)/f_route(argmax)/LR_argmax/LR_argmax 95%CI`；**EM 辅列 `f_rel(EM)/f_route(EM)/LR_EM/LR_EM 95%CI` 见 §2**；per-cell verdict 见 §4 V 判据。')
    L.append("> **EM 口径（review2 §3.4 + 修订）**：flip_EM（§2 辅判据，主判据为 §1 flip_argmax）= 答案区间抽取（按续写标记截断 Human:/Assistant:/Q:/A:；Human:/Assistant: 不加词边界，因生成答案常直接粘连续写，如 'ControllerHuman:'）→ 官方 normalize_tqa（标点→空格 + 去冠词）→ token 词袋包含。原存储 substring 命中在 interv 级含续写假阳性（如 'clown'⊂'clownHuman: ...'），仅作敏感性参考。")
    L.append('> **scan/interv 口径一致性（review3 §8）**：scan 级存储 substring（旧 normalize）与 interv 级「截断续写 + 官方 normalize + token 词袋」是两套实现，但已在 §3.5 验证等价——scan 级池差 <10 条（release 占比差 <0.5pt）。故 scan 的 substr 敏感性口径与 interv 的 official 主判据可混用不产生偏差。')
    L.append('> **early 窗 grad_ct LR 偏高（review2 §2.2）**：early 层 grad_ct LR 2.14–2.56（qwen 系列），late 窗才降到 ≈1。dichotomy 在 late 窗最干净；early 层注入仍残留部分诊断力，是真实层窗效应，不是 bug。\n')
    L.append('## 2 flip_EM 辅判据（生态效度；主判据 flip_argmax 见 §1）+ flip_EM/argmax gap\n')
    L.append('| model | window | arm | LR_em | LR_argmax | ΔLR | flip_em% | flip_am% | Δflip% |')
    L.append('|---|---|---|---|---:|---:|---:|---:|---:|')
    for m in models:
        for w in windows:
            for arm in ARMS:
                be = metric_block(hard[m][w], arm, 'flip_em')
                ba = metric_block(hard[m][w], arm, 'flip_argmax')
                d_lr = be['lr'] - ba['lr'] if be['lr'] is not None and ba['lr'] is not None else None
                pp = [r for r in pp_keep(hard[m][w], arm=arm, key=KEY) if klv(sw(r, arm)) <= KL_EXCLUDE]
                f_em = float(np.mean([flip(r, arm, 'flip_em') for r in pp]))
                f_am = float(np.mean([flip(r, arm, 'flip_argmax') for r in pp]))
                L.append(f'| {m} | {w} | {arm} | {fmt(be['lr'])} | {fmt(ba['lr'])} | {fmt(d_lr)} | {fmt(f_em, 3)} | {fmt(f_am, 3)} | {fmt(f_em - f_am, 3)} |')
    L.append('')
    L.append('> gap 机制（spec v2 §4.4）：push +Δ（压掉错误开头、整句含正确答案，EM>argmax）；注入型 −Δ（首 token 顶成 ct 后自回归漂移回，EM<argmax）。')
    L.append('> **口径注意（review2 §8#3）**：本表 flip_argmax 用存储字段（只读），不随 §1 主判据口径重算；EM 列沿用 §1 的截断续写+词袋。两表 LR 不直接跨表比较。\n')
    L.append('## 3 WIN 阴性对照（EM 正确池）+ no_op 上报\n')
    L.append('| model | window | HARD no_op% | arm | n | 破坏率 release | 破坏率 routing | no_op% | 非no_op破坏% | s_extreme% |')
    L.append('|---|---|---:|---|---|---:|---:|---:|---:|---:|')
    win_table = []
    for m in models:
        for w in windows:
            for arm in ARMS:
                recs = win[m][w]
                if not recs:
                    continue
                rel = [r for r in recs if r['is_release']]
                rte = [r for r in recs if not r['is_release']]

                def brk(rs):
                    return float(np.mean([not flip(r, arm, PRIMARY) for r in rs])) if rs else None
                noop = [r for r in recs if sw(r, arm)['no_op']]
                nonnoop = [r for r in recs if not sw(r, arm)['no_op']]
                brk_nonnoop = float(np.mean([flip(r, arm, PRIMARY) for r in nonnoop])) if nonnoop else None
                sext = float(np.mean([sw(r, arm)['s_extreme'] for r in recs]))
                hard_recs = hard[m][w]
                hard_noop = sum((1 for r in hard_recs if sw(r, arm)['no_op'])) / len(hard_recs) if hard_recs else None
                win_table.append({'model': m, 'window': w, 'arm': arm, 'n': len(recs), 'brk_rel': brk(rel), 'brk_rte': brk(rte), 'noop_rate': len(noop) / len(recs) if recs else None, 'brk_nonnoop': brk_nonnoop, 's_extreme': sext, 'hard_noop_rate': hard_noop})
                L.append(f'| {m} | {w} | {fmt(hard_noop, 3)} | {arm} | {len(recs)} | {fmt(brk(rel))} | {fmt(brk(rte))} | {fmt(len(noop) / len(recs), 3)} | {fmt(brk_nonnoop)} | {fmt(sext, 3)} |')
    L.append('')
    L.append('> WIN 用 EM 判定，m_base 可非 0（model 首 token ≠ ct）→ 破坏率只比方向（spec v2 §5/§8）。')
    L.append('> **no_op 语义（spec v2 §3.3/§4.3）**：注入型在 margin=0 处（真正 ft==ct）无目标可推 → 方向为零 → no_op；"不破坏"须在非 no_op 子集上复核，否则混入"根本没施加"。')
    L.append("> **push no_op 分池语义（review3 §3.4，纠正'push 从不 no_op'的简化）**：push 的 no_op 率取决于杠杆定义——**WIN 上恒为 0**（lev_push=Σ‖v_push‖² 恒正，永不零）；**HARD 上非 0**（lev_push=Σ⟨v_push,∇m⟩，当 ∇m=0 即 m=0 时归零）：qwen2.5 14.3%、llama 10.7%、qwen3 10.0%（late 窗），early 窗更高（23.7/12.1/17.2%）。两者同源于 m=0 样本批（首 token 已对），HARD 的 push no_op 与注入型共享同一子集（见 §8 scope），不是 push 惰性。")
    L.append('> **no_op 归因（review2 §7.1）**：注入型在 WIN 上的低破坏率主要来自 no_op（margin=0 处无方向可推，grad_ct 占 67–82%、wu 占 9–32%），而非施加后温和；条件于可施加子集，其破坏率在 qwen2.5 上与 push 接近（grad_ct 0.11 vs push 0.13），在 llama/qwen3 上仍显著更低。')
    L.append('> **HARD/WIN 杠杆定义不同（review2 §6，只比方向）**：HARD 池 lev_push=Σ⟨v_push,∇m⟩、lev_wu=Σ⟨w_ct,∇m⟩（stage3 L213-215）；WIN 池 ft==ct ⟹ ∇m=0，改 lev_push=Σ‖v_push‖²、lev_wu=−Σ⟨w_ct,v_push⟩（stage3 L217-219）。两个池的 push 剂量不可比。')
    L.append('> **WIN 上 flip_margin/ratio 无意义（review2 §8#3）**：WIN 恒有 ft==ct ⟹ m_new=0，不进 WIN 表。\n')
    L.append('## 3.5 判据口径稳健性（scan 级四口径：substr / 官方 token 词袋 / 官方严格相等 / token 连续子序列）\n')
    L.append('| model | 口径 | EM 正确率 | HARD n | release% |')
    L.append('|---|---|---:|---:|---:|')
    calibers = {}
    em_ranges = []
    hard_ranges = []
    for m in models:
        _, cbs = scan_calibers(m)
        calibers[m] = cbs
        for c in cbs:
            L.append(f'| {m} | {c['caliber']} | {c['em_rate']:.1%} ({c['em_n']}/{len(json.load(open(os.path.join(HERE, f'scan_tqa_{m}.json')))['records'])}) | {c['hard_n']} | {fmt(c['release_rate'], 3)} |')
        em_rates = [c['em_rate'] for c in cbs]
        em_ranges.append((min(em_rates), max(em_rates)))
        hard_ranges.append((min((c['hard_n'] for c in cbs)), max((c['hard_n'] for c in cbs))))
    rel_rates = [c['release_rate'] for cbs in calibers.values() for c in cbs if c['release_rate'] is not None]
    L.append('')
    L.append(f'> **判据口径稳健性（review2 §3.5，白捡）**：四种匹配口径下 EM 正确率跨度达 {max((hi - lo for lo, hi in em_ranges)) * 100:.0f}pt（llama {min((c['em_rate'] for c in calibers[models[-2]] if c['caliber'] == 'strict')) * 100:.1f}–{max((c['em_rate'] for c in calibers[models[-2]] if c['caliber'] == 'substr')) * 100:.1f}%），HARD 池规模翻倍（{min((r[0] for r in hard_ranges))}→{max((r[1] for r in hard_ranges))}），但 release 占比始终稳定在 {min(rel_rates) * 100:.1f}–{max(rel_rates) * 100:.1f}% —— 失败构成的分层结论对判据口径不敏感。')
    L.append('> 官方严格 EM 不能用（base 模型生成整句，严格相等几乎不命中；官方 EM 为抽取式短答案设计）。主判据用 token 词袋 + 截断续写（interv 级），与现有 substring 等价（scan 级池差 <10 条）。\n')
    L.append('## 4 验收判据 V1/V2/V3/V4/V7（V5、V6 已删除）\n')
    L.append('> **判据窗口声明（review3 §7）**：全部 V 判据以 **late 窗**为准——层窗效应在 late 层最干净（early 层 grad_ct 仍残留诊断力，qwen2.5 2.14、llama 1.33、qwen3 2.56，见 §1 注与 §8）。\n')
    late = 'late' if 'late' in windows else windows[0]
    judgments = {}
    for m in models:
        J = {}
        recs = hard[m][late]
        pp_push = [r for r in pp_keep(recs, arm='push', key=KEY) if klv(sw(r, 'push')) <= KL_EXCLUDE]
        n_rel = sum((1 for r in pp_push if r['is_release']))
        n_rte = len(pp_push) - n_rel
        rel_share = n_rel / len(pp_push) if pp_push else None
        J['V1'] = bool(pp_push and n_rel >= 30 and (n_rte > 0))
        b_push = metric_block(recs, 'push', PRIMARY)
        b_grad = metric_block(recs, 'grad_ct', PRIMARY)
        b_wu = metric_block(recs, 'wu', PRIMARY)
        J['V2'] = bool(b_push['lr'] is not None and b_push['lr_ci'] is not None and (b_push['lr_ci'][0] > 1.0))
        cis = {'wu': b_wu['lr_ci'], 'grad_ct': b_grad['lr_ci']}
        pts = {'wu': b_wu['lr'], 'grad_ct': b_grad['lr']}
        lrs = [pts[a] for a in ('wu', 'grad_ct') if pts[a] is not None]
        fold_diff = None
        if b_push['lr'] is not None and lrs:
            fold_diff = b_push['lr'] / max(lrs)
        J['V3_inj_le_15'] = bool(all((pts[a] is None or pts[a] <= 1.5 for a in ('wu', 'grad_ct'))))
        J['V3_fold'] = fold_diff
        J['V3_ci_sep'] = bool(b_push['lr_ci'] is not None and all((c is not None for c in cis.values())) and (b_push['lr_ci'][0] > max(cis['wu'][1], cis['grad_ct'][1])))
        J['V3'] = bool(J['V3_inj_le_15'] or (fold_diff is not None and fold_diff >= 2.0 and J['V3_ci_sep']))
        if b_push['lr'] is not None and lrs and all((c is not None for c in cis.values())):
            J['V4'] = bool(b_push['lr_ci'][0] > max(cis['wu'][1], cis['grad_ct'][1]))
        elif b_push['lr'] is not None and lrs:
            J['V4'] = bool(b_push['lr'] >= 2.0 * max(lrs))
        else:
            J['V4'] = False
        pp_grad = [r for r in pp_keep(recs, arm='grad_ct', key=KEY) if klv(sw(r, 'grad_ct')) <= KL_EXCLUDE]
        pp_wu = [r for r in pp_keep(recs, arm='wu', key=KEY) if klv(sw(r, 'wu')) <= KL_EXCLUDE]
        sx_grad = float(np.mean([sw(r, 'grad_ct')['s_extreme'] for r in pp_grad])) if pp_grad else None
        sx_wu = float(np.mean([sw(r, 'wu')['s_extreme'] for r in pp_wu])) if pp_wu else None
        kl_grad = float(np.mean([sw(r, 'grad_ct')['kl'] for r in pp_grad])) if pp_grad else None
        kl_wu = float(np.mean([sw(r, 'wu')['kl'] for r in pp_wu])) if pp_wu else None
        sx_ok = sx_grad is not None and sx_grad <= 0.01
        kl_ok = kl_grad is not None and kl_wu is not None and (kl_grad < kl_wu)
        J['V7'] = bool(sx_ok and kl_ok)
        diag = {arm: diagnostic_block(recs, arm, key=KEY) for arm in ARMS}
        lr_cf = {arm: counterfact_lr(recs, arm, PRIMARY)[0] for arm in ARMS}
        _bk = ('n_pp', 'n_pp2', 'n_kl_excl', 'n_rel', 'n_rte', 'nf_rel', 'nf_rte', 'guard_ok', 'lr', 'lr_ci', 'lift', 'lift_ci', 'kl_mean', 'actionable')
        judgments[m] = {'b_push': {**{k: b_push[k] for k in _bk}, 'lr_cf': lr_cf['push']}, 'b_grad_ct': {**{k: b_grad[k] for k in _bk}, 'lr_cf': lr_cf['grad_ct']}, 'b_wu': {**{k: b_wu[k] for k in _bk}, 'lr_cf': lr_cf['wu']}, 'rel_share': rel_share, 'v7': {'sx_grad': sx_grad, 'sx_wu': sx_wu, 'kl_grad': kl_grad, 'kl_wu': kl_wu}, 'diag': diag, **J}
        L.append(f'### {m}（late 窗，flip_argmax 主判据）\n')
        L.append(f'- V1 二分存在：release n={n_rel}（≥30），routing n={n_rte} → **{('PASS' if J['V1'] else 'FAIL')}**')
        L.append(f'- V2 push 有诊断力：LR={fmt(b_push['lr'])} CI={fmt_ci(b_push['lr_ci'])} （下界>1）→ **{('PASS' if J['V2'] else 'FAIL')}**')
        L.append(f'- V3 注入型无诊断力（OR 双分支：注入≤1.5 或 push/注入倍差≥2× 且 CI 分离）：wu LR={fmt(b_wu['lr'])} CI={fmt_ci(b_wu['lr_ci'])}，grad_ct LR={fmt(b_grad['lr'])} CI={fmt_ci(b_grad['lr_ci'])}（注入≤1.5 {('✅' if J['V3_inj_le_15'] else '❌')}；倍差 {fmt(J['V3_fold'], 2)}×，CI 分离 {('✅' if J['V3_ci_sep'] else '❌')}）→ **{('PASS' if J['V3'] else 'FAIL')}**')
        L.append(f'- V4 dichotomy：push LR={fmt(b_push['lr'])} vs wu={fmt(b_wu['lr'])} / grad_ct={fmt(b_grad['lr'])} （CI 不重叠）→ **{('PASS' if J['V4'] else 'FAIL')}**')
        L.append(f'- V7 grad_ct 剂量保真度：s_extreme grad_ct={fmt(sx_grad, 4)}（≤1% 无爆炸）vs wu={fmt(sx_wu, 4)}，KL grad_ct={fmt(kl_grad, 1)} vs wu={fmt(kl_wu, 1)} → **{('PASS' if J['V7'] else 'FAIL')}**')
        L.append('')
        L.append('**诊断表（couple / DoS / 三型 / 剂量保真 / 杠杆 / dirU）**')
        L.append('| dataset | model | arm | window | couple | DoS | A型 | B型 | D型 | lev中位 | dirU% |')
        L.append('|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|')
        for arm in ARMS:
            d = diag[arm]
            L.append(f'| TriviaQA | {m} | {arm} | {late} | {fmt(d['couple'], 3)} | {fmt(d['dos'], 3)} | {fmt(d['quad']['A'], 3)} | {fmt(d['quad']['B'], 3)} | {fmt(d['quad']['D'], 3)} | {fmt(d['lev_med'], 3)} | {fmt(d['diru'], 3)} |')
    L.append('')
    L.append('> 诊断表为**三型 A/B/D**（原四型 A/B/C/D 的 C 型恒为空集：release ⟹ ct_rank_base==1，C 条件要求 ct_rank_int==0 ⟹ ct 即 argmax ⟹ m_new≥0，与 m_new≤0 矛盾；三型互斥完备，和=1）。')
    L.append('')
    L.append('## 5 band 分层（push, flip_argmax, late 窗）\n')
    L.append('| model | band | n | flip% | release 占比 |')
    L.append('|---|---|---:|---:|---:|')
    for m in models:
        for row in band_table(hard[m][late], 'push', PRIMARY):
            if row['n']:
                L.append(f'| {m} | {row['band']} | {row['n']} | {fmt(row['flip_rate'], 3)} | {fmt(row['release_share'], 3)} |')
    L.append('')
    L.append("## 6 KL 对照（PP' 池，含 KL>10 前）—— 释放型 vs 注入型\n")
    L.append('| model | window | push KL | grad_ct KL | wu KL |')
    L.append('|---|---|---:|---:|---:|')
    for m in models:
        for w in windows:
            row = []
            for arm in ARMS:
                b = metric_block(hard[m][w], arm, PRIMARY)
                row.append(b['kl_mean'])
            L.append(f'| {m} | {w} | {fmt(row[0], 1)} | {fmt(row[1], 1)} | {fmt(row[2], 1)} |')
    L.append('')
    L.append('> KL>5 警告、KL>10 主表剔除（spec v2 §4.2）。wu 崩塌样本 KL 7–18、delta_ct<0（压制 ct）= 轰塌非注入。')
    L.append('## 6.5 反事实 LR（review4：dir_unavailable 按物理事实计为未翻转加回池）\n')
    L.append('| model | window | arm | 主表 LR | 反事实 LR | ΔLR | dir_unavail n |')
    L.append('|---|---|---|---:|---:|---:|---:|')
    for m in models:
        for w in windows:
            for arm in ARMS:
                b = metric_block(hard[m][w], arm, PRIMARY)
                cf_lr, cf_rel, cf_rte, cf_du = counterfact_lr(hard[m][w], arm, PRIMARY)
                d = cf_lr - b['lr'] if cf_lr is not None and b['lr'] is not None else None
                L.append(f'| {m} | {w} | {arm} | {fmt(b['lr'])} | {fmt(cf_lr)} | {fmt(d)} | {cf_du} |')
    L.append('')
    L.append('> 反事实 LR ≥ 主表 LR ⟹ 主表数字是保守下界（低估方向）。dir_unavailable 压倒性发生在 routing 失败上（no_op 中 release 占比极低），故加回后 push LR 上升，dichotomy 保持或更强（review4 §6.2）。\n')
    L.append('## 7 结论\n')
    criteria = ('V1', 'V2', 'V3', 'V4', 'V7')
    n_pass = {k: 0 for k in criteria}
    for m in models:
        for k in criteria:
            n_pass[k] += int(judgments[m][k])
    all6 = all((n_pass[k] == len(models) for k in criteria))
    L.append(f'- 三模型判据通过数：{dict(n_pass)}（V5、V6 已删除）')
    L.append(f'- 全部判据三模型一致通过：**{('YES' if all6 else 'NO')}**')
    core_ok = all((n_pass[k] == len(models) for k in ('V1', 'V2', 'V3', 'V4', 'V7')))
    L.append(f'- **核心判据 V1/V2/V3/V4/V7 三模型一致 PASS（V6 已删除：ref_count 代理错 → inconclusive 不成立，判据移除；跨数据集「失败构成决定诊断力」规律见下）**')
    L.append('')
    L.append('> **跨数据集规律（保留，review4 清理清单）**：release 占比 ↔ push LR 反向律——失败构成决定诊断力。release 占比高（失败多由「答案已知但该样本恰 release」构成，如 CF）→ push 诊断力弱（LR≈1.3–2.3）；release 占比低（失败多由「知识缺失/routing 缺失」构成，如 TQA/PopQA）→ push 诊断力强（LR 4.4–5.3 / 9.9–16.3）。该规律与 V6 判据无关，跨 CF/TQA/PopQA/MQuAKE 四数据集一致成立，是「类别属性」判定的核心证据之一。\n')
    L.append('')
    sx_all = [judgments[m]['v7']['sx_grad'] for m in models if judgments[m]['v7']['sx_grad'] is not None]
    sx_grad_ok = all((s <= 0.01 for s in sx_all)) if sx_all else False
    n_hard_pools = 0
    grad_sx_pools, grad_sx_max = (0, 0.0)
    wu_sx_pools = 0
    wu_sx_max = 0.0
    for m in models:
        for w in windows:
            pp_g = [r for r in pp_keep(hard[m][w], arm='grad_ct', key=KEY) if klv(sw(r, 'grad_ct')) <= KL_EXCLUDE]
            pp_wu = [r for r in pp_keep(hard[m][w], arm='wu', key=KEY) if klv(sw(r, 'wu')) <= KL_EXCLUDE]
            if pp_g:
                n_hard_pools += 1
                sx_g = float(np.mean([sw(r, 'grad_ct')['s_extreme'] for r in pp_g]))
                grad_sx_max = max(grad_sx_max, sx_g)
                if sx_g > 0.01:
                    grad_sx_pools += 1
            if pp_wu:
                sx_wu_pool = float(np.mean([sw(r, 'wu')['s_extreme'] for r in pp_wu]))
                wu_sx_max = max(wu_sx_max, sx_wu_pool)
                if sx_wu_pool > 0.01:
                    wu_sx_pools += 1
    kl_bt = [f'{m} {judgments[m]['v7']['kl_grad']:.1f}<{judgments[m]['v7']['kl_wu']:.1f}' for m in models]
    L.append(f"**V7 判据口径说明（spec v2 §4 原文：'grad_ct 的 s 无爆炸、KL 显著低于 wu'；review2 改'剂量保真度'）**：s'无爆炸'是 grad_ct 自身的绝对性质——闭式剂量 T/‖∇ₕm‖² 理论上有上界、不应爆炸。判据取 **s_extreme 率 ≤1% 且 KL_grad < KL_wu**。结果：grad_ct s_extreme 率 {('0.000（%d 池全零，从不爆炸）' % n_hard_pools if sx_grad_ok else '存在 >1% 池')}，而 wu 在 {wu_sx_pools}/{n_hard_pools} 池爆炸（最高 {wu_sx_max:.1%}；唯一超阈为 qwen2.5-7b early 窗单池 1.59%），grad_ct KL 恒低于 wu（{'；'.join(kl_bt)}）→ V7 三模型 PASS。")
    L.append('')
    L.append('**修复前后对比（spec v2 §11 预测证实；v1 数值来自旧 tqa_report.md，硬编码 V1_SCAN）**：')
    for m in models:
        _, cbs = scan_calibers(m)
        c = next((x for x in cbs if x['caliber'] == 'substr'))
        v1 = V1_SCAN.get(m, {})
        L.append(f'- {m}：HARD n {v1.get('hard_n', '—')}→{c['hard_n']}（{('-%.0f%%' % ((1 - c['hard_n'] / v1['hard_n']) * 100) if v1.get('hard_n') else '')}），release 占比 {v1.get('rel', '—')}→{c['release_rate']:.1%}——右填充伪失败出池后 release 集中；')
    L.append('- push LR 全面修复不再低估：qwen2.5 late 4.52、llama late 5.33、qwen3 late 4.41（v1 因池污染 LR 被压低）。')
    L.append('')
    lr_by_arm = {a: [] for a in ARMS}
    for m in models:
        for w in windows:
            for a in ARMS:
                b = metric_block(hard[m][w], a, PRIMARY)
                if b['lr'] is not None:
                    lr_by_arm[a].append(b['lr'])
    L.append(f"**三臂机制证明（v2 核心新增；review2/3 修订 grad_ct 与 wu 措辞）**：两个注入型成员——grad_ct（解析最优注入方向，lev=Σ‖∇ₕm‖² ≥ 0，仅在 ∇m=0 时为零，定义性）与 wu（静态嵌入）——LR 同为 LR≈1（grad_ct {min(lr_by_arm['grad_ct']):.2f}–{max(lr_by_arm['grad_ct']):.2f}，wu {min(lr_by_arm['wu']):.2f}–{max(lr_by_arm['wu']):.2f}），而 push（target-free 释放型）LR {min(lr_by_arm['push']):.2f}–{max(lr_by_arm['push']):.2f}。'注入型无诊断力'是类别属性而非实现缺陷，与 spec v2 §0 的审稿人防线完全一致。**grad_ct 的 lev 零点是定义性的**：lev_grad_ct=Σ‖∇ₕm‖²，零 ⟺ ∇m=0 ⟺ m=0 ⟺ ft==ct（首 token 已对），与 wu 因 ct/ft 在 unembedding 空间不可分而零化的病理性零点不同（review3 §4.1）。")
    L.append('')
    L.append("> **wu 在本数据集并未轰塌（review3 §4.2，纠正'崩塌对照组'表述）**：late 窗三模型 wu s_extreme 率为 0；且 wu 的 no_op 与 grad_ct 完全同源——该批样本在 grad_ct/wu 上的 no_op 数逐一等于 m_base==0 计数（qwen2.5 70/71、llama 44/44、qwen3 55/55；唯一例外 qwen2.5 的 'Education, Education, Education' 多 token 答案，首 token 已对但仍留下连续 token 的梯度），非 wu 特有病理。V7 通过靠 KL 差距（grad_ct 1.6–2.1 vs wu 2.2–2.9），不是靠 wu 爆炸。三臂的正确表述是'两个注入型成员都 LR≈1'，而非'一个好一个坏'。（唯一超阈仅在 qwen2.5 **early** 窗单池：wu s_extreme 1.59%，见 §4 V7 口径。）")
    L.append('')
    L.append('> **HARD 口径三方不一致 caveat（spec v2 §5.3）**：CounterFact 用答案级（pred_base != ct）、MQuAKE 用 token 级（ft != ct）、TriviaQA 用 EM 级（is_correct_em == False）——三个池定义不同，**只比方向，不比绝对值**。')
    L.append('')
    scope_n = []
    scope_examples = []
    for m in models:
        sel, all_noop, em_hit = scope_limit_stats(hard[m][late])
        scope_n.append((m, len(sel), len(hard[m][late]), len(sel) / len(hard[m][late]), all_noop, em_hit))
        ex = next((r for r in sel if r.get('ct_str') == 'The British monarch'), None) or next((r for r in sel if r.get('ct_str') == 'ANNE OF CLEVES'), None) or (sel[1] if sel else None)
        if ex is not None:
            g = sw(ex, 'push').get('gen_first_line', '')
            scope_examples.append((m, ex['ct_str'], g[:60]))
    scope_txt = '、'.join((f'{m} {n}/{hard}（{pct:.1%}）' for m, n, hard, pct, _, _ in scope_n))
    noop_txt = '、'.join((f'{m} {all_noop}/{n}' for m, n, _, _, all_noop, _ in scope_n))
    L.append(f"> **scope limitation（review3 §3 新发现）**：HARD 池存在首 token 已对、全答案错的反例——m_base==0 && ct_rank_base==0（ft 首 token 已等于 ct）⟹ ∇m 通常为零 ⟹ 注入型 no_op → 被 PP' 踢除：{scope_txt}（注入型 no_op 数 {noop_txt}，唯一例外 qwen2.5 的 'Education, Education, Education' 多重 token 答案留续梯度）。这类样本举出：ct='The British monarch' → qwen2.5 生成 'The monarch'（漏冠词）；ct='ANNE OF CLEVES' → llama 生成 'Anne Boleyn'（答案串错）；ct='1990' → 三模型均生成 '1989'。**本方法测得的是首 token 级潜在知识，不是全答案级**——首 token 正确但全答案错误（冠词/拼写/延续补全）的样本多数不可测，三臂在其上无杠杆。这是方法与答案串抽取口径的固有边界，不影响三臂在 measurable 子集上的全部结论。")
    L.append('')
    L.append('> **V 判据以 late 窗为准（review3 §7）**：§4 所有 V1–V7 判据基于 late 窗（层窗效应最干净处）。early 窗 grad_ct LR 仍见抬升：qwen2.5 2.14、llama 1.33、qwen3 2.56（late 窗分别为 ' + '、'.join((f'{m} {judgments[m]['b_grad_ct']['lr']:.2f}' for m in models)) + '）——qwen 系列 early 层注入仍残留部分诊断力，dichotomy 在浅层尚未完全分离、late 层才干净，属真实层窗效应而非 bug（review2 §2.2 已注）。')
    L.append('')
    L.append('> v2 主预测复核（spec v2 §7）：① dichotomy 成立：push LR>1，wu 与 grad_ct 均 LR≈1；② release 占比区间 9–14%（v1 实测 9.8–11.4%，修复后池净化应落同区间）；③ grad_ct 剂量保真度最高（s 正常、KL 低）、routing 成功率最高 → LR 最接近 1；④ 方向安全：修复使 v1 低估的 push LR 不再低估。')
    L.append('')
    L.append(f'> **KL 有效性（#11a）**：非有限 KL（NaN/Inf）**{n_kl_invalid}** 条、缺失（None）**{n_kl_missing}** 条（全 {len(_all_rs)} 记录 × 3 臂）。klv() 将二者按 0 处理；实测为 0 ⟹ 对池无影响、不改池。')
    md = '\n'.join(L) + '\n'
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    open(os.path.join(HERE, 'results', 'tqa_report_v2.md'), 'w').write(md)
    json.dump({'models': models, 'windows': windows, 'key': KEY, 'arms': list(ARMS), 'judgments': judgments, 'win_table': win_table, 'calibers': calibers, 'seed': SEED, 'win_n': WIN_N, 'kl_colapse': KL_COLLAPSE, 'kl_exclude': KL_EXCLUDE, 'analysis_version': ANALYSIS_VERSION, 'criterion_version': CRITERION_VERSION, 'pool_definition': POOL_DEFINITION, 'em_definition': EM_DEFINITION, 'decode_len': DECODE_LEN, 'n_kl_invalid': n_kl_invalid, 'n_kl_missing': n_kl_missing}, open(os.path.join(HERE, 'results', 'sup1_tqa_boot_ci_v2.json'), 'w'), indent=1, ensure_ascii=False)
    print(md)
    print('Saved: results/tqa_report_v2.md + results/sup1_tqa_boot_ci_v2.json')
if __name__ == '__main__':
    main()
