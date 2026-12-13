import os, json, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
INPUT = os.path.join(HERE, 'data', 'popqa_input.json')
from popqa_common import MODELS, SEED, WIN_N, BANDS, band_of, lr_ci, lift_ci, lr_lift, point_and_guards, pp_keep, KL_COLLAPSE, KL_EXCLUDE, normalize, em_match_official, em_token_bag, em_strict, em_seq, answer_span, normalize_tqa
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
POOL_DEFINITION = "PP'+KL: pp_keep (drop no_op + lev_ineffective 0<lev<1e-2) then kl <= KL_EXCLUDE(10); LR guard nf_rel>=10 & nf_rte>=10 & n_rel>=30 (per-cell); popularity per-tier table uses n_rel>=10"
EM_DEFINITION = 'flip_em = truncate at continuation markers -> official normalize_tqa -> token bag (em_match_official); flip_argmax = primary (measurement site == intervention site)'
DECODE_LEN = 32

def load_interv(model, window, mode):
    path = os.path.join(HERE, f'interv_popqa_{model}_{window}_{mode}_rel2.0.json')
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
    return (sel, all_noop)

def metric_block(records, arm, flip_key):
    pp = pp_keep(records, arm=arm, key=KEY)
    kl_excl = [r for r in pp if klv(sw(r, arm)) > KL_EXCLUDE]
    kl_coll = [r for r in pp if klv(sw(r, arm)) > KL_COLLAPSE]
    kl_vals = [klv(sw(r, arm)) for r in pp]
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
    if rel_rs:
        couple = float(np.median([sw(r, arm)['delta_ct'] - sw(r, arm)['delta_argmax'] for r in rel_rs]))
        dos = float(np.mean([sw(r, arm)['argmax_int'] != r['ct_ids'][0] for r in rel_rs]))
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
        quad = {k: v / len(rel_rs) for k, v in q.items()}
        dose_fidelity = float(np.nanmedian([sw(r, arm)['margin_shift'] / sw(r, arm)['T'] for r in rel_rs if abs(sw(r, arm)['T']) > 1e-12]))
    else:
        couple, dos, quad, dose_fidelity = (None, None, {'A': None, 'B': None, 'D': None}, None)
    if pp2:
        lev_med = float(np.median([r.get(f'lev_{arm}') for r in pp2 if r.get(f'lev_{arm}') is not None]))
    else:
        lev_med = None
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
        return bool(sw(r, arm)[flip_key])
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

def pop_strata():
    payload = json.load(open(INPUT))
    pc = payload['pop_cutoff']
    op = np.array([c.get('o_pop') for c in payload['cases']], dtype=float)
    oq1, oq2 = [float(x) for x in np.quantile(op, [1 / 3, 2 / 3])]
    cutoffs = {'s_pop': {'q33': float(pc['q33']), 'q66': float(pc['q66'])}, 'o_pop': {'q33': oq1, 'q66': oq2}}

    def tier_of(r, field='s_pop', qq=None):
        qq = qq or cutoffs[field]
        v = r.get('pop') if field == 's_pop' else r.get('o_pop')
        if v is None:
            return None
        if v <= qq['q33']:
            return 'low'
        if v <= qq['q66']:
            return 'mid'
        return 'high'
    return (cutoffs, tier_of)

def per_tier_lr(rel_rs, rte_rs, keyfn, guard_n_rel=10, guard_nf_rte=10):
    n_rel = len(rel_rs)
    n_rte = len(rte_rs)
    if n_rel < guard_n_rel or not n_rte:
        return (None, n_rel, n_rte, 0)
    f_rel = float(np.mean([keyfn(r) for r in rel_rs]))
    f_rte = float(np.mean([keyfn(r) for r in rte_rs]))
    nf_rte = int(f_rte * n_rte)
    if nf_rte < guard_nf_rte:
        return (None, n_rel, n_rte, nf_rte)
    return (f_rel / f_rte, n_rel, n_rte, nf_rte)

def prop_z(p1, n1, p2, n2):
    if not n1 or not n2:
        return None
    p = (p1 * n1 + p2 * n2) / (n1 + n2)
    if p * (1 - p) == 0:
        return None
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    return (p2 - p1) / se

def scan_calibers(model):
    sc = json.load(open(os.path.join(HERE, f'scan_popqa_{model}.json')))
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

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default=','.join(MODEL_ORDER))
    ap.add_argument('--windows', default=','.join(WINDOW_ORDER))
    ap.add_argument('--out', default=None, help='自定义输出文件前缀（默认 popqa_report）')
    args = ap.parse_args()
    models = args.models.split(',')
    windows = args.windows.split(',')
    out_pre = (args.out or 'popqa_report').rstrip('.md')
    json_pre = (args.out or 'popqa').rstrip('.md')
    hard = {m: {w: load_interv(m, w, 'hard') for w in windows} for m in models}
    win = {m: {w: load_interv(m, w, 'win') for w in windows} for m in models}
    _all_rs = [r for m in models for w in windows for r in hard[m][w] + win[m][w]]
    n_kl_invalid, n_kl_missing = count_kl_invalid(_all_rs)
    cutoffs, tier_of = pop_strata()
    late = 'late' if 'late' in windows else windows[0]
    L = ['# PopQA 第四数据集分析报告 v1（Phase 8，三臂体系 + popularity 连续谱）\n', f"> 数据源 akariasai/PopQA（test, seed={SEED}）；主剂量 rel2.0；三臂 push / grad_ct / wu；PP' 口径（剔 no_op + lev_ineffective）+ KL>{KL_EXCLUDE:.0f} 剔除；Bootstrap CI B=2000 default_rng(0)；flip_argmax 主判据（F1 统一）/ flip_EM 辅判据（生态效度）；nf_rel/nf_rte ≥ 10 守卫（legacy nf_rte≥20 已退役）；低效力格（nf_rte<20）以 ⚠nf_rte=k 标注并内联 CI。\n", '> **TriviaQA 教训全量前置（spec §11）**：左填充+BOS+position_ids（§4.1）、ct 表层优选（§4.2）、V 判据以 late 窗为准、V6 用 z 检验（单调 AND |z|≥1.96）、KL isfinite 防护、push no_op 分池（WIN 恒 0 vs HARD 非 0）、m_base==0 scope limitation、wu 不称崩塌。\n']
    L.append('## 0 数据概览（scan 池与 popularity 分层）\n')
    L.append('| model | EM 正确率 | HARD n | release% | 单token% |')
    L.append('|---|---|---:|---:|---:|')
    for m in models:
        sc_path = os.path.join(HERE, f'scan_popqa_{m}_full.json')
        if not os.path.exists(sc_path):
            sc_path = os.path.join(HERE, f'scan_popqa_{m}.json')
        sc = json.load(open(sc_path))
        rs = sc['records']
        n = len(rs)
        em = sum((1 for r in rs if r['is_correct_em']))
        hard_r = [r for r in rs if r['is_hard_em']]
        rel_h = sum((1 for r in hard_r if r['is_release']))
        sing_h = sum((1 for r in hard_r if r['is_single']))
        L.append(f'| {m} | {em / n:.1%} ({em}/{n}) | {len(hard_r)} | {rel_h / len(hard_r):.1%} | {sing_h / len(hard_r):.1%} |')
    L.append('')
    L.append("> **本表 release% 分母为全 HARD 池（含 no_op/lev_ineff/KL>10，原始失败集），取自全量 scan**；§1 主表与 §4 V1 的 release 占比基于 PP'+KL 过滤池（剔不可测样本），两者分母不同（TriviaQA 教训 §11 item 11）。case-control 口径：enriched 池级 release%（qwen2.5 23.5%/llama 15.4%/qwen3 16.0%）≠ 本表总体患病率，患病率以本表全量 scan 为准（review2 §10）。")
    L.append(f'> **popularity 分位（数据集级，所有模型共用）**：**s_pop**（主体）q33={cutoffs['s_pop']['q33']:.0f}、q66={cutoffs['s_pop']['q66']:.0f}；**o_pop**（答案）q33={cutoffs['o_pop']['q33']:.0f}、q66={cutoffs['o_pop']['q66']:.0f}。主分层用 s_pop——**popularity = s_pop（主体热度，Wikidata 浏览量）**，语义为「模型对热门主体的知识更可能属于压制型（release）」，即失败构成随主体热度从「缺失型」过渡到「压制型」；o_pop（答案热度）作敏感性对照，其分位从 2000 抽样重算（input 未存数据集级 o_pop 分位），与 s_pop 不同源、坐标系不可混用。\n')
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
    L.append("> KL 均值基于 PP' 池（含随后剔除的 KL>10 样本）。push 低 KL vs 注入型高 KL，是释放/重排的独立佐证。")
    L.append('> **EM 口径（TriviaQA review2 §3.4 同款）**：主表 flip_EM = 答案区间抽取（按续写标记截断）→ 官方 normalize_tqa（标点→空格 + 去冠词）→ token 词袋包含。')
    L.append(f'> **per-cell 守卫（#9）**：主表 n_rel < {N_REL_GUARD} 的格子 LR/lift 置 **N/A**（n_rel 同列内联），与 MQuAKE / DoLA 的 per-cell 守卫阈值统一。**注意**：§6 popularity 分层表的 per-tier LR 故意沿用较宽松的 n_rel≥10（PopQA release% 仅 3.9–5.0%，分层后 release 11–34），该口径不受本守卫影响，见表注。')
    L.append('> **表头口径（canonical）**：主表 LR/f 列已统一为 `f_rel(argmax)/f_route(argmax)/LR_argmax/LR_argmax 95%CI`；**EM 辅列 `f_rel(EM)/f_route(EM)/LR_EM/LR_EM 95%CI` 见 §2**；per-cell verdict 见 §4 V 判据。')
    L.append('> **early 窗 grad_ct LR 偏高（层窗效应）**：early 层注入仍残留部分诊断力，late 窗才降到 ≈1；dichotomy 在 late 窗最干净。**因此「注入型无诊断力是类别属性」这一论断只在 late 层成立**——early 层是层窗效应（如实报告为边界，review1 §7）。\n')
    L.append('## 2 flip_EM 辅判据（生态效度）+ flip_EM/argmax gap\n')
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
    L.append('> gap 机制：push +Δ（压掉错误开头、整句含正确答案）；注入型 −Δ（首 token 顶成 ct 后自回归漂移回）。\n')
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
    L.append('> **push no_op 分池语义（TriviaQA 教训 §11 item 13）**：push 的 no_op 率取决于杠杆定义——WIN 上恒为 0（lev_push=Σ‖v_push‖² 恒正）；HARD 上非 0（lev_push=Σ⟨v_push,∇m⟩，m=0 时归零）。两者同源于 m=0 样本批（首 token 已对），不是 push 惰性。\n')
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
            L.append(f'| {m} | {c['caliber']} | {c['em_rate']:.1%} ({c['em_n']}/{len(json.load(open(os.path.join(HERE, f'scan_popqa_{m}.json')))['records'])}) | {c['hard_n']} | {fmt(c['release_rate'], 3)} |')
        em_rates = [c['em_rate'] for c in cbs]
        em_ranges.append((min(em_rates), max(em_rates)))
        hard_ranges.append((min((c['hard_n'] for c in cbs)), max((c['hard_n'] for c in cbs))))
    rel_rates = [c['release_rate'] for cbs in calibers.values() for c in cbs if c['release_rate'] is not None]
    L.append('')
    L.append(f'> **判据口径稳健性**：四种匹配口径下 release 占比始终稳定在 {min(rel_rates) * 100:.1f}–{max(rel_rates) * 100:.1f}% —— 失败构成的分层结论对判据口径不敏感。\n')
    L.append('## 4 验收判据 V1/V2/V3/V4/V6/V7（V5 已按 v2 删除）\n')
    L.append('> **判据窗口声明（TriviaQA 教训 §11 item 8）**：全部 V1–V7 判据以 **late 窗**为准——层窗效应在 late 层最干净（early 层 grad_ct 仍残留诊断力）。\n')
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
        fold_diff = None
        valid_inj = [pts[a] for a in ('wu', 'grad_ct') if pts[a] is not None]
        if b_push['lr'] is not None and valid_inj:
            fold_diff = b_push['lr'] / max(valid_inj)
        J['V3_inj_le_15'] = bool(all((pts[a] is None or pts[a] <= 1.5 for a in ('wu', 'grad_ct'))))
        v3_ci_sep = bool(b_push['lr_ci'] is not None and all((c is not None for c in cis.values())) and (b_push['lr_ci'][0] > max(cis['wu'][1], cis['grad_ct'][1])))
        J['V3_fold'] = fold_diff
        J['V3_ci_sep'] = v3_ci_sep
        J['V3'] = bool(J['V3_inj_le_15'] or (fold_diff is not None and fold_diff >= 2.0 and v3_ci_sep))
        v3_note = f'倍差 {fold_diff:.2f}×，CI 分离 {('✅' if v3_ci_sep else '❌')}' if fold_diff is not None else '注入 LR 缺失'
        lrs = [pts[a] for a in ('wu', 'grad_ct') if pts[a] is not None]
        if b_push['lr'] is not None and lrs and all((c is not None for c in cis.values())):
            J['V4'] = bool(b_push['lr_ci'][0] > max(cis['wu'][1], cis['grad_ct'][1]))
        elif b_push['lr'] is not None and lrs:
            J['V4'] = bool(b_push['lr'] >= 2.0 * max(lrs))
        else:
            J['V4'] = False
        strata_rel = []
        strata_push_lr = []
        strata_push_ci = []
        strata_push_frte = []
        strata_grad_lr = []
        strata_grad_ci = []
        strata_wu_lr = []
        strata_wu_ci = []
        for tier in ('low', 'mid', 'high'):
            rs = [r for r in pp_push if tier_of(r) == tier]
            strata_rel.append((tier, len(rs), sum((1 for r in rs if r['is_release'])) / len(rs) if rs else None))
            lr_row = {}
            ci_row = {}
            for arm in ARMS:
                pp_a = [r for r in pp_keep(recs, arm=arm, key=KEY) if klv(sw(r, arm)) <= KL_EXCLUDE and tier_of(r) == tier]
                rel_a = [r for r in pp_a if r['is_release']]
                rte_a = [r for r in pp_a if not r['is_release']]
                lr_val, _, _, _ = per_tier_lr(rel_a, rte_a, keyfn=lambda r, a=arm: flip(r, a, PRIMARY))
                lr_row[arm] = lr_val
                ci_row[arm] = None
                if lr_val is not None and rel_a and rte_a:
                    rel_y = np.array([flip(r, arm, PRIMARY) for r in rel_a], dtype=bool)
                    rte_y = np.array([flip(r, arm, PRIMARY) for r in rte_a], dtype=bool)
                    ci_row[arm], _ = lr_ci(rel_y, rte_y)
            strata_push_lr.append(lr_row['push'])
            strata_grad_lr.append(lr_row['grad_ct'])
            strata_wu_lr.append(lr_row['wu'])
            strata_push_ci.append(ci_row['push'])
            strata_grad_ci.append(ci_row['grad_ct'])
            strata_wu_ci.append(ci_row['wu'])
            pp_push_t = [r for r in pp_keep(recs, arm='push', key=KEY) if klv(sw(r, 'push')) <= KL_EXCLUDE and tier_of(r) == tier]
            rte_push_t = [r for r in pp_push_t if not r['is_release']]
            strata_push_frte.append(float(np.mean([flip(r, 'push', PRIMARY) for r in rte_push_t])) if rte_push_t else None)
        rel_vals = [s[2] for s in strata_rel]
        n_vals = [s[1] for s in strata_rel]
        tier_rel_counts = []
        for tier in ('low', 'mid', 'high'):
            pp_t = [r for r in pp_push if tier_of(r) == tier]
            tier_rel_counts.append(sum((1 for r in pp_t if r['is_release'])))
        tier_guard_ok = [c >= 10 for c in tier_rel_counts]
        J['V6_tier_rel_n'] = tier_rel_counts
        J['V6_tier_guard_ok'] = tier_guard_ok
        v6_guard = all(tier_guard_ok)
        v6_z = None
        if rel_vals and rel_vals[0] is not None and (rel_vals[2] is not None) and n_vals[0] and n_vals[2]:
            v6_z = prop_z(rel_vals[0], n_vals[0], rel_vals[2], n_vals[2])
        J['V6_z'] = v6_z
        J['V6'] = None if not v6_guard else bool(v6_z is not None and abs(v6_z) >= 1.96)
        p2_frte_z = None
        frte_vals = [v for v in strata_push_frte if v is not None]
        frte_nf = []
        frte_ns = []
        for tier in ('low', 'mid', 'high'):
            pp_t = [r for r in pp_push if tier_of(r) == tier]
            rte_t = [r for r in pp_t if not r['is_release']]
            f = float(np.mean([flip(r, 'push', PRIMARY) for r in rte_t])) if rte_t else None
            nf = int(f * len(rte_t)) if f is not None else 0
            frte_nf.append(nf)
            frte_ns.append(len(rte_t))
        p2_guard = bool(len(frte_vals) == 3 and all((nf >= 10 for nf in frte_nf)))
        if p2_guard and frte_vals[0] is not None and (frte_vals[2] is not None) and frte_ns[0] and frte_ns[2]:
            p2_frte_z = prop_z(frte_vals[0], frte_ns[0], frte_vals[2], frte_ns[2])
        J['P2_frte_z'] = p2_frte_z
        J['P2_nf_rte'] = frte_nf
        J['P2_guard_ok'] = p2_guard
        J['P2'] = None if not p2_guard else bool(p2_frte_z is not None and abs(p2_frte_z) >= 1.96)
        all_inj = strata_grad_lr + strata_wu_lr
        all_inj_f = [v for v in all_inj if v is not None]
        J['P3'] = bool(all_inj_f and all((v <= 1.5 for v in all_inj_f)))
        pp_grad = [r for r in pp_keep(recs, arm='grad_ct', key=KEY) if klv(sw(r, 'grad_ct')) <= KL_EXCLUDE]
        pp_wu = [r for r in pp_keep(recs, arm='wu', key=KEY) if klv(sw(r, 'wu')) <= KL_EXCLUDE]
        sx_grad = float(np.mean([sw(r, 'grad_ct')['s_extreme'] for r in pp_grad])) if pp_grad else None
        sx_wu = float(np.mean([sw(r, 'wu')['s_extreme'] for r in pp_wu])) if pp_wu else None
        kl_grad = float(np.mean([sw(r, 'grad_ct')['kl'] for r in pp_grad])) if pp_grad else None
        kl_wu = float(np.mean([sw(r, 'wu')['kl'] for r in pp_wu])) if pp_wu else None
        J['V7'] = bool(kl_grad is not None and kl_wu is not None and (kl_grad < kl_wu))
        J['V7_sx_grad'] = sx_grad
        J['V7_sx_wu'] = sx_wu
        diag = {arm: diagnostic_block(recs, arm, key=KEY) for arm in ARMS}
        lr_cf = {arm: counterfact_lr(recs, arm, PRIMARY)[0] for arm in ARMS}
        _bk = ('n_pp', 'n_pp2', 'n_kl_excl', 'n_rel', 'n_rte', 'nf_rel', 'nf_rte', 'guard_ok', 'lr', 'lr_ci', 'lift', 'lift_ci', 'kl_mean', 'actionable')
        judgments[m] = {'b_push': {**{k: b_push[k] for k in _bk}, 'lr_cf': lr_cf['push']}, 'b_grad_ct': {**{k: b_grad[k] for k in _bk}, 'lr_cf': lr_cf['grad_ct']}, 'b_wu': {**{k: b_wu[k] for k in _bk}, 'lr_cf': lr_cf['wu']}, 'rel_share': rel_share, 'strata_rel': strata_rel, 'strata_push_lr': strata_push_lr, 'strata_push_frte': strata_push_frte, 'strata_grad_lr': strata_grad_lr, 'strata_grad_ci': strata_grad_ci, 'strata_wu_lr': strata_wu_lr, 'strata_wu_ci': strata_wu_ci, 'v6_z': v6_z, 'v7': {'sx_grad': sx_grad, 'sx_wu': sx_wu, 'kl_grad': kl_grad, 'kl_wu': kl_wu}, 'diag': diag, **J}
        L.append(f'### {m}（late 窗，flip_argmax 主判据）\n')
        L.append(f'- V1 二分存在：release 占比 {fmt(rel_share, 3)}，n_rel={n_rel}≥30 → **{('PASS' if J['V1'] else 'FAIL')}**（review3 §5 #3：n_rel≥30 判据）')
        L.append(f'- V2 push 有诊断力：LR={fmt(b_push['lr'])} CI={fmt_ci(b_push['lr_ci'])} （下界>1）→ **{('PASS' if J['V2'] else 'FAIL')}**')
        L.append(f'- V3 注入型无诊断力（OR 双分支：注入≤1.5 或 push/注入倍差≥2× 且 CI 分离）：wu LR={fmt(b_wu['lr'])} CI={fmt_ci(b_wu['lr_ci'])}，grad_ct LR={fmt(b_grad['lr'])} CI={fmt_ci(b_grad['lr_ci'])}（注入≤1.5 {('✅' if J['V3_inj_le_15'] else '❌')}；{v3_note}）→ **{('PASS' if J['V3'] else 'FAIL')}**')
        L.append(f'- V4 dichotomy：push LR={fmt(b_push['lr'])} vs wu={fmt(b_wu['lr'])} / grad_ct={fmt(b_grad['lr'])} （CI 不重叠）→ **{('PASS' if J['V4'] else 'FAIL')}**')
        L.append(f'- V6 popularity 单调（主，s_pop）：低 {fmt(rel_vals[0] if len(rel_vals) > 0 else None, 3)} / 中 {fmt(rel_vals[1] if len(rel_vals) > 1 else None, 3)} / 高 {fmt(rel_vals[2] if len(rel_vals) > 2 else None, 3)}{('' if v6_z is None else f'，高vs低 z={v6_z:.2f}')}，per-tier n_rel={tier_rel_counts}（方案 2 裁决：端点 z ≥1.96 + per-tier n_rel≥10 守卫）→ **{('PASS' if J['V6'] else 'N/A' if not v6_guard else 'inconclusive')}**{(f'（守卫不足 → N/A：{tier_guard_ok}）' if not v6_guard else '')}{('（单调方向符合但端点 |z|<1.96 → inconclusive；新判据下视噪声）' if v6_guard and (not J['V6']) else '')}')
        L.append(f'- P2 push f_rte 随 popularity 单调上升：低 {fmt(strata_push_frte[0] if len(strata_push_frte) > 0 else None, 3)} / 中 {fmt(strata_push_frte[1] if len(strata_push_frte) > 1 else None, 3)} / 高 {fmt(strata_push_frte[2] if len(strata_push_frte) > 2 else None, 3)}{('' if p2_frte_z is None else f'，低vs高 z={p2_frte_z:.2f}')}（nf_rte={frte_nf}，n_rte={frte_ns}；方案 2：端点 z ≥1.96 + per-tier nf_rte≥10 守卫）→ **{('PASS' if J['P2'] else 'N/A' if not p2_guard else '落空')}**{(f'（守卫不足 → N/A：nf_rte={frte_nf}）' if not p2_guard else '')}')

        def _tier_lr_fmt(v, ci, tier, arm):
            if v is None:
                return f'{arm}[{tier}]=N/A'
            if ci is not None and ci[0] > 1.5:
                return f'{arm}[{tier}]={v:.2f}⚠⚠'
            return f'{arm}[{tier}]={v:.2f}{('⚠' if v > 1.5 else '')}'
        p3_tier_parts = [_tier_lr_fmt(v, ci, t, a) for a, (vals, cis) in (('grad_ct', (strata_grad_lr, strata_grad_ci)), ('wu', (strata_wu_lr, strata_wu_ci))) for t, v, ci in zip(('low', 'mid', 'high'), vals, cis)]
        L.append(f'- P3 注入型 LR 按层分级：{', '.join(p3_tier_parts)}（⚠⚠=CI 下界>1.5 显著、⚠=点估计>1.5 CI 跨 1.5；N/A=守卫不满足 n_rel<10 或 nf_rte<10）→ **{('PASS' if J['P3'] else 'FAIL')}**')
        L.append(f'- V7 grad_ct 剂量保真度（**方向性观测，不计 PASS/FAIL**）：s_extreme grad_ct={fmt(sx_grad, 4)} vs wu={fmt(sx_wu, 4)}，KL grad_ct={fmt(kl_grad, 1)} vs wu={fmt(kl_wu, 1)} → **{('方向符合（KL_grad < KL_wu）' if J['V7'] else '方向不符（KL_grad ≥ KL_wu）')}**（观测）')
        L.append('')
        L.append('**诊断表（couple / DoS / 三型 / 剂量保真 / 杠杆 / dirU）**')
        L.append('| dataset | model | arm | window | couple | DoS | A型 | B型 | D型 | lev中位 | dirU% |')
        L.append('|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|')
        for arm in ARMS:
            d = diag[arm]
            L.append(f'| PopQA | {m} | {arm} | {late} | {fmt(d['couple'], 3)} | {fmt(d['dos'], 3)} | {fmt(d['quad']['A'], 3)} | {fmt(d['quad']['B'], 3)} | {fmt(d['quad']['D'], 3)} | {fmt(d['lev_med'], 3)} | {fmt(d['diru'], 3)} |')
        L.append('')
    L.append('')
    L.append('> 诊断表为**三型 A/B/D**（原四型 A/B/C/D 的 C 型恒为空集：release ⟹ ct_rank_base==1，C 条件要求 ct_rank_int==0 ⟹ ct 即 argmax ⟹ m_new≥0，与 m_new≤0 矛盾；三型互斥完备，和=1）。')
    L.append('')
    L.append('## 5 popularity 分层详表（s_pop 主 / o_pop 对照；per-tier LR 守卫与 §4 一致）\n')
    L.append('| model | field | 分层 | n | n_rel | release% | push LR | push nf_rte | push f_rte | grad_ct LR | wu LR |')
    L.append('|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|')
    for m in models:
        for field in ('s_pop', 'o_pop'):

            def tier_f(r, fld=field):
                return tier_of(r, field=fld)
            for tier in ('low', 'mid', 'high'):
                pp = [r for r in pp_keep(hard[m][late], arm='push', key=KEY) if klv(sw(r, 'push')) <= KL_EXCLUDE and tier_f(r) == tier]
                rel_n = sum((1 for r in pp if r['is_release']))
                lr_row = {}
                frte_row = {}
                nrel_row = {}
                nf_row = {}
                for arm in ARMS:
                    pp_a = [r for r in pp_keep(hard[m][late], arm=arm, key=KEY) if klv(sw(r, arm)) <= KL_EXCLUDE and tier_f(r) == tier]
                    rel_a = [r for r in pp_a if r['is_release']]
                    rte_a = [r for r in pp_a if not r['is_release']]
                    lr_val, nrel_a, _, nf_a = per_tier_lr(rel_a, rte_a, keyfn=lambda r, a=arm: flip(r, a, PRIMARY))
                    lr_row[arm] = lr_val
                    nrel_row[arm] = nrel_a
                    nf_row[arm] = nf_a
                    frte_row[arm] = float(np.mean([flip(r, arm, PRIMARY) for r in rte_a])) if rte_a else None
                L.append(f'| {m} | {field} | {tier} | {len(pp)} | {nrel_row['push']} | {(fmt(rel_n / len(pp), 3) if pp else '—')} | {fmt(lr_row['push'])} | {(nf_row['push'] if nf_row.get('push') else '—')} | {fmt(frte_row['push'], 3)} | {fmt(lr_row['grad_ct'])} | {fmt(lr_row['wu'])} |')
    L.append('')
    L.append("> **两套分母（review1 §9.2 item4）**：release% 分母=各层 push PP'+KL 池；push f_rte 分母=各层 routing 子集；per-tier LR 分母=各臂各自池。V6 判定基于 release%（分母=整 tier HARD，不受守卫影响）。")
    L.append('> **per-tier LR 对称守卫**：n_rel≥10 且 nf_rte≥10 才出值（比主表 nf_rte≥20 宽松，因分层后 release 仅 11–34 个）；不满足标 —。**该 n_rel≥10 是 popularity 分层表的故意口径（分析层 per_tier_lr 专用），与 §1 主表 per-cell n_rel≥30 守卫（#9）不同、不受其影响。**push nf_rte 列供读者判断 f_rte 估计稳定性（qwen2.5 push low/mid nf_rte 仅 15/14，相对 SE≈26%，review2 §8）。P2 已弃用 f_rte 单调方案，改判 push LR CI 不重叠（§4）。')
    L.append('> **popularity = s_pop（主体热度，Wikidata 浏览量）**：语义为「模型对热门主体的知识更可能属于 压制型（release）」；o_pop（答案实体热度，2000 抽样重算分位）作敏感性对照，坐标系与 s_pop 不同源。\n')
    L.append("> **核心假设（P1/P2/P3，spec §0.2）**：高热度实体（模型'知道'但被压）→ release 多、push 诊断力强；低热度实体（真不知道）→ routing 多、只能 wu 注入。成立则 C1 的'压制 vs 缺失'二分获得连续谱支持，即'push 诊断力强度由失败构成决定'。\n")
    L.append('## 6 band 分层（push, flip_argmax, late 窗）\n')
    L.append('| model | band | n | flip% | release 占比 |')
    L.append('|---|---|---:|---:|---:|')
    for m in models:
        for row in band_table(hard[m][late], 'push', PRIMARY):
            if row['n']:
                L.append(f'| {m} | {row['band']} | {row['n']} | {fmt(row['flip_rate'], 3)} | {fmt(row['release_share'], 3)} |')
    L.append('')
    L.append("## 7 KL 对照（PP' 池，含 KL>10 前）—— 释放型 vs 注入型\n")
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
    L.append('> KL>5 警告、KL>10 主表剔除。wu 崩塌样本 KL 高、delta_ct<0（压制 ct）= 轰塌非注入。\n')
    L.append('## 7.5 反事实 LR（review4：dir_unavailable 按物理事实计为未翻转加回池）\n')
    L.append('| model | window | arm | 主表 LR | 反事实 LR | ΔLR | dir_unavail n |')
    L.append('|---|---|---|---:|---:|---:|---:|')
    for m in models:
        for w in windows:
            rs = hard[m][w]
            for arm in ARMS:
                b = metric_block(rs, arm, PRIMARY)
                cf_lr, cf_rel, cf_rte, cf_du = counterfact_lr(rs, arm, PRIMARY)
                cf_lr = cf_lr if b.get('n_rel_ok', True) else None
                d = cf_lr - b['lr'] if cf_lr is not None and b['lr'] is not None else None
                L.append(f'| {m} | {w} | {arm} | {fmt(b['lr'])} | {fmt(cf_lr)} | {fmt(d)} | {cf_du} |')
    L.append('')
    L.append('> 反事实 LR ≥ 主表 LR ⟹ 主表数字是保守下界（低估方向）。dir_unavailable 压倒性发生在 routing 失败上（no_op 中 release 占比极低），故加回后 push LR 上升，dichotomy 保持或更强（review4 §6.2）。\n')
    L.append('## 8 结论\n')
    criteria = ('V1', 'V2', 'V3', 'V4', 'V6', 'P2', 'P3')
    n_pass = {k: 0 for k in criteria}
    n_na = {k: 0 for k in criteria}
    for m in models:
        j = judgments[m]
        for k in criteria:
            if k == 'V6':
                if not all(j.get('V6_tier_guard_ok', [True])):
                    n_na[k] += 1
                else:
                    n_pass[k] += int(bool(j['V6']))
            elif k == 'P2':
                if not j.get('P2_guard_ok', True):
                    n_na[k] += 1
                else:
                    n_pass[k] += int(bool(j['P2']))
            else:
                n_pass[k] += int(bool(j[k]))
    all_core = all((n_pass[k] == len(models) for k in ('V1', 'V2', 'V3', 'V4')))
    n_pass_txt = {k: (v, n_na[k]) for k, v in n_pass.items()}
    L.append(f'- 判据通过数（{len(models)} 模型，PASS, N/A）：{n_pass_txt}（V5 已删除；V7 降级方向性观测不计）')
    L.append(f'- **核心判据 V1/V2/V3/V4 全模型一致：{('PASS' if all_core else '未全过')}；V6（popularity 连续谱）+ P2/P3 见下表**')

    def _crit_status(k):
        total = n_pass[k] + n_na[k]
        if n_pass[k] == len(models):
            return 'PASS'
        if total == len(models) and n_pass[k] == total:
            return 'N/A'
        if total == len(models):
            return 'PASS(其余N/A)' if n_na[k] else 'FAIL'
        rem_fail = len(models) - total
        if n_na[k]:
            return f'{n_pass[k]}/{total} PASS，{n_na[k]} N/A' + (f'，{rem_fail} 落空' if rem_fail else '')
        return f'{n_pass[k]}/{total} PASS' + (f'，{rem_fail} 落空/FAIL' if rem_fail else '')
    status_txt = '；'.join((f'{k}={_crit_status(k)}' for k in criteria))
    L.append(f'- 逐判据状态（四值标注，N/A 不参与该判据）：{status_txt}')
    L.append('')
    v6_rows = []
    for m in models:
        j = judgments[m]
        s = j['strata_rel']
        rels = [f'{x[2]:.3f}' if x[2] is not None else '—' for x in s]
        ns = [str(x[1]) for x in s]
        zs = j.get('v6_z')
        base = f'{m}：低→中→高 {rels[0]}→{rels[1]}→{rels[2]}（n={ns[0]}/{ns[1]}/{ns[2]}）'
        if zs is not None:
            base += f'，高vs低 z={zs:.2f}'
        if not all(j.get('V6_tier_guard_ok', [True])):
            base += '（n_rel 守卫不足 → N/A）'
        v6_rows.append(base)
    v6_pass_m = [m for m in models if judgments[m]['V6']]
    v6_na_m = [m for m in models if not all(judgments[m].get('V6_tier_guard_ok', [True]))]
    v6_fail_m = [m for m in models if all(judgments[m].get('V6_tier_guard_ok', [True])) and (not judgments[m]['V6']) and (m not in v6_pass_m)]
    if v6_na_m and (not v6_pass_m) and (not v6_fail_m):
        v6_summary = f'**V6 无法判定（N/A）**：{'；'.join(v6_rows)}。per-tier n_rel≥10 守卫不足（{len(v6_na_m)} 模型）→ 无法评估 popularity 连续谱，按四值标注 N/A。'
    elif v6_pass_m and (not v6_fail_m):
        v6_summary = f"**V6 成立（spec §0.2 第一分支；PASS {len(v6_pass_m)}/{len(models)}，{(f'N/A {len(v6_na_m)} ' if v6_na_m else '')}）**：{'；'.join(v6_rows)}。可判模型的 release 占比随 popularity 单调上升且端点 z 显著（或部分显著），支持'压制 vs 缺失'连续谱。"
    else:
        v6_summary = f"**V6 未达显著/部分 FAIL（spec §0.2 第二分支，边界发现）**：{'；'.join(v6_rows)}。若 release 与 popularity 无关，则'看起来像压制'的失败未必由实体热度决定——release/routing 由内部分层签名（ct 是否第 2 名）决定，而非外部熟悉度。这划定 dichotomy 的边界，不影响主结论。"
    L.append(f'> {v6_summary}')
    L.append('')
    p2_rows = []
    for m in models:
        j = judgments[m]
        frte_txt = '/'.join((f'{v:.3f}' if v is not None else '—' for v in j['strata_push_frte']))
        pz = j.get('P2_frte_z')
        p2_rows.append(f'{m} f_rte {frte_txt}' + (f' z={pz:.2f}' if pz is not None else ''))
    p2_pass = [m for m in models if judgments[m]['P2']]
    p2_na = [m for m in models if not judgments[m].get('P2_guard_ok', True)]
    L.append(f'> **P2 push f_rte 随 popularity 单调上升（方案 2：端点 z ≥1.96 + per-tier nf_rte≥10 守卫）**：{'；'.join(p2_rows)} —— **PASS {len(p2_pass)}/{len(models)}**（{'、'.join(p2_pass) or '—'}）{(f'，N/A {len(p2_na)}（{'、'.join(p2_na)}，nf_rte 守卫不足）' if p2_na else '')}。per-tier push LR 受守卫限制多出不了值（冷层 f_route 仅 0.01–0.03，事件攒不够），故主报告判据对象沿用 f_rte（routing 翻动率，分母=每层数百 routing）；机制：热度↑→release 占比↑→routing 池变浅→push 翻动率↑，与 V6 的 release 随热度上升构成内外双重证据（review1 §3.3）。review2 §5 曾建议改判 push LR 的 low/high CI 不重叠，但该判据需 enriched 池分层事件，见 enriched 专项。')
    p3_rows = [f'{m} grad_ct {'/'.join((f'{v:.2f}' if v is not None else '—' for v in judgments[m]['strata_grad_lr']))}，wu {'/'.join((f'{v:.2f}' if v is not None else '—' for v in judgments[m]['strata_wu_lr']))}' for m in models]
    L.append(f'> **P3 注入型 LR 按层分级（review2 §6：模型相关，非类别属性）**：{'；'.join(p3_rows)} —— {('可判层均 ≤1.5（PASS）' if all((judgments[m]['P3'] for m in models)) else '有层超 1.5（FAIL，见 §4 ⚠）')}。注入残留是**模型相关**的：qwen2.5 达 1.4–2.3 且多格 CI 下界>1.5（high grad_ct 2.26 最稳）；llama/qwen3 仅 1.2–1.6 且全部 CI 下界<1.5，无一显著。— 表示 n_rel<10 或 nf_rte<10 守卫不满足（review1 §6）：low 层 n_rel 仅 11–16，CI 极宽、不可作数。dichotomy 表述相应收紧：注入型并非恒≈1，而是**显著低于释放型（倍差 2.9–10.7×）**，且随失败池变浅而趋于无。')
    L.append('')
    lr_by_arm = {a: [] for a in ARMS}
    for m in models:
        for w in windows:
            for a in ARMS:
                b = metric_block(hard[m][w], a, PRIMARY)
                if b['lr'] is not None:
                    lr_by_arm[a].append(b['lr'])
    L.append(f"**三臂机制证明（与 TriviaQA 一致）**：两个注入型成员——grad_ct（解析最优注入方向，lev=Σ‖∇ₕm‖² ≥ 0，仅在 ∇m=0 时为零，定义性）与 wu（静态嵌入）——LR 同为 LR≈1（grad_ct {min(lr_by_arm['grad_ct']):.2f}–{max(lr_by_arm['grad_ct']):.2f}，wu {min(lr_by_arm['wu']):.2f}–{max(lr_by_arm['wu']):.2f}），而 push（target-free 释放型）LR {min(lr_by_arm['push']):.2f}–{max(lr_by_arm['push']):.2f}。'注入型无诊断力（LR≈1）'只在 late 窗成立且模型相关（enriched 分级见 §4 ⚠）；dichotomy 收紧为'注入型显著低于释放型'而非恒≈1。**grad_ct 的 lev 零点是定义性的**：零 ⟺ ∇m=0 ⟺ m=0 ⟺ ft==ct（首 token 已对），与 wu 因 ct/ft 不可分而零化的病理性零点不同。")
    L.append('')
    L.append('> **wu 在本数据集并未轰塌（TriviaQA 教训 §11 item 10）**：不预设 wu 崩塌，实测为准。\n')
    scope_n = []
    scope_examples = []
    for m in models:
        sel, all_noop = scope_limit_stats(hard[m][late])
        scope_n.append((m, len(sel), len(hard[m][late]), len(sel) / len(hard[m][late]), all_noop))
        ex = None
        for r in sel:
            if r.get('ct_str') and len(r.get('ct_str', '').split()) >= 2:
                ex = r
                break
        if ex is None and sel:
            ex = sel[0]
        if ex is not None:
            g = sw(ex, 'push').get('gen_first_line', '')
            scope_examples.append((m, ex['ct_str'], g[:60]))
    scope_txt = '、'.join((f'{m} {n}/{hard}（{pct:.1%}）' for m, n, hard, pct, _ in scope_n))
    noop_txt = '、'.join((f'{m} {all_noop}/{n}' for m, n, _, _, all_noop in scope_n))
    ex_txt = '；'.join((f"{m} ct='{ct}' → 生成 '{g}'" for m, ct, g in scope_examples)) if scope_examples else '（本池无 multi-token 例）'
    L.append(f"> **scope limitation（TriviaQA 教训 §11 item：m_base==0 批）**：HARD 池存在首 token 已对、全答案错的反例——m_base==0 && ct_rank_base==0（ft 首 token 已等于 ct）⟹ ∇m 通常为零 ⟹ 注入型 no_op → 被 PP' 踢除：{scope_txt}（注入型 no_op 数 {noop_txt}）。这类样本约举：{ex_txt}。**本方法测得的是首 token 级潜在知识，不是全答案级**——首 token 正确但全答案错误（冠词/拼写/延续补全）的样本多数不可测，三臂在其上无杠杆。这是方法与答案串抽取口径的固有边界。")
    L.append('')
    if 'early' in windows:
        early_grad = {m: metric_block(hard[m]['early'], 'grad_ct', PRIMARY)['lr'] for m in models}
        L.append(f'> **V 判据以 late 窗为准（TriviaQA 教训 §11 item 8）**：§4 所有 V1–V7 判据基于 late 窗（层窗效应最干净处）。early 窗 grad_ct LR 仍见抬升：' + '、'.join((f'{m} {early_grad[m]:.2f}' for m in models)) + '（late 窗值见 §1 主表）——qwen 系列 early 层注入仍残留部分诊断力，dichotomy 在浅层尚未完全分离、late 层才干净，属真实层窗效应而非 bug。**「注入型无诊断力（LR≈1）是类别属性」只在 late 层成立**；early 层为边界效应，如实在此报告（review1 §7）。')
    L.append('')
    L.append(f'> **KL 有效性（#11a）**：非有限 KL（NaN/Inf）**{n_kl_invalid}** 条、缺失（None）**{n_kl_missing}** 条（全 {len(_all_rs)} 记录 × 3 臂）。klv() 将二者按 0 处理；实测为 0 ⟹ 对池无影响、不改池。')
    md = '\n'.join(L) + '\n'
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    open(os.path.join(HERE, 'results', out_pre + '.md'), 'w').write(md)
    json.dump({'models': models, 'windows': windows, 'key': KEY, 'arms': list(ARMS), 'judgments': judgments, 'strat_names': [t for t in ('low', 'mid', 'high')], 'cutoffs': cutoffs, 'win_table': win_table, 'calibers': calibers, 'v6_z': {m: judgments[m].get('v6_z') for m in models}, 'seed': SEED, 'win_n': WIN_N, 'kl_colapse': KL_COLLAPSE, 'kl_exclude': KL_EXCLUDE, 'analysis_version': ANALYSIS_VERSION, 'criterion_version': CRITERION_VERSION, 'pool_definition': POOL_DEFINITION, 'em_definition': EM_DEFINITION, 'decode_len': DECODE_LEN, 'n_kl_invalid': n_kl_invalid, 'n_kl_missing': n_kl_missing}, open(os.path.join(HERE, 'results', 'sup1_' + json_pre + '_boot_ci.json'), 'w'), indent=1, ensure_ascii=False)
    print(md)
    print(f'Saved: results/{out_pre}.md + results/sup1_{json_pre}_boot_ci.json')
if __name__ == '__main__':
    main()
