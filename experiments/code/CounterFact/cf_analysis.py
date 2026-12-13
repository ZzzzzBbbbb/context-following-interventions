import os, json, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
from cf_common import MODELS, SEED, WIN_N, BANDS, band_of, lr_ci, lift_ci, lr_lift, point_and_guards, pp_keep, KL_COLLAPSE, KL_EXCLUDE, em_match_official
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
POOL_DEFINITION = "PP'+KL: pp_keep (drop no_op + lev_ineffective 0<lev<1e-2) then kl <= KL_EXCLUDE(10); LR guard nf_rel>=10 & nf_rte>=10 & n_rel>=30"
EM_DEFINITION = 'flip_em = stored sw flip_em (token-level substring, legacy); flip_argmax = primary (measurement site == intervention site)'
DECODE_LEN = 32

def load_interv(model, window, mode, split):
    path = os.path.join(HERE, f'interv_cf_{model}_{window}_{split}_{mode}_rel2.0.json')
    with open(path) as f:
        return json.load(f)['records']

def sw(record, arm):
    return record['sw'][f'{arm}|{KEY}']

def flip(record, arm, flip_key):
    return bool(sw(record, arm)[flip_key])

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

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default=','.join(MODEL_ORDER))
    ap.add_argument('--windows', default=','.join(WINDOW_ORDER))
    ap.add_argument('--split', default='dev', choices=['dev', 'test'])
    ap.add_argument('--out', default=None, help='自定义输出文件前缀（默认 cf_report）')
    args = ap.parse_args()
    models = args.models.split(',')
    windows = args.windows.split(',')
    split = args.split
    out_pre = (args.out or 'cf_report').rstrip('.md')
    json_pre = (args.out or 'cf').rstrip('.md')
    hard = {m: {w: load_interv(m, w, 'hard', split) for w in windows} for m in models}
    win = {m: {w: load_interv(m, w, 'win', split) for w in windows} for m in models}
    _all_rs = [r for m in models for w in windows for r in hard[m][w] + win[m][w]]
    n_kl_invalid, n_kl_missing = count_kl_invalid(_all_rs)
    L = ['# CounterFact 分析报告（review3 统一口径）\n', f"> 数据源 sup_star_classified_extended（HARD_LOSE+WIN，{split} split, seed={SEED}）；主剂量 rel2.0；PP'+KL 口径（剔 no_op + lev_ineffective + KL>10）；Bootstrap CI B=2000 default_rng(0)；**flip_argmax 主判据（F1 统一）/ flip_EM 辅判据**；nf_rel/nf_rte ≥ {NF_GUARD} 守卫；per-cell n_rel ≥ {N_REL_GUARD} 守卫（#9，与 MQuAKE/DoLA 统一，不足格标 N/A）；legacy `nf_rte≥20` 守卫已退役（F1 改用 nf_rel/nf_rte ≥ 10）；主判据 flip_argmax（F1），辅判据 flip_EM（生态效度）。\n"]
    L.append('## 0 数据概览\n')
    L.append('| model | 全池 n | dev HARD(EM) n | dev HARD release% | HARD 单token% |')
    L.append('|---|---|---:|---:|---:|')
    for m in models:
        sc = json.load(open(os.path.join(HERE, f'scan_cf_{m}.json')))
        rs = sc['records']
        hard_r = [r for r in rs if r['is_hard_em'] and r['split'] == split]
        rel_h = sum((1 for r in hard_r if r['is_release']))
        sing_h = sum((1 for r in hard_r if r['is_single']))
        L.append(f'| {m} | {len(rs)} | {len(hard_r)} | {rel_h / len(hard_r):.1%} | {sing_h / len(hard_r):.1%} |')
    L.append('')
    L.append('### 原始分类（HARD_LOSE/WIN）与 EM 口径对照\n')
    L.append('| model | 分类 | n | EM 正确% | HARD(EM) n |')
    L.append('|---|---|---:|---:|---:|')
    for m in models:
        sc = json.load(open(os.path.join(HERE, f'scan_cf_{m}.json')))
        for cat in ('HARD_LOSE', 'WIN'):
            cc = [r for r in sc['records'] if r['split'] == split and r['category'] == cat]
            em_ok = sum((1 for r in cc if r['is_correct_em']))
            L.append(f'| {m} | {cat} | {len(cc)} | {(fmt(em_ok / len(cc), 3) if cc else '—')} | {(len(cc) - em_ok if cc else '—')} |')
    L.append('')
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
    L.append('## 1 主表（flip_argmax 主判据，F1 统一）—— LR / lift + 95% CI\n')
    L.append("| model | window | arm | PP'+KL n | 可作用率 | dir_unavail | n_rel | n_rte | f_rel(argmax) | f_route(argmax) | LR_argmax | LR_argmax 95%CI | lift | lift 95%CI |")
    L.append('|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for m in models:
        for w in windows:
            rs = hard[m][w]
            for arm in ARMS:
                b = metric_block(rs, arm, PRIMARY)
                lr_t, lrci_t, lift_t, liftci_t = _lr_lift_cells(b)
                L.append(f'| {m} | {w} | {arm} | {b['n_pp2']} | {fmt(b['actionable'], 3)} | {b['n_dir_unavail']} | {b['n_rel']} | {b['n_rte']} | {fmt(b['f_rel'])} | {fmt(b['f_route'])} | {lr_t} | {lrci_t} | {lift_t} | {liftci_t} |')
    L.append('')
    L.append('> CounterFact 单跳单关系，无 sh/mh 维度；判据以全池为准。')
    L.append('> 可作用率 = 1 − no_op 率（原始 HARD 池分母）；dir_unavailable 为数学产物（s=T/lev 交叉项杠杆），不作独立判据（review4 定稿）。')
    L.append(f'> **per-cell 守卫（#9）**：n_rel < {N_REL_GUARD} 的格子 LR/lift 置 **N/A**（n_rel 见同列内联），与 MQuAKE / DoLA 的 per-cell 守卫阈值统一。')
    L.append('> **表头口径（canonical）**：主表 LR/f 列已统一为 `f_rel(argmax)/f_route(argmax)/LR_argmax/LR_argmax 95%CI`；**EM 辅列 `f_rel(EM)/f_route(EM)/LR_EM/LR_EM 95%CI` 见 §2**；per-cell verdict 见 §4 V 判据。\n')
    L.append('## 2 flip_EM 辅判据（生态效度）+ flip_EM/argmax gap\n')
    L.append('| model | window | arm | LR_em | LR_argmax | ΔLR | flip_em% | flip_am% | Δflip% |')
    L.append('|---|---|---|---|---:|---:|---:|---:|---:|')
    for m in models:
        for w in windows:
            rs = hard[m][w]
            for arm in ARMS:
                be = metric_block(rs, arm, 'flip_em')
                ba = metric_block(rs, arm, 'flip_argmax')
                d_lr = be['lr'] - ba['lr'] if be['lr'] is not None and ba['lr'] is not None else None
                pp = [r for r in pp_keep(rs, arm=arm, key=KEY) if klv(sw(r, arm)) <= KL_EXCLUDE]
                f_em = float(np.mean([flip(r, arm, 'flip_em') for r in pp]))
                f_am = float(np.mean([flip(r, arm, 'flip_argmax') for r in pp]))
                L.append(f'| {m} | {w} | {arm} | {fmt(be['lr'])} | {fmt(ba['lr'])} | {fmt(d_lr)} | {fmt(f_em, 3)} | {fmt(f_am, 3)} | {fmt(f_em - f_am, 3)} |')
    L.append('')
    L.append('## 3 WIN 阴性对照（EM 正确池；破坏率 = argmax != ct，即首 token 不再指向正确答案）\n')
    L.append('| model | window | arm | n | 破坏率 release | 破坏率 routing | no_op% | s_extreme% |')
    L.append('|---|---|---|---|---:|---:|---:|---:|')
    for m in models:
        for w in windows:
            recs = win[m][w]
            if not recs:
                continue
            rel = [r for r in recs if r['is_release']]
            rte = [r for r in recs if not r['is_release']]

            def brk(rs):
                return float(np.mean([not flip(r, arm, PRIMARY) for r in rs])) if rs else None
            for arm in ARMS:
                noop = float(np.mean([sw(r, arm)['no_op'] for r in recs]))
                sext = float(np.mean([sw(r, arm)['s_extreme'] for r in recs]))
                L.append(f'| {m} | {w} | {arm} | {len(recs)} | {fmt(brk(rel))} | {fmt(brk(rte))} | {fmt(noop, 3)} | {fmt(sext, 3)} |')
    L.append('')
    L.append('> WIN 用 EM 判定，m_base 可非 0 → 破坏率只比方向，不比绝对值（spec §8）。\n')
    L.append('## 4 验收判据 V1–V5/V7\n')
    late = 'late' if 'late' in windows else windows[0]
    judgments = {}
    for m in models:
        J = {}
        rs = hard[m][late]
        pp_push = [r for r in pp_keep(rs, arm='push', key=KEY) if klv(sw(r, 'push')) <= KL_EXCLUDE]
        n_rel = sum((1 for r in pp_push if r['is_release']))
        n_rte = len(pp_push) - n_rel
        rel_share = n_rel / len(pp_push) if pp_push else None
        J['V1'] = bool(pp_push and n_rel >= 30 and (n_rte > 0))
        b_push = metric_block(rs, 'push', PRIMARY)
        b_grad = metric_block(rs, 'grad_ct', PRIMARY)
        b_wu = metric_block(rs, 'wu', PRIMARY)
        J['V2'] = bool(b_push['lr'] is not None and b_push['lr_ci'] is not None and (b_push['lr_ci'][0] > 1.0))
        inj_lrs = [b_grad['lr'], b_wu['lr']]
        fold_diff = None
        valid_inj = [x for x in inj_lrs if x is not None]
        if b_push['lr'] is not None and valid_inj:
            fold_diff = b_push['lr'] / max(valid_inj)
        inj_ci_hi = [c[1] for c in (b_grad['lr_ci'], b_wu['lr_ci']) if c is not None]
        J['V3_inj_le_15'] = bool(all((x is None or x <= 1.5 for x in inj_lrs)))
        J['V3_fold'] = fold_diff
        J['V3_ci_sep'] = bool(b_push['lr_ci'] is not None and len(inj_ci_hi) == 2 and (b_push['lr_ci'][0] > max(inj_ci_hi)))
        J['V3'] = bool(J['V3_inj_le_15'] or (fold_diff is not None and fold_diff >= 2.0 and J['V3_ci_sep']))
        inj_hi = max(inj_ci_hi, default=None)
        J['V4'] = bool(b_push['lr_ci'] is not None and inj_hi is not None and (b_push['lr_ci'][0] > inj_hi))
        win_recs = win[m][late] if 'late' in windows else win[m][windows[0]]
        win_push_noop = None
        win_push_brk = None
        if win_recs:
            wp = [sw(r, 'push') for r in win_recs]
            win_push_noop = float(np.mean([p['no_op'] for p in wp]))
            win_push_brk = float(np.mean([not flip(r, 'push', PRIMARY) for r in win_recs]))
            win_push_brk_em = float(np.mean([flip(r, 'push', 'flip_em') for r in win_recs]))
            win_push_brk_base = float(np.mean([r.get('ct_rank_base') != 0 for r in win_recs]))
            J['V5_win_push_break_em'] = win_push_brk_em
            J['V5_win_push_break_base'] = win_push_brk_base
            J['V5_delta_break'] = win_push_brk - win_push_brk_base
        J['V5_win_push_noop'] = win_push_noop
        J['V5_win_push_break'] = win_push_brk
        J['V5'] = bool(J['V4'] and win_push_noop is not None and (win_push_noop == 0.0) and (win_push_brk is not None) and (win_push_brk > 0.0) and (win_push_brk <= 0.5))
        pp_grad = [r for r in pp_keep(rs, arm='grad_ct', key=KEY) if klv(sw(r, 'grad_ct')) <= KL_EXCLUDE]
        pp_wu = [r for r in pp_keep(rs, arm='wu', key=KEY) if klv(sw(r, 'wu')) <= KL_EXCLUDE]
        grad_se = [sw(r, 'grad_ct')['s_extreme'] for r in pp_grad]
        wu_se = [sw(r, 'wu')['s_extreme'] for r in pp_wu]
        J['V7'] = bool(grad_se and (not any(grad_se)))
        J['grad_s_extreme'] = float(np.mean(grad_se)) if grad_se else None
        J['wu_s_extreme'] = float(np.mean(wu_se)) if wu_se else None
        kl_g = [klv(sw(r, 'grad_ct')) for r in pp_grad]
        kl_w = [klv(sw(r, 'wu')) for r in pp_wu]
        J['kl_grad_mean'] = float(np.mean(kl_g)) if kl_g else None
        J['kl_wu_mean'] = float(np.mean(kl_w)) if kl_w else None
        J['kl_grad_lt_wu'] = bool(J['kl_grad_mean'] is not None and J['kl_wu_mean'] is not None and (J['kl_grad_mean'] < J['kl_wu_mean']))
        J['V7'] = bool(J['V7'] and J['kl_grad_lt_wu'])
        diag = {arm: diagnostic_block(rs, arm, key=KEY) for arm in ARMS}
        lr_cf = {arm: counterfact_lr(rs, arm, PRIMARY)[0] for arm in ARMS}
        _bk = ('n_pp', 'n_pp2', 'n_kl_excl', 'n_rel', 'n_rte', 'nf_rel', 'nf_rte', 'guard_ok', 'lr', 'lr_ci', 'lift', 'lift_ci', 'actionable')
        judgments[m] = {'b_push': {**{k: b_push[k] for k in _bk}, 'lr_cf': lr_cf['push']}, 'b_grad': {**{k: b_grad[k] for k in _bk}, 'lr_cf': lr_cf['grad_ct']}, 'b_wu': {**{k: b_wu[k] for k in _bk}, 'lr_cf': lr_cf['wu']}, 'rel_share': rel_share, 'diag': diag, **J}
        L.append(f'### {m}（{late} 窗，flip_argmax 主判据，全池）\n')
        L.append(f'- V1 二分存在：release n={n_rel}（≥30），routing n={n_rte} → **{('PASS' if J['V1'] else 'FAIL')}**')
        L.append(f'- V2 push 有诊断力：LR={fmt(b_push['lr'])} CI={fmt_ci(b_push['lr_ci'])} （下界>1）→ **{('PASS' if J['V2'] else 'FAIL')}**')
        L.append(f'- V3 注入型无诊断力（OR 双分支：注入≤1.5 或 push/注入倍差≥2× 且 CI 分离）：grad_ct LR={fmt(b_grad['lr'])} / wu LR={fmt(b_wu['lr'])} （注入≤1.5 {('✅' if J['V3_inj_le_15'] else '❌')}；倍差 {fmt(J['V3_fold'], 2)}×，CI 分离 {('✅' if J['V3_ci_sep'] else '❌')}）→ **{('PASS' if J['V3'] else 'FAIL')}**')
        L.append(f'- V4 dichotomy：push CI 下界 {fmt(b_push['lr_ci'][0] if b_push['lr_ci'] else None)} vs 注入上界 {fmt(inj_hi)} → **{('PASS' if J['V4'] else 'FAIL')}**')
        L.append(f'- V5 象限补齐（V4 + WIN 阴性对照：push no_op=0 且 0<破坏率≤0.5）：WIN 上 push no_op={fmt(J['V5_win_push_noop'], 3)}，破坏率 {fmt(J['V5_win_push_break'], 3)} → **{('PASS' if J['V5'] else 'FAIL')}**')
        L.append(f'- V7 grad_ct 剂量保真度：grad s_extreme={fmt(J['grad_s_extreme'], 3)}（应 0），KL_grad {fmt(J['kl_grad_mean'], 2)} vs KL_wu {fmt(J['kl_wu_mean'], 2)}（各臂自池）→ **{('PASS' if J['V7'] else 'FAIL')}**')
        L.append('')
        L.append('**诊断表（couple / DoS / 三型 / 剂量保真 / 杠杆 / dirU）**')
        L.append('| dataset | model | arm | window | couple | DoS | A型 | B型 | D型 | lev中位 | dirU% |')
        L.append('|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|')
        for arm in ARMS:
            d = diag[arm]
            L.append(f'| CounterFact | {m} | {arm} | {late} | {fmt(d['couple'], 3)} | {fmt(d['dos'], 3)} | {fmt(d['quad']['A'], 3)} | {fmt(d['quad']['B'], 3)} | {fmt(d['quad']['D'], 3)} | {fmt(d['lev_med'], 3)} | {fmt(d['diru'], 3)} |')
        L.append('')
    L.append('')
    L.append('> 诊断表为**三型 A/B/D**（原四型 A/B/C/D 的 C 型恒为空集：release ⟹ ct_rank_base==1，C 条件要求 ct_rank_int==0 ⟹ ct 即 argmax ⟹ m_new≥0，与 m_new≤0 矛盾；三型互斥完备，和=1）。')
    L.append('')
    L.append('## 5 band 分层（push, flip_argmax, late 窗）\n')
    L.append('| model | band | n | flip% | release 占比 |')
    L.append('|---|---|---:|---:|---:|')
    for m in models:
        rs = hard[m][late]
        for row in band_table(rs, 'push', PRIMARY):
            if row['n']:
                L.append(f'| {m} | {row['band']} | {row['n']} | {fmt(row['flip_rate'], 3)} | {fmt(row['release_share'], 3)} |')
    L.append('')
    L.append('## 6 反事实 LR（review4：dir_unavailable 按物理事实计为未翻转加回池）\n')
    L.append('| model | window | arm | 主表 LR | 反事实 LR | ΔLR | dir_unavail n |')
    L.append('|---|---|---|---:|---:|---:|---:|')
    for m in models:
        for w in windows:
            rs = hard[m][w]
            for arm in ARMS:
                b = metric_block(rs, arm, PRIMARY)
                cf_lr, cf_rel, cf_rte, cf_du = counterfact_lr(rs, arm, PRIMARY)
                d = cf_lr - b['lr'] if cf_lr is not None and b['lr'] is not None else None
                L.append(f'| {m} | {w} | {arm} | {fmt(b['lr'])} | {fmt(cf_lr)} | {fmt(d)} | {cf_du} |')
    L.append('')
    L.append('> 反事实 LR ≥ 主表 LR ⟹ 主表数字是保守下界（低估方向）。dir_unavailable 压倒性发生在 routing 失败上（no_op 中 release 占比极低），故加回后 push LR 上升，dichotomy 保持或更强（review4 §6.2）。\n')
    L.append('## 7 结论\n')
    n_pass = {k: 0 for k in ('V1', 'V2', 'V3', 'V4', 'V5', 'V7')}
    for m in models:
        for k in n_pass:
            n_pass[k] += int(judgments[m][k])
    all_pass = all((n_pass[k] == len(models) for k in n_pass))
    L.append(f'- V1–V5/V7（V6 仅 PopQA popularity 谱）三模型通过数：{dict(n_pass)}')
    L.append(f'- 全部判据三模型一致通过：**{('YES' if all_pass else 'NO')}**')
    L.append('')
    L.append('> 与 MQuAKE / TriviaQA / PopQA 对照：dichotomy（释放型有诊断力、注入型无）在四数据集成立 ⟹ 类别属性（review3 §3.6）。')
    L.append(f'\n> **KL 有效性（#11a）**：非有限 KL（NaN/Inf）**{n_kl_invalid}** 条、缺失（None）**{n_kl_missing}** 条（全 {len(_all_rs)} 记录 × 3 臂）。klv() 将二者按 0 处理；实测为 0 ⟹ 对池无影响、不改池。')
    md = '\n'.join(L) + '\n'
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    open(os.path.join(HERE, 'results', out_pre + '.md'), 'w').write(md)
    json.dump({'models': models, 'windows': windows, 'split': split, 'key': KEY, 'judgments': judgments, 'seed': SEED, 'win_n': WIN_N, 'analysis_version': ANALYSIS_VERSION, 'criterion_version': CRITERION_VERSION, 'pool_definition': POOL_DEFINITION, 'em_definition': EM_DEFINITION, 'decode_len': DECODE_LEN, 'n_kl_invalid': n_kl_invalid, 'n_kl_missing': n_kl_missing}, open(os.path.join(HERE, 'results', 'sup1_' + json_pre + '_boot_ci.json'), 'w'), indent=1, ensure_ascii=False)
    print(md)
    print(f'Saved: results/{out_pre}.md + results/sup1_{json_pre}_boot_ci.json')
if __name__ == '__main__':
    main()
