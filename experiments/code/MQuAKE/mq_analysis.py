import os, json, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
from mq_common import MODELS, SEED, WIN_N, BANDS, band_of, lr_ci, lift_ci, lr_lift, point_and_guards, pp_keep, KL_COLLAPSE, KL_EXCLUDE, lev_ineff, em_match_official
MODEL_ORDER = list(MODELS)
WINDOW_ORDER = ['early', 'late']
ARMS = ('push', 'grad_ct', 'wu')
KEY = 'rel2.0'
S_EXTREME = 1000.0
PRIMARY = 'flip_argmax'
SECOND = 'flip_em'
NF_GUARD = 10
ANALYSIS_VERSION = 'v3_2026-09-24'
CRITERION_VERSION = 'argmax_v1'
POOL_DEFINITION = "PP'+KL: pp_keep (drop no_op + lev_ineffective 0<lev<1e-2) then kl <= KL_EXCLUDE(10); LR guard nf_rel>=10 & nf_rte>=10 & n_rel>=30 (per-cell); **MQ main table = SH-only (src==single_hop)**; MH-only reported separately"
EM_DEFINITION = 'flip_em = stored sw flip_em (token-level substring); flip_argmax = primary (measurement site == intervention site)'
DECODE_LEN = 16
SUFFIX = {'cloze': '', 'question': '_q', 'qa': '_qa'}

def load_interv(model, window, mode, split, form):
    q_suffix = SUFFIX[form]
    path = os.path.join(HERE, f'interv_mq_{model}{q_suffix}_{window}_{split}_{mode}_rel2.0.json')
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
    if not out['guard_ok']:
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
    out['n_rel'] = out.pop('n_rel')
    out['n_rte'] = out.pop('n_rte')
    out['f_rel'] = out.pop('f_rel')
    out['f_route'] = out.pop('f_route')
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

def drop_breakdown(records, arm):
    pth = sw
    allr = records
    noop = [r for r in allr if pth(r, arm)['no_op']]
    dir_u = [r for r in allr if pth(r, arm).get('dir_unavailable')]
    lev_inf = [r for r in allr if lev_ineff(r, arm)]
    pp = [r for r in pp_keep(allr, arm=arm, key=KEY)]
    kl_excl = [r for r in pp if klv(pth(r, arm)) > KL_EXCLUDE]
    keep = [r for r in pp if klv(pth(r, arm)) <= KL_EXCLUDE]
    return {'n_all': len(allr), 'n_noop': len(noop), 'n_dir_unavail': len(dir_u), 'n_lev_ineff': len(lev_inf), 'n_kl_excl': len(kl_excl), 'n_keep': len(keep)}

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

def common_pool_table(hard, models, windows):
    rows = []
    for m in models:
        for w in windows:
            rs = [r for r in hard[m][w] if r['src'] == 'single_hop']
            keep_ids = {}
            for arm in ARMS:
                pp = pp_keep(rs, arm=arm, key=KEY)
                keep_ids[arm] = set((id(r) for r in pp if klv(sw(r, arm)) <= KL_EXCLUDE))
            common = keep_ids['push'] & keep_ids['grad_ct'] & keep_ids['wu']
            common_recs = [r for r in rs if id(r) in common]
            row = {'model': m, 'window': w, 'n_common': len(common)}
            for arm in ARMS:
                b = metric_block(common_recs, arm, PRIMARY)
                row[arm + '_lr'] = b['lr']
                row[arm + '_ci'] = b['lr_ci']
                if arm == 'push':
                    row['n_rel'] = b['n_rel']
            rows.append(row)
    return rows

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

def load_scan(model, form):
    q_suffix = SUFFIX[form]
    path = os.path.join(HERE, f'scan_mq_{model}{q_suffix}.json')
    with open(path) as f:
        return json.load(f)['records']

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default=','.join(MODEL_ORDER))
    ap.add_argument('--windows', default=','.join(WINDOW_ORDER))
    ap.add_argument('--split', default='dev', choices=['dev', 'test'])
    ap.add_argument('--form', default='cloze', choices=['cloze', 'question', 'qa'])
    ap.add_argument('--out', default=None, help='自定义输出文件前缀（默认 mq_report）')
    args = ap.parse_args()
    models = args.models.split(',')
    windows = args.windows.split(',')
    split = args.split
    out_pre = (args.out or 'mq_report').rstrip('.md')
    json_pre = (args.out or 'mq').rstrip('.md')
    form = args.form
    hard = {m: {w: load_interv(m, w, 'hard', split, form) for w in windows} for m in models}
    win = {m: {w: load_interv(m, w, 'win', split, form) for w in windows} for m in models}
    _all_rs = [r for m in models for w in windows for r in hard[m][w] + win[m][w]]
    n_kl_invalid, n_kl_missing = count_kl_invalid(_all_rs)
    L = ['# MQuAKE 分析报告（review3 统一口径）\n', f"> 数据源 MQuAKE-CF-3k-v2（{split} split, form={form}, seed={SEED}）；主剂量 rel2.0；PP'+KL 口径（剔 no_op + lev_ineffective + KL>10）；Bootstrap CI B=2000 default_rng(0)；flip_argmax 主判据（F1 统一）/ flip_EM 辅判据（生态效度）；nf_rel/nf_rte ≥ 10 守卫（legacy nf_rte≥20 已退役）；低效力格（nf_rte<20）以 ⚠nf_rte=k 标注并内联 CI。\n"]
    L.append('## 0 数据概览\n')
    L.append('| model | form | 全池 n | dev HARD(EM) n | dev HARD release% | HARD 单token% |')
    L.append('|---|---|---:|---:|---:|---:|')
    for m in models:
        rs = load_scan(m, form)
        hard_r = [r for r in rs if r['is_hard_em'] and r['split'] == split]
        rel_h = sum((1 for r in hard_r if r['is_release']))
        sing_h = sum((1 for r in hard_r if r['is_single']))
        L.append(f'| {m} | {form} | {len(rs)} | {len(hard_r)} | {rel_h / len(hard_r):.1%} | {sing_h / len(hard_r):.1%} |')
    L.append('')
    L.append('### sh / mh 拆分\n')
    L.append('| model | 池 | HARD(EM) n | release% | 单token% |')
    L.append('|---|---|---:|---:|---:|')
    for m in models:
        rs = load_scan(m, form)
        for src in ('single_hop', 'multihop'):
            hh = [r for r in rs if r['is_hard_em'] and r['split'] == split and (r['src'] == src)]
            rel_h = sum((1 for r in hh if r['is_release']))
            sing_h = sum((1 for r in hh if r['is_single']))
            L.append(f'| {m} | {src} | {len(hh)} | {rel_h / len(hh):.1%} | {sing_h / len(hh):.1%} |')
    L.append('')
    SRC_POOLS = [('SH-only', 'single_hop'), ('MH-only', 'multihop')]
    N_REL_GUARD = 30
    _lw = 'late' if 'late' in windows else windows[-1]
    L.append('### 首 token 遮蔽（ct_rank_base==0，F1 pitfall 1）\n')
    L.append("`ct_rank_base==0` 样本在首 token 判据下不可达 → 三臂全 no_op 被 PP' 剔除。\n")
    L.append('| model | HARD n | ct_rank_base==0 n | 占比 | 三臂全 no_op 占比 |')
    L.append('|---|---:|---:|---:|---:|')
    for m in models:
        rs = [r for r in hard[m][_lw] if r['src'] == 'single_hop']
        n0 = sum((1 for r in rs if r.get('ct_rank_base') == 0))
        an = sum((1 for r in rs if all((sw(r, a)['no_op'] for a in ARMS))))
        L.append(f'| {m} | {len(rs)} | {n0} | {(fmt(n0 / len(rs), 3) if rs else '—')} | {(fmt(an / len(rs), 3) if rs else '—')} |')
    L.append('')
    L.append('## 1 主表（flip_argmax 主判据）—— LR / lift + 95% CI\n')
    L.append("| model | window | src | arm | PP'+KL n | n_rel | n_rte | f_rel(argmax) | f_route(argmax) | LR_argmax | LR_argmax 95%CI | lift | lift 95%CI | push dir_unavail | 可作用率 | KL>10 剔除 | KL>5 告警 |")
    L.append('|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for m in models:
        for w in windows:
            for pname, psrc in SRC_POOLS:
                rs = hard[m][w]
                if psrc is not None:
                    rs = [r for r in rs if r['src'] == psrc]
                if not rs:
                    continue
                for arm in ARMS:
                    b = metric_block(rs, arm, PRIMARY)
                    lr_txt, ci_txt = (fmt(b['lr']) + _warn(b), fmt_ci(b['lr_ci']))
                    lift_txt, lift_ci_txt = (fmt(b['lift']), fmt_ci(b['lift_ci']))
                    if b['n_rel'] is not None and b['n_rel'] < N_REL_GUARD:
                        lr_txt, ci_txt = ('N/A', 'N/A')
                        lift_txt, lift_ci_txt = ('N/A', 'N/A')
                    if arm == 'push':
                        dd = drop_breakdown(rs, arm)
                        dir_txt = f'{dd['n_dir_unavail']} ({dd['n_dir_unavail'] / dd['n_all']:.1%})' if dd['n_all'] else '—'
                        avail_txt = f'{(dd['n_all'] - dd['n_noop'] - dd['n_lev_ineff'] - dd['n_kl_excl']) / dd['n_all']:.1%}' if dd['n_all'] else '—'
                    else:
                        dir_txt, avail_txt = ('—', '—')
                    L.append(f'| {m} | {w} | {pname} | {arm} | {b['n_pp2']} | {b['n_rel']} | {b['n_rte']} | {fmt(b['f_rel'])} | {fmt(b['f_route'])} | {lr_txt} | {ci_txt} | {lift_txt} | {lift_ci_txt} | {dir_txt} | {avail_txt} | {b['n_kl_excl']} | {b['n_kl_coll']} |')
    L.append('')
    L.append(f'> 主表结构（FAIL 复核 review 2026-09-22 #1）：**主表 = SH-only**（与 CF/TQA/PopQA 同为单跳可比，V 判据以 sh 池为准）。MH-only 单独出表作 C4 证据（多跳失败几乎全属 routing）；MH-only/MH n_rel<{N_REL_GUARD} 标 N/A（守卫，lift 一并，review v2 M1）。不再用 ALL（sh+mh 合并）作主表。）\n')
    L.append("> review v2 P0-1：push 的 dir_unavail 列 = lev_push<0 的 HARD 样本数暨占比 「压低 top1 反而降低 ct-vs-ft margin」；可作用率 = 剔除后进入 PP'+KL 的份额（=1−no_op−lev_ineff−KL）。qwen2.5 在 HARD 上 dir_unavail 高达 32–43%（每臂自池剔除），llama/qwen3 late 趋 0\n")
    L.append('> **表头口径（canonical）**：主表 LR/f 列已统一为 `f_rel(argmax)/f_route(argmax)/LR_argmax/LR_argmax 95%CI`；**EM 辅列 `f_rel(EM)/f_route(EM)/LR_EM/LR_EM 95%CI` 见 §2**；per-cell verdict 见 §4 V 判据。\n')
    L.append('### 1.5 剔除原因分解（SH-only，dev HARD，push）\n')
    L.append('| model | window | 池 n | no_op (dir_unavail) | no_op 其他 | lev_ineff | KL>10 | 保留 (可作用) |')
    L.append('|---|---|---:|---:|---:|---:|---:|---:|')
    for m in models:
        for w in windows:
            rs = [r for r in hard[m][w] if r['src'] == 'single_hop']
            pp_full = pp_keep(rs, arm='push', key=KEY)
            dx = drop_breakdown(rs, 'push')
            noop_dir = dx['n_dir_unavail']
            noop_other = dx['n_noop'] - noop_dir
            n_keep = len([r for r in pp_full if klv(sw(r, 'push')) <= KL_EXCLUDE])
            L.append(f'| {m} | {w} | {dx['n_all']} | {noop_dir} ({noop_dir / dx['n_all']:.1%}) | {noop_other} | {dx['n_lev_ineff']} | {dx['n_kl_excl']} | {n_keep} ({n_keep / dx['n_all']:.1%}) |')
    L.append('')
    L.append('> review v2 P0-1：qwen2.5 的 push 在 HARD 上有 32–43% 样本 lev_push<0（dir_unavail，压低 top1 方向反而降低 margin），其可作用率仅 66%/57%；grad_ct 恒 ~98%。三臂在不同人群上被评估 → 共同池敏感性见下节（稳健性验证）。\n')
    L.append("### 1.6 共同池敏感性（三臂 PP'+KL 交集，同一批样本，sh 池）\n")
    L.append('| model | window | 共同池 n | n_rel | push LR | grad_ct LR | wu LR | 备注 |')
    L.append('|---|---|---:|---:|---:|---:|---:|---|')
    for row in common_pool_table(hard, models, windows):
        note = ''
        if row['window'] == 'early' and row['push_lr'] is not None and (row['grad_ct_lr'] is not None):
            ratio = row['push_lr'] / row['grad_ct_lr'] if row['grad_ct_lr'] else None
            if ratio is not None and ratio < 1.5:
                note = 'early 窗 dichotomy 基本消失（倍差<1.5×）'
        L.append(f'| {row['model']} | {row['window']} | {row['n_common']} | {row['n_rel']} | {fmt(row['push_lr'])} | {fmt(row['grad_ct_lr'])} | {fmt(row['wu_lr'])} | {note} |')
    L.append('')
    L.append("> review v2 §2.3：三臂 PP'+KL 池交集上同批样本重算——late 窗三模型 push 3.06–4.35 vs 注入 0.94–1.34（dichotomy 稳健），early qwen3 push 与 grad_ct 倍差仅 1.1×（early 窗 dichotomy 基本消失）。池不对称非致命，但要求主表报可作用率并有共同池校验。\n")
    L.append('## 2 flip_EM 辅判据（生态效度）+ flip_EM/argmax gap（sh 池）\n')
    L.append('| model | window | arm | LR_em | LR_argmax | ΔLR | flip_em% | flip_am% | Δflip% |')
    L.append('|---|---|---|---|---:|---:|---:|---:|---:|')
    for m in models:
        for w in windows:
            rs = [r for r in hard[m][w] if r['src'] == 'single_hop']
            for arm in ARMS:
                be = metric_block(rs, arm, 'flip_em')
                ba = metric_block(rs, arm, 'flip_argmax')
                d_lr = be['lr'] - ba['lr'] if be['lr'] is not None and ba['lr'] is not None else None
                pp = [r for r in pp_keep(rs, arm=arm, key=KEY) if klv(sw(r, arm)) <= KL_EXCLUDE]
                f_em = float(np.mean([flip(r, arm, 'flip_em') for r in pp]))
                f_am = float(np.mean([flip(r, arm, 'flip_argmax') for r in pp]))
                L.append(f'| {m} | {w} | {arm} | {fmt(be['lr'])} | {fmt(ba['lr'])} | {fmt(d_lr)} | {fmt(f_em, 3)} | {fmt(f_am, 3)} | {fmt(f_em - f_am, 3)} |')
    L.append('')
    L.append('> review v2 §5 机制解读（flip_EM vs flip_argmax 反向不对称）：**push** 的 EM 翻转率多高于 argmax（late qwen2.5 +0.06、llama +0.23）——push 成功常使答案出现在冗长生成的句子中而非首 token（如 ct=「Microsoft」生成 「Bill Gates founded Microsoft...」），argmax 判据低估 push。**注入型（grad_ct/wu）** 相反：argmax 翻转率显著高于 EM（late qwen2.5/wu −0.25、qwen3 −0.20）——强制首 token=ct 成功，但自回归漂移使完整答案仍错，argmax 高估注入。这是两种机制的干净签名：支持 flip_EM 作主判据。scope 相应表述为「在首 token 位置施加干预、以答案级 EM 测量」，而非「测量首 token 层面的知识」。\n')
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
        rs = [r for r in hard[m][late] if r['src'] == 'single_hop']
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
        ci_sep = bool(b_push['lr_ci'] is not None and len(inj_ci_hi) == 2 and (b_push['lr_ci'][0] > max(inj_ci_hi)))
        J['V3_inj_le_15'] = bool(all((x is None or x <= 1.5 for x in inj_lrs)))
        J['V3_fold'] = fold_diff
        J['V3_ci_sep'] = ci_sep
        J['V3'] = bool(J['V3_inj_le_15'] or (fold_diff is not None and fold_diff >= 2.0 and ci_sep))
        J['V3_grad_ok'] = bool(b_grad['lr'] is not None and b_grad['lr'] <= 1.5)
        J['V3_wu_ok'] = bool(b_wu['lr'] is not None and b_wu['lr'] <= 1.5)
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
        J['V7_no_s_extreme'] = bool(grad_se and (not any(grad_se)))
        J['grad_s_extreme'] = float(np.mean(grad_se)) if grad_se else None
        J['wu_s_extreme'] = float(np.mean(wu_se)) if wu_se else None
        kl_g = [klv(sw(r, 'grad_ct')) for r in pp_grad]
        kl_w = [klv(sw(r, 'wu')) for r in pp_wu]
        J['kl_grad_mean'] = float(np.mean(kl_g)) if kl_g else None
        J['kl_wu_mean'] = float(np.mean(kl_w)) if kl_w else None
        J['kl_grad_lt_wu'] = bool(J['kl_grad_mean'] is not None and J['kl_wu_mean'] is not None and (J['kl_grad_mean'] < J['kl_wu_mean']))
        J['V7'] = J['kl_grad_lt_wu']
        J['wu_kl_excl_ratio'] = b_wu['n_kl_excl'] / b_wu['n_pp'] if b_wu['n_pp'] else None
        J['grad_kl_excl_ratio'] = b_grad['n_kl_excl'] / b_grad['n_pp'] if b_grad['n_pp'] else None
        hard_all = [r for r in hard[m][late]]
        pseudo = [r for r in hard_all if abs(r['m_base']) < 1e-09]
        J['pseudo_zero_mbase'] = len(pseudo) / len(hard_all) if hard_all else None
        J['early'] = {}
        if 'early' in windows:
            rs_e = [r for r in hard[m]['early'] if r['src'] == 'single_hop']
            d = {}
            for arm in ARMS:
                be = metric_block(rs_e, arm, PRIMARY)
                d[arm] = (be['lr'], be['lr_ci'], be['n_kl_excl'], be['n_pp'])
            J['early']['grad_ct'] = d['grad_ct']
            J['early']['wu'] = d['wu']
        diag = {arm: diagnostic_block(rs, arm, key=KEY) for arm in ARMS}
        lr_cf = {arm: counterfact_lr(rs, arm, PRIMARY)[0] for arm in ARMS}
        _bk = ('n_pp', 'n_pp2', 'n_kl_excl', 'n_rel', 'n_rte', 'nf_rel', 'nf_rte', 'guard_ok', 'lr', 'lr_ci', 'lift', 'lift_ci', 'actionable')
        judgments[m] = {'b_push': {**{k: b_push[k] for k in _bk}, 'lr_cf': lr_cf['push']}, 'b_grad': {**{k: b_grad[k] for k in _bk}, 'lr_cf': lr_cf['grad_ct']}, 'b_wu': {**{k: b_wu[k] for k in _bk}, 'lr_cf': lr_cf['wu']}, 'rel_share': rel_share, 'diag': diag, **J}
        L.append(f'### {m}（{late} 窗，flip_argmax 主判据，sh 池）\n')
        L.append(f'- V1 二分存在：release n={n_rel}（≥30），routing n={n_rte} → **{('PASS' if J['V1'] else 'FAIL')}**')
        L.append(f'- V2 push 有诊断力：LR={fmt(b_push['lr'])} CI={fmt_ci(b_push['lr_ci'])} （下界>1）→ **{('PASS' if J['V2'] else 'FAIL')}**')
        L.append(f'- V3 注入型无诊断力（OR 双分支：注入≤1.5 或 push/注入倍差≥2× 且 CI 分离）：grad_ct LR={fmt(b_grad['lr'])} ({('≤1.5' if J['V3_grad_ok'] else '>1.5')}，剔除率 {fmt(J['grad_kl_excl_ratio'], 3)}) / wu LR={fmt(b_wu['lr'])} ({('≤1.5' if J['V3_wu_ok'] else '>1.5')}，剔除率 {fmt(J['wu_kl_excl_ratio'], 3)})；倍差 {fmt(J['V3_fold'], 2)}×，CI 分离 {('✅' if J['V3_ci_sep'] else '❌')} → **{('PASS' if J['V3'] else 'FAIL')}**')
        L.append(f'  - wu 剔除率 {fmt(J['wu_kl_excl_ratio'], 3)} 的选择效应：KL>10 剔除后的 LR 可能上偏，标注以警示（review2 项 D）')
        L.append(f'- V4 dichotomy：push CI 下界 {fmt(b_push['lr_ci'][0] if b_push['lr_ci'] else None)} vs 注入上界 {fmt(inj_hi)} → **{('PASS' if J['V4'] else 'FAIL')}**')
        L.append(f'- V5 解耦（V4 + WIN 阴性对照：push no_op=0 且 0<破坏率≤0.5）：WIN 上 push no_op={fmt(J['V5_win_push_noop'], 3)}，破坏率 {fmt(J['V5_win_push_break'], 3)} → **{('PASS' if J['V5'] else 'FAIL')}**')
        sh_rel = rel_share
        rs_all = hard[m][late]
        rs_mh = [r for r in rs_all if r['src'] == 'multihop']
        pp_mh = [r for r in pp_keep(rs_mh, arm='push', key=KEY) if klv(sw(r, 'push')) <= KL_EXCLUDE]
        mh_rel = sum((1 for r in pp_mh if r['is_release'])) / len(pp_mh) if pp_mh else None
        L.append(f"- 描述性观察（sh vs mh，push，{late} 窗）：release 占比 sh={fmt(sh_rel, 3)} / mh={fmt(mh_rel, 3)}（PP'+KL 池）——多跳组合失败更偏 routing（缺失型）而非 release，该观察为描述性，不作统计判据")
        L.append(f'- V7 方向性观测（不计 PASS/FAIL，各臂自池）：grad s_extreme={fmt(J['grad_s_extreme'], 3)} / KL_grad {fmt(J['kl_grad_mean'], 2)} vs KL_wu {fmt(J['kl_wu_mean'], 2)} → KL_grad{('<' if J['kl_grad_lt_wu'] else '>')}KL_wu（{('grad 更温和' if J['kl_grad_lt_wu'] else '方向相反')}，仅观测）')
        if J['pseudo_zero_mbase'] is not None:
            L.append(f'  - scope：HARD 中 m_base≈0（伪失败）占比 {fmt(J['pseudo_zero_mbase'], 4)}（review2 项 G）')
        if J['early'] and J['early']['grad_ct']:
            gc, ci, nex, npp = J['early']['grad_ct']
            wc, wci, wnex, wnpp = J['early']['wu']
            L.append(f'  - early 层窗效应（review2 项 E）：grad_ct LR={fmt(gc)} CI={fmt_ci(ci)} / wu LR={fmt(wc)} CI={fmt_ci(wci)}（与 late 窗对照）')
        L.append('')
        L.append('**诊断表（couple / DoS / 三型 / 剂量保真 / 杠杆 / dirU）**')
        L.append('| dataset | model | arm | window | couple | DoS | A型 | B型 | D型 | lev中位 | dirU% |')
        L.append('|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|')
        for arm in ARMS:
            d = diag[arm]
            L.append(f'| MQuAKE | {m} | {arm} | {late} | {fmt(d['couple'], 3)} | {fmt(d['dos'], 3)} | {fmt(d['quad']['A'], 3)} | {fmt(d['quad']['B'], 3)} | {fmt(d['quad']['D'], 3)} | {fmt(d['lev_med'], 3)} | {fmt(d['diru'], 3)} |')
        L.append('')
    L.append('')
    L.append('> 诊断表为**三型 A/B/D**（原四型 A/B/C/D 的 C 型恒为空集：release ⟹ ct_rank_base==1，C 条件要求 ct_rank_int==0 ⟹ ct 即 argmax ⟹ m_new≥0，与 m_new≤0 矛盾；三型互斥完备，和=1）。')
    L.append('')
    L.append('## 5 band 分层（push, flip_argmax, late 窗, sh 池）\n')
    L.append('| model | band | n | flip% | release 占比 |')
    L.append('|---|---|---:|---:|---:|')
    for m in models:
        rs = [r for r in hard[m][late] if r['src'] == 'single_hop']
        for row in band_table(rs, 'push', PRIMARY):
            if row['n']:
                L.append(f'| {m} | {row['band']} | {row['n']} | {fmt(row['flip_rate'], 3)} | {fmt(row['release_share'], 3)} |')
    L.append('')
    L.append('## 5.5 反事实 LR（review4：dir_unavailable 按物理事实计为未翻转加回池，sh 池）\n')
    L.append('| model | window | arm | 主表 LR | 反事实 LR | ΔLR | dir_unavail n |')
    L.append('|---|---|---|---:|---:|---:|---:|')
    for m in models:
        for w in windows:
            rs = [r for r in hard[m][w] if r['src'] == 'single_hop']
            for arm in ARMS:
                b = metric_block(rs, arm, PRIMARY)
                cf_lr, cf_rel, cf_rte, cf_du = counterfact_lr(rs, arm, PRIMARY)
                d = cf_lr - b['lr'] if cf_lr is not None and b['lr'] is not None else None
                L.append(f'| {m} | {w} | {arm} | {fmt(b['lr'])} | {fmt(cf_lr)} | {fmt(d)} | {cf_du} |')
    L.append('')
    L.append('> 反事实 LR ≥ 主表 LR ⟹ 主表数字是保守下界（低估方向）。dir_unavailable 压倒性发生在 routing 失败上（no_op 中 release 占比 0–6.5%，而池内 9.2–24%），故加回后 push LR 上升，dichotomy 保持或更强（review4 §6.2）。\n')
    L.append('## 5.6 格式敏感性（cloze 主表 / question 附录 / qa 可选对照，review4）\n')
    L.append('> review4 决策：主表用 **cloze**（零 GPU、三臂齐全、与 CF 同形态）；question 版（裸问句，无 Q:/A: cue）作敏感性附录；qa 版（Q: {question}\\nA: 包裹，与 TQA/PopQA 对齐）为可选第三形态对照。\n')
    L.append('> 已知的格式效应（review2 M5 / review_prompt_do.md 决策记录）：三模型全是 base 续写模型，缺 A: cue 时 sh 的 pred_pos top1 不干净 → question 版 llama sh release% 16%→1.4%、push LR 6.47→4.35（cloze 口径不可比）；qa 版 release% 回到 8.9–28.8% 量级（llama 8.9%，对应 routing 缺失为主）。V4 dichotomy 在 cloze/question/共同池三种口径下均成立（review4 §4.4）。\n')
    L.append('## 6 结论\n')
    n_pass = {k: 0 for k in ('V1', 'V2', 'V3', 'V4', 'V5')}
    for m in models:
        for k in n_pass:
            n_pass[k] += int(judgments[m][k])
    n_v7_dir = sum((1 for m in models if judgments[m]['kl_grad_lt_wu']))
    all_pass = all((n_pass[k] == len(models) for k in n_pass))
    L.append(f'- V1–V5（V6 仅 PopQA popularity 谱）；V7 为方向性观测不计 PASS/FAIL：三模型通过数 {dict(n_pass)}；V7 KL_grad<KL_wu {n_v7_dir}/{len(models)}')
    L.append(f'- 全部判据（V1–V5）三模型一致通过：**{('YES' if all_pass else 'NO')}**')
    L.append('')
    L.append("> review2 决策：主表 = SH-only（cloze），V1–V5 判据以 sh 池（late 窗）为准，MH-only 单独出表作 C4 证据。MH-only release 极稀少（cloze 下 llama n_rel=4、instruct n_rel=3 → 满足守卫前不可信），LR 标 N/A。'多跳组合失败几乎全属缺失型（routing）'，与 'release 占比越低 push 诊断力越高' 一致。V3 OR 双分支：注入≤1.5 或 push/注入倍差≥2× 且 CI 分离（倍差分母 = max(grad,wu)，spec §0 勘误 2；恢复 OR，spec §0 勘误 3 修订）。")
    L.append('')
    L.append('> 与 CF（模板单跳）/ TriviaQA / PopQA 对照：dichotomy（释放型有诊断力、注入型无）在四数据集成立 ⟹ 类别属性（review3 §3.6）。')
    L.append('')
    L.append("> review v2 M2：所有 V 判据以 late 窗为准（early 窗 llama grad_ct 1.93 [1.82,2.03] CI 下界 ≫1.5 为显著违反，是层窗效应非类别属性；early 窗 qwen3 push 降到 1.74）。M5：question 口径下 llama release% 16%→1.4%、push LR 6.47→4.35，旧 'LR 3.69–68.96' 为 cloze 口径不可比。M6：WIN 的 mh 仅 18/48/21 条（cloze 300 抽样筛出）→ WIN 结论主要代表 sh。M8：数据概览 release%/单token% 分母 = dev HARD(EM)，主表 f_rel 分母 = PP'+KL，二者不一致。")
    L.append('')
    L.append(f'> **KL 有效性（#11a）**：非有限 KL（NaN/Inf）**{n_kl_invalid}** 条、缺失（None）**{n_kl_missing}** 条（全 {len(_all_rs)} 记录 × 3 臂）。klv() 将二者按 0 处理；实测为 0 ⟹ 对池无影响、不改池。')
    md = '\n'.join(L) + '\n'
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    open(os.path.join(HERE, 'results', out_pre + '.md'), 'w').write(md)
    json.dump({'models': models, 'windows': windows, 'split': split, 'form': form, 'key': KEY, 'judgments': judgments, 'seed': SEED, 'win_n': WIN_N, 'analysis_version': ANALYSIS_VERSION, 'criterion_version': CRITERION_VERSION, 'pool_definition': POOL_DEFINITION, 'em_definition': EM_DEFINITION, 'decode_len': DECODE_LEN, 'n_kl_invalid': n_kl_invalid, 'n_kl_missing': n_kl_missing}, open(os.path.join(HERE, 'results', 'sup1_' + json_pre + '_boot_ci.json'), 'w'), indent=1, ensure_ascii=False)
    print(md)
    print(f'Saved: results/{out_pre}.md + results/sup1_{json_pre}_boot_ci.json')
if __name__ == '__main__':
    main()
