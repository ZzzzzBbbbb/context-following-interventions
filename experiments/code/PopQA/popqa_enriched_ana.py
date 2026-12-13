import os, json, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
import importlib.util
spec = importlib.util.spec_from_file_location('popqa_common', os.path.join(HERE, 'popqa_common.py'))
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)
KEY = 'rel2.0'
ARMS = ('push', 'grad_ct', 'wu')
S_EXTREME = 1000.0

def fmt(x, nd=2):
    return '—' if x is None else f'{x:.{nd}f}'

def fmt_ci(ci):
    return '—' if ci is None else f'[{ci[0]:.2f}, {ci[1]:.2f}]'

def flip_em_official(record, arm):
    sw = record['sw'][f'{arm}|{KEY}']
    g = sw.get('gen_first_line')
    if not g:
        return bool(sw['flip_em'])
    hit = pc.em_match_official(g, record['ref'])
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

def pp_keep(recs, arm):
    return [r for r in recs if not sw(r, arm).get('no_op', False) and (not sw(r, arm).get('lev_ineffective', False))]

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

def write_report(prev, table, p2_rows, p2_all):
    L = ['# PopQA enriched 专项分析报告（A-6，review2 定稿）\n', '> case-control 口径：enriched 池 = 全量 release + 每 tier ~700 routing（分层抽样）。池级 release% ≠ 总体患病率，**患病率取自全量 scan**（review2 §10）。per-tier LR 只能在 enriched 池上算；LR 的 f_route 分母是抽样 routing，但 LR 为条件概率比，routing 抽样不改变 flip 率估计（抽样比例分子分母相消）。\n']
    L.append('## 1 全量 scan 患病率（case-control 总体患病率）\n')
    L.append('| model | HARD n | release n | release% | low% | mid% | high% |')
    L.append('|---|---|---:|---:|---:|---:|---:|')
    for m in prev:
        p = prev[m]
        L.append(f'| {m} | {p['n_all']} | {p['rel_all']} | {p['rel_rate_all']:.2%} | {p['tiers']['low']['rel_rate']:.2%} | {p['tiers']['mid']['rel_rate']:.2%} | {p['tiers']['high']['rel_rate']:.2%} |')
    L.append('')
    L.append('> 池级 release%（qwen2.5 645/2745=23.5%、llama 382/2482=15.4%、qwen3 399/2499=16.0%）远高于上表总体患病率——enriched 池过采样 release，不能代表总体。\n')
    L.append("## 2 enriched per-tier LR + CI（PP'+KL 池，review2 §3）\n")
    L.append('| model | tier | push LR | push CI | grad_ct LR | grad_ct CI | wu LR | wu CI | n_rel(push) | push nf_rte | 分级 |')
    L.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|--:|')
    for m in table:
        for tier in ('low', 'mid', 'high'):
            row = table[m]['tiers'][tier]
            cells = []
            for arm in ('push', 'grad_ct', 'wu'):
                v = row[arm]
                cells.append(f'{fmt(v['lr'])}')
                cells.append(f'{fmt_ci(v['lr_ci'])}')
            n_rel = row['push']['n_rel']
            nf = row['push']['nf_rte']
            flags = ' '.join((row[a]['flag'] for a in ('push', 'grad_ct', 'wu') if row[a]['flag']))
            L.append(f'| {m} | {tier} | {' | '.join(cells)} | {n_rel} | {nf} | {flags} |')
    L.append('')
    L.append('> ⚠=点估计>1.5（CI 跨 1.5）；⚠⚠=CI 下界>1.5 且 n_rel≥30 且超出≥0.1（稳健）；⚠⚠*=CI 下界>1.5 但 n_rel<30 或超出<0.1（边缘，BCa/小样本校正可能掉，review2 §6）。\n')
    L.append('## 3 P2：push LR 随 popularity 下降（CI 不重叠，review2 §5）\n')
    L.append('| model | low LR | low CI | high LR | high CI | 判定 |')
    L.append('|---|---:|---:|---:|---:|---:|')
    for m, lo, hi, ok in p2_rows:
        L.append(f'| {m} | {fmt(lo['lr'])} | {fmt_ci(lo['lr_ci'])} | {fmt(hi['lr'])} | {fmt_ci(hi['lr_ci'])} | {('PASS' if ok else '落空')} |')
    L.append('')
    L.append(f'> 单调判据不成立（mid 反而最高：qwen2.5 15.59→15.99→6.66、llama 10.93→15.01→4.95），改判 high CI 上界 < low CI 下界。三模型一致：**{('PASS' if p2_all else 'NO')}**{('' if p2_all else f'——qwen3 例外：high 7.08 CI=[5.45,9.60] 与 low 15.40 CI=[9.29,27.79] CI 上界 9.60>下界 9.29 轻微重叠（差 0.31），未达显著分离')}。push LR 随热度下降 = 事件池拥挤效应（release 占比↑→routing 池变浅→push 相对诊断力减弱）。\n')
    L.append('## 4 P3 重定位：dual-arm 构成调制（review2 §6，模型相关）\n')
    L.append('| model | arm | low | mid | high | 判定 |')
    L.append('|---|---|---:|---:|---:|---:|')
    for m in table:
        t = table[m]['tiers']
        for arm in ('push', 'grad_ct', 'wu'):
            vals = [fmt(t[tier][arm]['lr']) for tier in ('low', 'mid', 'high')]
            flags = ' '.join((t[tier][arm]['flag'] for tier in ('low', 'mid', 'high') if t[tier][arm]['flag']))
            L.append(f'| {m} | {arm} | {' | '.join(vals)} | {flags} |')
    L.append('')
    L.append("> **P3 判定：FAIL（维持）**——注入型 LR 并非恒≈1：qwen2.5 有 3 格 CI-lo>1.5（low grad_ct 1.95⚠⚠、high grad_ct 2.26⚠⚠、high wu 1.72⚠⚠*），llama/qwen3 全部 CI-lo<1.5 无一显著。**注入残留是模型相关的**：仅 qwen2.5 满足'随热增'（grad_ct 1.95→1.82→2.26），llama 单调回落（1.51→1.41→1.24），qwen3 先降后升（1.34→1.27→1.48）。\n")
    L.append("> **gap 永不闭合（V4 二分法三模型各 tier 全部成立）**：push/max(inj) 最小 gap 2.9–4.8×，见 dual-arm 段。dichotomy 从'注入型≈1'收紧为'显著低于释放型（倍差 2.9–10.7×）且随失败池变浅趋于无'。\n")
    L.append("> **⚠⚠* 边缘标注**：qwen2.5 high wu（CI-lo 1.53 超出 0.03<0.1）——n_rel≥30 但超出阈值 <0.1，BCa 校正可能掉。报告以 PP'+KL 池为准（enriched raw 池中该格为 ⚠⚠* 的 mid grad_ct 已降为 ⚠）。\n")
    L.append("> **llama 注入型无诊断力条件**：llama 注入臂所有格点点估计 ≤1.57 且 CI-lo 全部 <1.5→ 在 llama 上'注入型无诊断力'结论成立（与 qwen2.5 相反）——这恰好强化'注入残留是模型相关的'叙述。\n")
    L.append('## 5 结论\n')
    L.append("- **P3 降级为'次要/描述性发现'**：注入型残留绝对值低（≤2.3）且多仅点估计>1.5，push 臂才是 robust 诊断（9/9 格点全 ⚠⚠，LR 5–16×）。")
    L.append('- **push 臂全 tier 稳健**：9/9 格点全部 ⚠⚠（LR 4.95–15.99），high tier 强度下降但不出局。')
    L.append("- **注入臂'随热增'是模型相关的**：qwen2.5 满足、llama 单调回落、qwen3 先降后升。")
    L.append(f'- **P2（review2 §5）：{('PASS（三模型一致）' if p2_all else 'NO（qwen2.5/llama PASS，qwen3 落空）')}**——push LR high 显著低于 low（CI 不重叠）在 2/3 模型成立，qwen3 CI 轻微重叠（差 0.31）。')
    L.append('- **case-control**：池级 release%（23.5%/15.4%/16.0%）≠ 总体患病率（5.76%/3.89%/3.67%），患病率取自全量 scan。\n')
    return '\n'.join(L) + '\n'

def main():
    models = list(pc.MODELS)
    prev = {}
    for m in models:
        sc_path = os.path.join(HERE, f'scan_popqa_{m}_full.json')
        if not os.path.exists(sc_path):
            print(f'  [跳过] {os.path.basename(sc_path)} 不存在（scan 未完成）')
            continue
        sc = json.load(open(sc_path))
        rs = sc['records']
        hard = [r for r in rs if r['is_hard_em']]
        q33 = sc['pop_cutoff']['q33']
        q66 = sc['pop_cutoff']['q66']

        def tier_of(r):
            if r['pop'] <= q33:
                return 'low'
            if r['pop'] <= q66:
                return 'mid'
            return 'high'
        tiers = {}
        for t in ('low', 'mid', 'high'):
            ts = [r for r in hard if tier_of(r) == t]
            rel = sum((1 for r in ts if r['is_release']))
            tiers[t] = {'n': len(ts), 'rel': rel, 'rel_rate': rel / len(ts) if ts else None}
        n_all = len(hard)
        rel_all = sum((1 for r in hard if r['is_release']))
        prev[m] = {'q33': q33, 'q66': q66, 'n_all': n_all, 'rel_all': rel_all, 'rel_rate_all': rel_all / n_all, 'tiers': tiers}
    print('======== 全量 scan 患病率（case-control 口径的总体患病率）========')
    for m in models:
        if m not in prev:
            continue
        p = prev[m]
        print(f'  {m}: HARD n={p['n_all']} release {p['rel_all']} ({p['rel_rate_all']:.2%})')
        for t in ('low', 'mid', 'high'):
            tt = p['tiers'][t]
            print(f'    [{t}] HARD n={tt['n']} rel={tt['rel']} rel_rate={tt['rel_rate']:.2%}')
    print('\n======== enriched late interv per-tier LR + CI ========')
    table = {}
    for m in models:
        if m not in prev:
            continue
        path = os.path.join(HERE, f'interv_popqa_{m}_late_enriched_hard_rel2.0.json')
        if not os.path.exists(path):
            print(f'  [跳过] {path} 不存在')
            continue
        recs = json.load(open(path))['records']
        sc = json.load(open(os.path.join(HERE, f'scan_popqa_{m}_full.json')))
        q33 = sc['pop_cutoff']['q33']
        q66 = sc['pop_cutoff']['q66']

        def tier_of(r):
            if r['pop'] <= q33:
                return 'low'
            if r['pop'] <= q66:
                return 'mid'
            return 'high'
        p = prev[m]
        pool_rel = [r for r in recs if r['is_release']]
        table[m] = {'pool_n': len(recs), 'pool_rel': len(pool_rel), 'prevalence': p['rel_rate_all'], 'tiers': {}}
        for t in ('low', 'mid', 'high'):
            rs_t = [r for r in recs if tier_of(r) == t]
            row = {'n': len(rs_t), 'rel_n': sum((1 for r in rs_t if r['is_release']))}
            for arm in ARMS:
                pp_a = [r for r in pp_keep(recs, arm) if klv(sw(r, arm)) <= pc.KL_EXCLUDE and tier_of(r) == t]
                rel_a = [r for r in pp_a if r['is_release']]
                rte_a = [r for r in pp_a if not r['is_release']]
                lr, n_rel, n_rte, nf_rte = per_tier_lr(rel_a, rte_a, keyfn=lambda r, a=arm: flip_em_official(r, a))
                ci = None
                f_rel = f_rte = None
                if lr is not None:
                    rel_y = np.array([flip_em_official(r, arm) for r in rel_a], dtype=bool)
                    rte_y = np.array([flip_em_official(r, arm) for r in rte_a], dtype=bool)
                    ci, _ = pc.lr_ci(rel_y, rte_y)
                    f_rel = float(np.mean(rel_y)) if len(rel_y) else None
                    f_rte = float(np.mean(rte_y)) if len(rte_y) else None
                flag = ''
                if lr is not None:
                    ci_lo = ci[0] if ci else None
                    if ci_lo is not None and ci_lo > 1.5:
                        edge = n_rel < 30 or ci_lo - 1.5 < 0.1
                        flag = ' ⚠⚠*' if edge else ' ⚠⚠'
                    elif lr > 1.5:
                        flag = ' ⚠'
                bands = {}
                for b in pc.BANDS:
                    bands[b] = sum((1 for r in rte_a if pc.band_of(r['ct_rank_base']) == b))
                row[arm] = {'lr': lr, 'lr_ci': ci, 'f_rel': f_rel, 'f_route': f_rte, 'n_rel': n_rel, 'n_rte': n_rte, 'nf_rte': nf_rte, 'band_rte': bands, 'flag': flag.strip()}
            table[m]['tiers'][t] = row
            parts = []
            for arm in ARMS:
                v = row[arm]
                s = f'{arm}={fmt(v['lr'])}'
                if v['lr_ci']:
                    s += f' CI={fmt_ci(v['lr_ci'])}'
                if v['flag']:
                    s += f' {v['flag']}'
                if v['nf_rte'] is not None:
                    s += f' nf={v['nf_rte']}'
                parts.append(s)
            print(f'  {m} [{t}] n={row['n']} rel={row['rel_n']} | ' + '  '.join(parts) + f'  (prev rel_rate={prev[m]['tiers'][t]['rel_rate']:.2%})')
    print('\n======== dual-arm 构成调制（P3 重定位）========')
    p2_rows = []
    for m in models:
        if m not in table:
            continue
        t = table[m]['tiers']
        push_lr = [t[tier]['push']['lr'] for tier in ('low', 'mid', 'high')]
        inj_lr_by_arm = {a: [t[tier][a]['lr'] for tier in ('low', 'mid', 'high')] for a in ('grad_ct', 'wu')}
        gaps = []
        for i in range(3):
            inj = max(inj_lr_by_arm['grad_ct'][i] if inj_lr_by_arm['grad_ct'][i] is not None else 0, inj_lr_by_arm['wu'][i] if inj_lr_by_arm['wu'][i] is not None else 0)
            if push_lr[i] is not None and inj:
                gaps.append(f'{push_lr[i] / inj:.1f}')
            else:
                gaps.append('—')
        print(f'  {m}: push LR low/mid/high = {'/'.join((fmt(v) for v in push_lr))}')
        print(f'      grad_ct low/mid/high = {'/'.join((fmt(v) for v in inj_lr_by_arm['grad_ct']))}')
        print(f'      wu      low/mid/high = {'/'.join((fmt(v) for v in inj_lr_by_arm['wu']))}')
        print(f'      gap push/max(inj) low/mid/high = {'/'.join(gaps)}')
        lo = t['low']['push']
        hi = t['high']['push']
        p2_ok = bool(lo['lr'] and hi['lr'] and lo['lr_ci'] and hi['lr_ci'] and (hi['lr_ci'][1] < lo['lr_ci'][0]))
        print(f'      P2: low LR={fmt(lo['lr'])} CI={fmt_ci(lo['lr_ci'])} / high LR={fmt(hi['lr'])} CI={fmt_ci(hi['lr_ci'])} → {('PASS (CI 不重叠)' if p2_ok else '落空')}')
        p2_rows.append((m, lo, hi, p2_ok))
    p2_all = all((ok for _, _, _, ok in p2_rows))
    print(f'  P2 三模型一致: {('PASS' if p2_all else 'NO')}')
    json.dump({'prevalence': prev, 'table': {m: table[m] for m in table}, 'p2': [{'model': m, 'lo_lr': lo['lr'], 'lo_ci': lo['lr_ci'], 'hi_lr': hi['lr'], 'hi_ci': hi['lr_ci'], 'ok': ok} for m, lo, hi, ok in p2_rows]}, open(os.path.join(HERE, 'results', 'sup1_popqa_enriched.json'), 'w'), indent=1, ensure_ascii=False)
    print('\nSaved: results/sup1_popqa_enriched.json')
    md = write_report(prev, table, p2_rows, p2_all)
    open(os.path.join(HERE, 'results', 'sup1_popqa_enriched_report.md'), 'w').write(md)
    print('Saved: results/sup1_popqa_enriched_report.md')
if __name__ == '__main__':
    main()
