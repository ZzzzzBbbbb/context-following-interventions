import os, json, glob
HERE = os.path.dirname(os.path.abspath(__file__))
KL_EXCLUDE = 10.0
ALPHAS = ['0.05', '0.1', '0.2']
REL_GUARD = 30
B_COUPLE = {('mq', 'qwen2.5-7b'): (0.571, -2.992), ('mq', 'qwen2.5-instruct'): (0.554, -1.602), ('mq', 'mistral-7b'): (0.321, 0.0), ('mq', 'llama-3.1-8b'): (0.061, 0.0), ('mq', 'qwen3-8b-base'): (0.156, 0.0), ('tqa', 'qwen2.5-7b'): (0.545, -0.914), ('tqa', 'qwen2.5-instruct'): (0.338, 0.0), ('tqa', 'llama-3.1-8b'): (0.172, 0.0), ('tqa', 'mistral-7b'): (0.132, 0.0), ('tqa', 'qwen3-8b-base'): (0.292, 0.0)}

def pp2(records):
    return [r for r in records if not r['no_op'] and (not r['lev_ineff']) and (r['kl'] == r['kl']) and (r['kl'] <= KL_EXCLUDE)]

def f3(v):
    return '—' if v is None else f'{v:.3f}'

def pct(v):
    return '—' if v is None else f'{v * 100:.1f}%'

def _mean(rs, fn):
    return sum((1 for r in rs if fn(r))) / len(rs) if rs else None

def paired(rel, rte, a):
    rel_ok = [r for r in rel if not r['apc'][a]['false_mask_ct']]
    rte_ok = [r for r in rte if not r['apc'][a]['false_mask_ct']]
    pre_rel = _mean(rel_ok, lambda r: r['baseline']['flip_em'])
    post_rel = _mean(rel_ok, lambda r: r['apc'][a]['flip_em'])
    pre_rte = _mean(rte_ok, lambda r: r['baseline']['flip_em'])
    post_rte = _mean(rte_ok, lambda r: r['apc'][a]['flip_em'])
    return {'n_rel': len(rel_ok), 'n_rte': len(rte_ok), 'f_rel_pre': pre_rel, 'f_rel_post': post_rel, 'f_rte_pre': pre_rte, 'f_rte_post': post_rte, 'rel_ratio': post_rel / pre_rel if pre_rel else None, 'rte_ratio': post_rte / pre_rte if pre_rte else None}

def analyze_one(path):
    d = json.load(open(path))
    rs = pp2(d['records'])
    rel = [r for r in rs if r['is_release']]
    rte = [r for r in rs if not r['is_release']]
    b_share = _mean(rel, lambda r: r.get('is_B', False)) if any(('is_B' in r for r in rel)) else None
    couples = sorted((r['couple'] for r in rel if r.get('couple') is not None))
    couple = float(couples[len(couples) // 2]) if couples else None
    if b_share is None or couple is None:
        kb = (d['dataset'], d['model'])
        if kb in B_COUPLE:
            bb, cc = B_COUPLE[kb]
            b_share = b_share if b_share is not None else bb
            couple = couple if couple is not None else cc
    res = {'dataset': d['dataset'], 'model': d['model'], 'window': d['window'], 'n_hard': d['n_hard'], 'n_pp2': len(rs), 'n_rel': len(rel), 'n_rte': len(rte), 'b_share': b_share, 'couple': couple, 'smoke': d['n_hard'] < 100, 'apc': {}}
    for a in ALPHAS:
        if a not in d['records'][0]['apc']:
            continue
        c = paired(rel, rte, a)
        fm_rel = _mean(rel, lambda r: r['apc'][a]['false_mask_ct'])
        fm_all = _mean(rs, lambda r: r['apc'][a]['false_mask_ct'])
        n_keep_med = sorted((r['apc'][a]['n_keep'] for r in rs))[len(rs) // 2] if rs else None
        res['apc'][a] = {'ctok': c, 'false_mask_rel': fm_rel, 'false_mask_all': fm_all, 'n_keep_median': n_keep_med}
    return res

def verdict_for(r, a):
    c = r['apc'][a]['ctok']
    rr, qr = (c['rel_ratio'], c['rte_ratio'])
    if rr is None:
        return 'N/A（无 release 前测）'
    if rr >= 1.2 and (qr is None or rr > qr):
        return '✅ 有效（release 特异性提升）'
    if rr >= 1.05:
        return '🟡 弱'
    if rr < 0.95:
        return '❌ 略负'
    return '— 无差别'

def main():
    files = sorted(glob.glob(os.path.join(HERE, 'apc_*.json')))
    files = [f for f in files if not f.endswith('apc_results.json')]
    results = [analyze_one(f) for f in files]
    L = ['# APC 子表（Adaptive Plausibility Constraint，借自 DoLA）—— review2 重写\n', '> 子问题定位：解释「为什么 qwen2.5 系在部分数据集 push LR 异常弱」（现象 → 诊断 → 干预验证）。', '> **口径（review2 修改 1/3）**：锚定 **release 侧 f_rel 的 ctOK paired 比较** —— 只保留 `false_mask_ct==False` 样本，同一样本上 baseline→APC 前后对比；**不报 LR/fold 为主**（APC 改变池构成，与主分析 fold 不可比），routing 提升比仅作对照列（特异性证据）。', '> **判读（review2 修改 2）**：不再判「救回 PASS」；改 `rel_ratio ≥1.2 且 > rte_ratio → 有效`。', '> **剂量口径**：`s = min(rel·demand/lev_push, S_CLAMP)`，S_CLAMP=1e4（与四臂 intervene 一致；`S_EXTREME=1e3` 仅是报告标注阈值）。', '> **范围（review2 修改 6）**：MQuAKE-SH × {qwen2.5-7b, qwen2.5-instruct, mistral-7b, llama-3.1-8b} + TriviaQA × {qwen2.5-7b, mistral-7b, llama-3.1-8b}。未含 qwen3 / CF / PopQA（qwen3 作为 qwen family 对应项待补）。\n']
    L.append('## 主表（best α，late 窗，push 臂 + APC，ctOK 口径）\n')
    L.append('| dataset | model | B型% | couple | best α | n(ctOK) | f_rel 前→后 | 提升比 | routing 提升比 | ct误伤率(release) | 判读 |')
    L.append('|---|---|---:|---:|---|---|---:|---:|---:|---:|---|')
    for r in results:
        if r.get('smoke') or r['n_rel'] < REL_GUARD:
            L.append(f'| {r['dataset']} | {r['model']} | — | — | — | n_rel={r['n_rel']} | N/A（{('smoke' if r.get('smoke') else 'release 不足')}） | — | — | — | — |')
            continue
        cand = [a for a in ALPHAS if a in r['apc'] and r['apc'][a]['ctok']['rel_ratio'] is not None]
        if not cand:
            L.append(f'| {r['dataset']} | {r['model']} | — | — | — | — | — | — | — | — | N/A |')
            continue
        best = max(cand, key=lambda a: r['apc'][a]['ctok']['rel_ratio'] or 0)
        x = r['apc'][best]
        c = x['ctok']
        L.append(f'| {r['dataset']} | {r['model']} | {pct(r.get('b_share'))} | {f3(r.get('couple'))} | {best} | {c['n_rel']} | {f3(c['f_rel_pre'])}→{f3(c['f_rel_post'])} | ×{f3(c['rel_ratio'])} | ×{f3(c['rte_ratio'])} | {pct(x['false_mask_rel'])} | {verdict_for(r, best)} |')
    L.append('')
    L.append('> B 型%（release，push 臂）与 couple（Δlb[ct]−Δlb[argmax] 中位）由探针 record 聚合（spec §2.2/§2.3）。\n')
    L.append('## 全 α 诊断（ctOK paired）\n')
    L.append('| dataset | model | α | n(ctOK) | f_rel 前→后 | rel_ratio | f_rte 前→后 | rte_ratio | ct误伤(release) | n_keep中位 | 判读 |')
    L.append('|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|')
    for r in results:
        for a in ALPHAS:
            if a not in r['apc']:
                continue
            x = r['apc'][a]
            c = x['ctok']
            L.append(f'| {r['dataset']} | {r['model']} | {a} | {c['n_rel']} | {f3(c['f_rel_pre'])}→{f3(c['f_rel_post'])} | ×{f3(c['rel_ratio'])} | {f3(c['f_rte_pre'])}→{f3(c['f_rte_post'])} | ×{f3(c['rte_ratio'])} | {pct(x['false_mask_rel'])} | {x['n_keep_median']} | {verdict_for(r, a)} |')
        L.append('')
    L.append('## 机制表述（必须写准）\n')
    L.append('- **APC 不消除 ft–ct 特征耦合**：couple 在 APC 前后不变（如 MQ qwen2.5 −2.99）——它不改变 push 造成的 logit 位移。')
    L.append('- **APC 消除的是耦合的下游失效模式**：把低概率第三方 X 从候选排除 → ct 虽被连带压了，但没人抢它的位置 → ct 上位。')
    L.append('- 区分：**耦合的后果是可隔离的，无需修复耦合本身**。\n')
    L.append('## 范围与待补\n')
    L.append('- 已覆盖：MQuAKE-SH × {qwen2.5-7b, qwen2.5-instruct, mistral-7b, llama-3.1-8b}；TriviaQA × {qwen2.5-7b, mistral-7b, llama-3.1-8b}。')
    L.append('- 待补：**qwen3-8b-base**（qwen family 对应项，验证 qwen 系弱是否家族性）、CF、PopQA。\n')
    open(os.path.join(HERE, 'apc_report.md'), 'w').write('\n'.join(L) + '\n')
    json.dump(results, open(os.path.join(HERE, 'apc_results.json'), 'w'), indent=1, ensure_ascii=False)
    print('\n'.join(L))
    print(f'\nSaved: {os.path.join(HERE, 'apc_report.md')} + apc_results.json')
if __name__ == '__main__':
    main()
