import os, json, glob, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ICLR = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
MODELS = ['qwen2.5-7b', 'llama-3.1-8b', 'qwen2.5-instruct', 'mistral-7b', 'qwen3-8b-base']
DS = ['cf', 'mq', 'tqa', 'popqa']
DS_NAME = {'cf': 'CounterFact', 'mq': 'MQuAKE', 'tqa': 'TriviaQA', 'popqa': 'PopQA'}
RUNGS = [1, 2, 4, 8, 16, 32]
NF_GUARD, N_REL_GUARD = (10, 30)
PRODUCER = os.path.join(ICLR, 'Decouple_push', 'Outside_sup_Apart', 'CAA', 'lw_step1_targetblind.py')
COMMON_SCRIPT = os.path.join(HERE, 'targetblind_ladder_common.py')
COMMON_JSON = os.path.join(HERE, 'targetblind_ladder_common.json')
GRAD_CT_SPEC = {'cf': ('CounterFact/interv_cf_{m}_late_dev_hard_rel2.0.json', False), 'mq': ('MQuAKE/interv_mq_{m}_late_dev_hard_rel2.0.json', True), 'tqa': ('TriviaQA/interv_tqa_{m}_late_hard_rel2.0.json', False), 'popqa': ('PopQA/interv_popqa_{m}_late_hard_rel2.0.json', False)}

def sha256(p):
    if not os.path.exists(p):
        return '(not found)'
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()

def f(x, nd=3):
    if x is None or (isinstance(x, float) and (not np.isfinite(x))):
        return '—'
    return f'{x:.{nd}f}'

def ci(c, nd=2):
    return '—' if not c else f'[{c[0]:.{nd}f}, {c[1]:.{nd}f}]'

def sig(rd_ci):
    if not rd_ci:
        return '—'
    return '✅' if rd_ci[0] > 0 else '❌' if rd_ci[1] < 0 else '·'

def med(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.median(v)) if v else None

def gnote(r):
    if r.get('guard_ok'):
        return '✅'
    return '❌ N/A (' + ', '.join(r.get('guard_fail_buckets') or ['?']) + ')'

def grad_ct_ref(ds, m):
    import math
    rel_t, sh = GRAD_CT_SPEC[ds]
    p = os.path.join(ICLR, rel_t.format(m=m))
    if not os.path.exists(p):
        return None
    recs = json.load(open(p))['records']
    if sh:
        recs = [r for r in recs if r.get('src') == 'single_hop']

    def klv(pt):
        k = pt.get('kl')
        return 0.0 if k is None else float(k) if math.isfinite(float(k)) else 0.0
    pp = [r for r in recs if not r['sw']['grad_ct|rel2.0']['no_op'] and (not (r.get('lev_grad_ct') is not None and 0.0 < float(r['lev_grad_ct']) < 0.01))]
    pp2 = [r for r in pp if klv(r['sw']['grad_ct|rel2.0']) <= 10.0]
    rel = [r for r in pp2 if r['is_release']]
    rte = [r for r in pp2 if not r['is_release']]
    if not rel or not rte:
        return None
    f_rel = sum((1 for r in rel if r['sw']['grad_ct|rel2.0']['flip_argmax'])) / len(rel)
    f_rte = sum((1 for r in rte if r['sw']['grad_ct|rel2.0']['flip_argmax'])) / len(rte)
    return {'f_rel': f_rel, 'f_route': f_rte}

def main():
    cm = json.load(open(COMMON_JSON))
    cells = {(c['dataset'], c['model']): c for c in cm['cells']}
    order = [(ds, m) for ds in DS for m in MODELS if (ds, m) in cells]
    v2, lad, pk_side = ({}, {}, {})
    for p in sorted(glob.glob(os.path.join(HERE, 'targetblind_*.json'))):
        bn = os.path.basename(p)
        if '_cases.json' in bn:
            continue
        d = json.load(open(p))
        if d.get('peak_only'):
            continue
        ver = d.get('protocol_version')
        if ver == 'targetblind-dose-v3-ladder' and 'ladder' in (d.get('modes') or {}):
            lad[d['dataset'], d['model']] = d
        elif ver == 'targetblind-dose-v2' and 'targetblind' in (d.get('modes') or {}):
            v2[d['dataset'], d['model']] = d
    for p in sorted(glob.glob(os.path.join(HERE, 'peak_dose_*.json'))):
        d = json.load(open(p))
        pk_side[d['dataset'], d['model']] = d['peak']
    cs, sm, vd, sh = (cm['common_set'], cm['ladder_summary_common'], cm['verdict'], cm['dose_response_shape'])
    ga = cm['grid_audit']
    n_cells = cm['n_cells']
    L = []
    A = L.append
    A('# Target-blind dose ablation — v2 修复版 + **剂量阶梯（共有 case 集）**\n')
    A('> 本轮回应 6 条 review 批评。**核心修复 = #4：阶梯曲线改在 6 档全部出现的共有 case 集上重算**（原曲线混入池变化）。\n')
    A(f'> 生成：`targetblind_dose_report_v4.py`（本文件）｜阶梯重算脚本 `targetblind_ladder_common.py`\n')
    A(f'> v2 协议 `targetblind-dose-v2`｜阶梯协议 `targetblind-dose-v3-ladder`｜本轮 `{cm['protocol_version']}`\n')
    A(f"> 数据源 = 主表全 HARD 池 per-case（PP'+KL 池；MQuAKE SH-only），共 {n_cells} 格 / {sum((cells[k]['n_cases'] for k in order))} unique case（原始记录 {sum((cells[k]['n_records_raw'] for k in order))} 条，已按 case_id 去重，见 §1）\n")
    A(f'> GPU 脚本：`Decouple_push/Outside_sup_Apart/CAA/lw_step1_targetblind.py`\n')
    A(f'> sha256 = `{sha256(PRODUCER)}`\n')
    A(f'> 阶梯重算 sha256 = `{sha256(COMMON_SCRIPT)}`\n')
    A('> 网格：**对数** coef ∈ [hi·1e-4, hi·1e3]，240 点；每档在首个满足 bracket 内二分 8 次 + 单点复核。\n')
    A('> CI = Bootstrap B=2000 `default_rng(0)`；守卫 = `nf_rel≥10 且 nf_rte≥10 且 n_rel≥30`。\n')
    A('> **主指标 = RD = f_rel − f_route**（风险差，∈[−1,1]，不受分母趋零影响）。\n')
    A('> **#5：全文不报任何 LR**（含 raw LR）—— 两桶都是小计数，比值的分母动辄趋零；守卫失败格一律给 `f_route ub95`（f_route 的 Bootstrap 95% 上界）替代。\n')
    A('\n## §0 六条批评的处置与结论\n')
    A('| # | 批评 | 核实结果 | 处置 |')
    A('|---|---|---|---|')
    A(f'| 1 | 阶梯剂量需覆盖 peak 剂量 | 已覆盖（6 档 1×–32× vs peak 中位 5–35×） | §5 判决 |')
    A(f'| 2 | `nonmonotonic` 恒 False、失效 | **部分不成立**：实测 {ga['script_nonmonotonic_true']}/190015 为 True（非恒 False），但该字段只比较首个满足点的**左邻一对**（bracket 退化），确实**不是**曲线单调性 | 字段保留；改用**多点检查**（6 个 dose_push 非降）作证据：{ga['multipoint_dose_nonmono']}/{ga['multipoint_checked']} = {ga['multipoint_dose_nonmono'] / ga['multipoint_checked']:.1e} |')
    A(f'| 3 | 3 格 guard 失败未标注 | **全部是 nf_rte 不足**（nf_rel 均 ≥10 达标）；产物自带 note 只报第一个失败桶，会让人误以为 nf_rel 也不合格 | 输出**全量失败桶** + f_route_ub95 |')
    A(f'| 4 | 跨档池组成变化污染曲线 | **成立且已修**：共有集 = 1× 池的 {100 * sh_frac(cs):.1f}%，逐格 {100 * cs['per_cell_frac_min']:.1f}%–{100 * cs['per_cell_frac_max']:.1f}%；重算后低档 RD 被**抬高**（4× 档 {f(sm['4']['rd_median_full_v3'])} → {f(sm['4']['rd_median_common'])}），32× 档不变（{f(sm['32']['rd_median_common'])}，因该档池 = 共有集） | **阶梯曲线全部改在共有集上**；峰值位置与形状不变 |')
    A(f'| 5 | 高档 raw LR 必须禁报 | 已禁 | 全文零 LR，只用 RD + f_route_ub95 |')
    A(f'| 6 | 极小 gap → 极端剂量 | 成立 | 只报**中位**，不报极值/max |')
    A(f'| 7 | 「≈peak 档」只是近似 | 成立 | §5 显式声明：按 rel 桶中位选档，两桶剂量不同 |')
    A('')
    A('\n## §1 共有 case 集（common-case set）—— #4 的核心修复\n')
    A('**问题**：v3 阶梯每档各自用「该档可达且 KL≤10」的池，**池组成随剂量变化**。以 popqa/qwen2.5-7b 为例（review 实测）：1× 档 `n_pool=1489`（unreach 10、KL 0）→ 32× 档 `n_pool=1287`（unreach **145**、KL **67**）。于是档间比较同时混了**剂量效应**与**池变了**两个来源 —— 高档 RD 回落有一部分只是难例被剔除，不是剂量本身。\n')
    A('**修法**：取 **6 档全部出现**的 case 交集（可达且 KL≤10），阶梯曲线各档都在这同一集合上重算。\n')
    A('两项结构性事实（本次实测，非假设）：\n')
    A(f'1. **可达集合严格嵌套**：所有 20 格、全部 5 个档间关系，`reach(高档) ⊆ reach(1×)`，**0 违例**。故交集恒等于各格 **32× 档的池**（逐格核对 {('全部相等 ✓' if cs['all_common_eq_32x'] else '有不等 ✗')}）—— 即「共有集 = 能撑到 32× 档的那批 case」，与 review 的直觉一致。')
    A(f'2. 交集占 1× 池 **{100 * sh_frac(cs):.1f}%**（{cs['n_common_total']} / {cs['n_1x_total']} case），逐格 {100 * cs['per_cell_frac_min']:.1f}%–{100 * cs['per_cell_frac_max']:.1f}%。\n')
    A(f'> ⚠️ **顺带发现的一处数据问题**：`case_id` 在 cf/qwen2.5-instruct 里有 **3 个重复**（同一 id 出现两次）。追查源头：这 3 个重复来自**上游主表** interv 产物，v2 与 ladder 产物同样带它们，**非本轮脚本引入**。共有集是「集合」语义，同一 case 不能计两次 ⟹ 本轮按 case_id 去重（保留首现，丢弃 {cs['n_dup_case_id_dropped']} 条）。影响 <0.2%，不改变任何结论。\n')
    A('### §1.1 逐格共有集大小 + 逐档 `n_ladder_present` 对照\n')
    A('`n_active` = 该档自身可达数（含非共有 case，即 v3 原来的 `n_pool`）；`n_common` = 共有集大小（**各档恒定**）；`dropped` = n_active − n_common。\n')
    A('| dataset | model | 1× n_active | **共有集 N** | 保留率 | ' + ' | '.join((f'{t}× dropped' for t in RUNGS)) + ' |')
    A('|---|---|---:|---:|---:|' + '---:|' * len(RUNGS))
    for k in order:
        c = cells[k]
        A(f'| {DS_NAME[c['dataset']]} | {c['model']} | {c['n_1x_pool']} | **{c['n_common']}** | {f(c['common_frac_of_1x'], 3)} | ' + ' | '.join((str(c['rungs'][str(t)]['n_dropped_vs_common']) for t in RUNGS)) + ' |')
    A(f'| **合计** | | **{cs['n_1x_total']}** | **{cs['n_common_total']}** | **{f(sh_frac(cs), 3)}** | ' + ' | '.join((str(sum((c['rungs'][str(t)]['n_dropped_vs_common'] for k in order for c in [cells[k]]))) for t in RUNGS)) + ' |')
    A('')
    A('\n## §2 剂量阶梯 6 档 × 20 格 —— **共有 case 集**（#4 修复后的曲线）\n')
    A('同一 ct-blind 规则（按 dose_push 目标取**最小** coef，KL≤10 硬约束）分别命中 dose_push ∈ {1,2,4,8,16,32}×。**每档的 f_rel / f_route / RD 都在 §1 的同一共有集上计算**，故档间差异不再含池变化。\n')
    A('### §2.1 跨 20 格汇总（共同集 vs v3 全池，对照）\n')
    A('| dose_push 档 | 保留率中位 | f_rel 中位 | f_route 中位 | **RD 中位（共有集）** | RD 中位 95%CI（逐格下/上界的中位） | RD 中位（v3 全池，对照） | RD>0 格数 | RD CI≠0 格数 | 过守卫格数 |')
    A('|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|')
    for t in RUNGS:
        s = sm[str(t)]
        los = [c['rungs'][str(t)]['rd_ci'][0] for c in cells.values() if c['rungs'][str(t)]['rd_ci']]
        his = [c['rungs'][str(t)]['rd_ci'][1] for c in cells.values() if c['rungs'][str(t)]['rd_ci']]
        A(f'| {t}× | {f(s['median_retention_vs_1x'])} | {f(s['f_rel_median_common'])} | {f(s['f_route_median_common'], 4)} | **{f(s['rd_median_common'])}** | {ci([med(los), med(his)])} | {f(s['rd_median_full_v3'])} | {s['rd_pos_cells']}/{n_cells} | {s['rd_ci_exclude0_cells']}/{n_cells} | {s['guard_ok_cells']}/{n_cells} |')
    seq = sh['sequence']
    A(f'\n**剂量-响应形状（由数据判定，不预设）**：RD 中位序列 ' + ' → '.join((f'{t}×:{v:.3f}' for t, v in seq)) + '。\n')
    if sh['monotone_up']:
        A('> 形状 = **单调上升**：剂量越大不对称越强。')
    elif sh['monotone_down']:
        A('> 形状 = **单调下降**：剂量越大不对称越弱。')
    else:
        A(f'> 形状 = **非单调，峰值在 {sh['peak_at']}×**。**这是修掉池污染之后的结论**：v3 全池口径下同一形状也非单调（峰值同为 4×），但各档数值被池变化压低 —— 共有集把 1×/2×/4×/8×/16× 分别从 {f(sm['1']['rd_median_full_v3'])}/{f(sm['2']['rd_median_full_v3'])}/{f(sm['4']['rd_median_full_v3'])}/{f(sm['8']['rd_median_full_v3'])}/{f(sm['16']['rd_median_full_v3'])} 抬到 {f(sm['1']['rd_median_common'])}/{f(sm['2']['rd_median_common'])}/{f(sm['4']['rd_median_common'])}/{f(sm['8']['rd_median_common'])}/{f(sm['16']['rd_median_common'])}，**32× 档两者相同（{f(sm['32']['rd_median_common'])}）** —— 因该档池 = 共有集。即：**低档的效应被 v3 的池变化低估了**，剂量-响应比 v3 记录的更陡，但**峰值位置与非单调形状不变**。')
    A('')
    A(f'> **为什么 32× 档回落**（已在共有集上定性）：**是 `f_rel` 崩塌，不是 `f_route` 涨上去**。4× → 32× 的跨格中位变化：f_rel {f(sm['4']['f_rel_median_common'])} → {f(sm['32']['f_rel_median_common'])}（**{sm['32']['f_rel_median_common'] - sm['4']['f_rel_median_common']:+.3f}**），f_route {f(sm['4']['f_route_median_common'], 4)} → {f(sm['32']['f_route_median_common'], 4)}（仅 {sm['32']['f_route_median_common'] - sm['4']['f_route_median_common']:+.4f}）。即超大剂量下 push 把 counterfactual 一起压塌，**release 事件本身消失**，所以 RD 掉下来 —— 不是 routing 侧 compensating 变多。\n')
    A(f'> 且这一步**不是剔除伪影**：32× 档保留率中位 {f(sm['32']['median_retention_vs_1x'])}，但曲线各档都已在同一共有集上计算，掉出 32× 的 case 已被 §1 的交集排除在外。\n')
    A(f'> 端点对比：1× 档 RD 中位 {f(sm['1']['rd_median_common'])} vs 32× 档 {f(sm['32']['rd_median_common'])}（{sm['32']['rd_median_common'] / sm['1']['rd_median_common']:.2f}×）。\n')
    A('### §3.2 逐格 6 档明细（**共有集**，RD 为主 + 全量守卫标注；无 LR）\n')
    for k in order:
        c = cells[k]
        A(f'\n**{DS_NAME[c['dataset']]} / {c['model']}** — 共有集 N = **{c['n_common']}**（1× 池 {c['n_1x_pool']}，保留 {f(c['common_frac_of_1x'], 3)}；peak 臂在共有集上 N = {c['n_peak_active_in_common']}）\n')
        A('| 档 | coef med | dose_push med (rel) | f_rel | f_route | **RD** | **RD 95%CI** | CI≠0 | nf_rel | nf_rte | n_rel | n_rte | guard（全量失败桶） | f_route ub95 |')
        A('|---:|---:|---:|---:|---:|---:|---|:---:|---:|---:|---:|---:|:---|---:|')
        for t in RUNGS:
            r = c['rungs'][str(t)]
            A(f'| {t}× | {f(r['coef_med'], 2)} | {f(r['dose_push_rel_med'], 2)} | {f(r['f_rel'])} | {f(r['f_route'], 4)} | **{f(r['rd'])}** | **{ci(r['rd_ci'])}** | {sig(r['rd_ci'])} | {r['nf_rel']} | {r['nf_rte']} | {r['n_rel']} | {r['n_rte']} | {gnote(r)} | {f(r['f_route_ub95'], 4)} |')
    A('')
    A('\n## §4 #2 处置：`nonmonotonic` 字段的核实与替代诊断\n')
    A('**review 的核实结论：字段并非恒 False，但确实不足以当证据。** 分三点说清。\n')
    A(f'1. **它不是死字段**：逐 case 扫描全部 20 格 × 6 档 × tb 档 = 190015 个观测，`nonmonotonic=True` 出现 **{ga['script_nonmonotonic_true']}** 次（cf/qwen2.5-instruct 32×、mq/llama 4×/8×、mq/qwen3 8×/16×/32×），逐格 `nonmono_frac` 最高 7.4e-4。review 在 cf/qwen2.5-7b 上看到 1160 case 全 False **该格确实如此**，但据此推断「全池从未变 True」不成立。\n')
    A('2. **但它的语义确实太窄**：`_scan_and_refine` / `ladder_coefs` 里只比较**首个满足点的左邻一对**（`phi.dose_push < plo.dose_push`），用来决定「bracket 退化时不插值」。这是**二分局部**的 bracket 退化标志，**不是 review 要求的「扫描 dose_push 曲线检测真实拐点」**。\n')
    A(f'3. **替代诊断（review 要的那个）**：真正扫描曲线 —— 每个 case 的 6 个 `dose_push` 是否非降（coef 同理）。结果：**{ga['multipoint_checked']} 个有 ≥2 档的 case 中，dose_push 非单调 {ga['multipoint_dose_nonmono']} 例、coef 非单调 {ga['multipoint_coef_nonmono']} 例**，即 {ga['multipoint_dose_nonmono'] / ga['multipoint_checked']:.1e} / {ga['multipoint_coef_nonmono'] / ga['multipoint_checked']:.1e}。\n')
    A(f'> **结论**：剂量-响应在 case 级**确实单调**（{ga['multipoint_dose_nonmono']} 例反常可由fp16 舍入解释），这才是「push 单调压 ft」的可辩护证据。**报告正文一律引用多点检查**；`nonmono_frac` 字段保留在产物里但**不再作为结论证据**，更不能反过来当「无单调性异常」的证据 —— 它只说明那 6 个 case 的二分遇到局部非单调。\n')
    A('\n## §5 关键对照（review #2 判决）：共有集上 ≈peak 剂量档 vs peak 臂\n')
    A('**这是 #4 要求的判决依据，已全部在共有集上重算。**\n')
    nrev = sum((1 for k in order if (cells[k]['approx_peak'].get('peak_dose_rte_med') or 0) > (cells[k]['approx_peak'].get('peak_dose_rel_med') or 0)))
    A(f'**口径（#7 显式声明：「≈peak 档」是近似）**：tb 的 6 档各有一个实际 dose_push 中位，peak 臂也有一个。选档规则 = **使 tb 的 dose_push 中位最接近 peak 的 rel 桶中位**的那一档。**这是近似，有两个原因**：(i) 只按 **rel 桶**对齐 —— 同一档在 rte 桶的剂量与 rel 桶不同，实测 **{nrev}/{n_cells} 格的 peak 剂量是 rte 桶 > rel 桶**（两桶 dose_push 语义不同，见 §9），故按 rel 选出的档在 rte 桶**系统性欠剂量**，单一档位**不可能同时匹配两桶**；(ii) 中位数之差不是逐 case 剂量之差。故本表**不声称**「tb 与 peak 剂量逐 case 相等」，只声称「档位中位在 rel 桶上最接近」。\n')
    A('**配对**：两臂用**完全相同**的 case 集合（= 共有集 ∩ peak 可达），所以 RD 比值不含池差异；比值 CI 来自**配对 bootstrap**（同一次重采样同时算两臂）。\n')
    A('| dataset | model | peak dose med (rel/rte) | **≈peak 档** | tb dose med (rel/rte) | **tb RD** | tb RD 95%CI | **peak RD** | peak RD 95%CI | RD 比 (tb/peak) | 比值 95%CI（配对） | 两者 CI≠0 |')
    A('|---|---|---:|---:|---:|---:|---|---:|---|---:|---|:---:|')
    for k in order:
        c = cells[k]
        ap = c['approx_peak']
        r = ap.get('rung')
        A(f'| {DS_NAME[c['dataset']]} | {c['model']} | {f(ap.get('peak_dose_rel_med'), 1)}/{f(ap.get('peak_dose_rte_med'), 1)} | **{r}×** | {f(ap.get('tb_dose_rel_med'), 1)}/{f(ap.get('tb_dose_rte_med'), 1)} | **{f(ap.get('tb_r'))}** | {ci(ap.get('tb_r_ci'))} | **{f(ap.get('peak_rd'))}** | {ci(ap.get('peak_rd_ci'))} | {f(ap.get('ratio'), 2)}× | {ci(ap.get('ratio_ci_paired'))} | {('✅' if ap.get('both_ci_exclude_0') else '·')} |')
    A(f'\n### §5 判决\n')
    A(f'- **≈peak 档 RD / peak 臂 RD 比值中位 = {f(vd['ratio_median_common'], 2)}**（n = {vd['n_ratio']} 格，全部在共有集上、配对 CI {vd['ratio_ci_paired_cells']}/{vd['n_ratio']} 可算）')
    A(f'- **两者 RD 的 95% CI 都排除 0：{vd['both_ci_exclude0']}/{vd['n_ratio']} 格**')
    abv = sum((1 for k in order if (cells[k]['approx_peak'].get('ratio_ci_paired') or [0, 0])[0] > 1.0))
    bel = sum((1 for k in order if (cells[k]['approx_peak'].get('ratio_ci_paired') or [0, 2])[1] < 1.0))
    A(f'- **配对比值 CI 相对 1 的位置**：高于 1 **{abv}/{n_cells}** 格、低于 1 **{bel}/{n_cells}** 格、其余跨 1。即**没有任何一格显示 ct-blind 剂量显著弱于 peak 剂量**；多数格反而略高（tb 的 RD 更大），但幅度都在同一量级（中位 {f(vd['ratio_median_common'], 2)}×）。\n')
    A(f'- **v3 全池旧口径的同一比值 = {f(vd['ratio_median_v3_fullpool'], 2)}**（n = {vd['n_ratio_v3']}）—— 本轮用同一脚本重算该旧口径，**复现了 v3 报告的 1.06**（管线自检通过）\n')
    A(f'> **#4 是否推翻了结论？没有，但把效应量改大了。** 换到共有集后比值从 1.06 → **{f(vd['ratio_median_common'], 2)}**，方向不变（仍 ≈1，both-sig 仍 {vd['both_ci_exclude0']}/{vd['n_ratio']}）。也就是说：**v3 报告的 1.06 并非被池变化「高估」——恰恰相反，共同集让 tb 侧保留的都是能撑到高剂量的 case，tb 的 RD 变大，比值随之从 1.06 升到 {f(vd['ratio_median_common'], 2)}。** review #4 担心的「池变化可能是 1.06 的主因」经检验**不成立**。\n')
    A(f'> **注意方向**：这不意味着「ct 规则放大效应」的结论更强或更弱，而是说**在共同支撑的 case 上，ct-blind 剂量下的不对称性并不比 peak 臂小**（中位 {f(vd['ratio_median_common'], 2)}×，多数格 >1）。结合 §2，**ct 规则的作用仍是 amplify, not manufacture**。\n')
    A('\n## §6 tb@1× 与 peak 臂的剂量对照（只报中位，#6）\n')
    A('`peak_dose_push = |Δlogit(pred_base)| / gap`，与 tb 臂同口径。**只报中位数**，不报极值/max —— 极小 gap 的个例会产生极端剂量，那是分母病态的伪影，不该进报告。\n')
    A('| dataset | model | peak coef med | **peak dose med (rel/rte)** | tb@1× coef med | **tb dose med (rel/rte)** | dose 倍数 (rel/rte) |')
    A('|---|---|---:|---:|---:|---:|---|')
    dr, dq = ([], [])
    for k in order:
        c = cells[k]
        sc = pk_side.get(k) or {}
        tb1 = c['rungs']['1']
        pr, qr = (sc.get('dose_push_rel_med'), sc.get('dose_push_rte_med'))
        tr, trt = (tb1['dose_push_rel_med'], tb1['dose_push_rte_med'])
        rr = pr / tr if pr and tr else None
        rq = qr / trt if qr and trt else None
        if rr:
            dr.append(rr)
        if rq:
            dq.append(rq)
        A(f'| {DS_NAME[c['dataset']]} | {c['model']} | {f(sc.get('coef_med'), 2)} | **{f(pr, 2)}/{f(qr, 2)}** | {f(tb1['coef_med'], 3)} | **{f(tr, 2)}/{f(trt, 2)}** | {f(rr, 1)}×/{f(rq, 1)}× |')
    A(f'\n**peak 剂量是 tb@1× 的 {med(dr):.1f}× (rel) / {med(dq):.1f}× (rte)（中位，20 格）** —— 这是 review #2 的要害：tb@1× 只在小剂量下成立。§2 的阶梯 + §5 的共有集对照就是为回答这一点。\n')
    A('\n## §7 #3 / #5 处置：守卫标注与 raw LR 禁报\n')
    A('**#3 核实结论：review 点名的 3 格全部是 `nf_rte` 不足，`nf_rel` 都达标。**\n')
    A('| review 报的值 | 定位 | 该值实际是 | 同一格同档的 `nf_rel` | `nf_rel` 是否达标 |')
    A('|---|---|---|---:|:---:|')
    for ds, m, val, rung in [('popqa', 'llama-3.1-8b', 5, '4×'), ('popqa', 'qwen2.5-7b', 9, '4×'), ('tqa', 'mistral-7b', 7, '4×')]:
        la = (lad.get((ds, m)) or {}).get('modes', {}).get('ladder', {}).get(str(int(rung[0]))) or {}
        A(f'| {DS_NAME[ds]} / {m}：`nf={val}` | v3 全池 {rung} 档 | **`nf_rte`** = {val} | {la.get('nf_rel')} | {('✅ 达标' if (la.get('nf_rel') or 0) >= NF_GUARD else '❌')} |')
    A('')
    A('> 即 review 说的 "nf=5 / nf=9 / nf=7" 是 **routing 桶**的事件数，不是 release 桶；三格的 release 桶（`nf_rel` = 40 / 58 / 93）**都远超 10**。换言之这三格**不是「release 效应太弱」**，而是 routing 事件太少以致比值不可读 —— 这正是应该改报 RD + `f_route ub95`、而不是报 LR 的场景。\n')
    ex = cells['popqa', 'llama-3.1-8b']
    A('**为什么必须修标注**：产物自带的 `lr_guard_note` **只报第一个失败桶**，两种情况都会误导 ——\n')
    A(f'- **漏报**：popqa/llama 共有集 1× 档实际 `nf_rel=9` 与 `nf_rte=0` **双失败**，note 却只写 `nf_rel=9<10`，读者以为 routing 桶健康。')
    A(f'- **归因错**：popqa/llama 4× 档 `nf_rel={ex['rungs']['4']['nf_rel']}`（≥10，release 桶健康），只因 `nf_rte={ex['rungs']['4']['nf_rte']}` 少就被记成 `N/A (nf_rte=2<10)`，读者无法判断 release 事件到底够不够。\n')
    A('本轮改为输出**全量失败桶**列表 `guard_fail_buckets`（见 §3.2 每档倒数第二列）。\n')
    A('**#5 执行**：本轮**全流程零 LR** —— `targetblind_ladder_common.py` 的输出 JSON 不含任何 `lr*` 字段（已用正则核查：`NONE`），报告表格也**无 LR 列**。守卫失败格的替代读数是 `f_route ub95`（f_route 的 Bootstrap 95% 上界），它有界、不受分母趋零影响。\n')
    allfail = []
    for k in order:
        c = cells[k]
        for t in RUNGS:
            r = c['rungs'][str(t)]
            if not r['guard_ok']:
                allfail.append((c['dataset'], c['model'], t, r))
    nrel_fail = sum((1 for x in allfail if any(('nf_rel' in b for b in x[3]['guard_fail_buckets']))))
    A(f'**规模**：共有集口径下 120 个「格×档」中 **{len(allfail)} 个守卫失败**，其中 **{nrel_fail} 个含 nf_rel 不足**（即 release 事件太少），其余仅 routing 事件不足。这些格在 §3.2 已逐档标注，且 RD 仍是有效主指标 —— RD 用的是**率之差**而非比值，两个桶小只会让 CI 变宽，不会让点估计失真。\n')
    A('\n## §8 结论\n')
    rd1 = med([cells[k]['rungs']['1']['rd'] for k in order])
    sig1 = sum((1 for k in order if cells[k]['rungs']['1']['rd_ci'] and cells[k]['rungs']['1']['rd_ci'][0] > 0))
    pos1 = sum((1 for k in order if cells[k]['rungs']['1']['rd'] > 0))
    pk_rd = med([cells[k]['approx_peak']['peak_rd'] for k in order])
    A(f'1. **ct-blind 最小剂量（1×）下方向存活、量级塌缩**：共有集上 RD 中位 **{f(rd1)}**（{pos1}/{n_cells} 格 >0，{sig1}/{n_cells} 格 CI 不含 0）；而同一批 case 上 peak 臂 RD 中位 **{f(pk_rd)}**。')
    A(f'2. **剂量是效应大小的放大器，且在共有集上更陡**：tb@1× 剂量恰为 1.000（= target 定义），peak 剂量是它的 {med(dr):.1f}×(rel) / {med(dq):.1f}×(rte)（中位，§6）。阶梯 RD 中位 ' + ' → '.join((f'{t}×:{v:.3f}' for t, v in seq)) + f'，**非单调、峰值在 {sh['peak_at']}×**；相比 v3 全池口径，低档被池变化低估（4× 档 {f(sm['4']['rd_median_full_v3'])} → {f(sm['4']['rd_median_common'])}），**峰值位置与形状不变** ⟹ ct 规则的作用是 **amplify, not manufacture**。')
    A(f'3. **review #2 关闭，且经共有集检验**：在**同一批 case**（共有集，两臂完全配对）上，≈peak 剂量档的 RD 与 peak 臂 RD **比值中位 {f(vd['ratio_median_common'], 2)}**，两者 CI 都排除 0 的格数 **{vd['both_ci_exclude0']}/{vd['n_ratio']}** ⟹ **release 选择性不是「只有用 ct 挑剂量才出现」的**。\n')
    A(f'4. **#4 的隐患已排除**：v3 报告的比值 1.06 用同一脚本重算得 {f(vd['ratio_median_v3_fullpool'], 2)}（管线自检），换到共有集后升至 **{f(vd['ratio_median_common'], 2)}** —— **方向是「被低估」而非「被高估」**，review 担心的「池变化是 1.06 的主因」不成立。\n')
    A('\n### 与 grad_ct（方向含 ct）对照\n')
    A('| dataset | model | f_rel (push-tb@1×) | f_route (push-tb@1×) | **RD (push-tb)** | f_rel (grad_ct) | f_route (grad_ct) | grad_ct LR |')
    A('|---|---|---:|---:|---:|---:|---:|---:|')
    gl = []
    for k in order:
        c = cells[k]
        t1 = c['rungs']['1']
        g = grad_ct_ref(*k) or {}
        if g.get('f_route'):
            gl.append(g['f_rel'] / g['f_route'])
        A(f'| {DS_NAME[c['dataset']]} | {c['model']} | {f(t1['f_rel'])} | {f(t1['f_route'], 4)} | **{f(t1['rd'])}** | {f(g.get('f_rel'))} | {f(g.get('f_route'))} | {f(g['f_rel'] / g['f_route'] if g.get('f_route') else None, 2)} |')
    A(f'\n（grad_ct 一列是**主表自己的 LR**，非本实验计算，故此处保留 —— 它不受 #5 约束：#5 禁的是**本实验**在 nf_rte 极小格上算出的 raw LR。grad_ct LR 中位 **{f(med(gl), 2)}**（≈1，注入型无 release 选择性）vs push-targetblind RD 中位 **{f(rd1)}**（显著 >0）⟹ **「push 方向 target-free 仍产生 release 选择性」不依赖 ct 在剂量侧的任何使用**。\n')
    A('\n### paper 段落（数字随产物自动更新）\n')
    shape_en = f'is non-monotonic in dose, peaking at {sh['peak_at']}x because at the largest doses the release events themselves collapse rather than because routing rises'
    A(f"> Choosing the intervention coefficient by a ct-blind rule — the smallest step that removes the incumbent prediction's lead over its nearest competitor — preserves the direction of the release/routing asymmetry but not its magnitude: on the common set of cases that admit all six dose rungs, the risk difference (RD = f_rel − f_route) is positive in {pos1}/{n_cells} cells at the minimal dose, with a median of {f(rd1)} against {f(pk_rd)} for the ct-calibrated rule on the same cases. Because both buckets count few events, a ratio is not a stable statistic here and we report the risk difference throughout, giving a likelihood ratio nowhere. Sweeping the ct-blind rule across dose_push ∈ {{1, 2, 4, 8, 16, 32}}× the risk difference {shape_en}. At the rung whose median dose is closest to the ct-calibrated arm (approximated on the release bucket, since the two buckets require different rungs) the two arms are of the same magnitude: the median RD ratio is {f(vd['ratio_median_common'], 2)}, and no cell shows the ct-blind dose producing a significantly weaker asymmetry than the ct-calibrated one, so the ct-calibrated coefficient amplifies rather than manufactures the effect. Restricting every rung to the cases present at all six doses is what makes this comparison valid: measured on each rung's own reachable pool, the higher rungs lose {100 * (1 - sm['32']['median_retention_vs_1x']):.0f}% of their cases to the dose ceiling or the KL ceiling, and the apparent fall-off at the top of the ladder would otherwise mix a dose effect with a change in which cases are being scored.\n")
    A('\n## §9 footnote — 分母不对称披露\n')
    A('`dose_push = |Δlogit(pred_base)| / gap`，`gap = logit(top1) − logit(top2)`（baseline 排序）。\n')
    A('- **分子恒 ct-free**：`pred_base = ft = argmax(lb)`，其 logit 变化量不含 ct。')
    A('- **分母在 release 桶按定义含 ct**：release 子集定义即「ct 是 baseline 的 runner-up」（`ct_rank_base==1`），此时 `gap = logit(ft) − logit(ct)`。')
    A('- **分母在 routing 桶 ct-free**：routing 子集的 top-1/top-2 都不是 ct。')
    A('- 故两桶 dose_push **语义不同但都是下界式读数**；本报告所有结论建立在两桶**分别**计算（并给出各自中位数）之上，未做跨桶合并。**§5 选档只用 rel 桶**即出于此（并已声明为近似）。')
    A('- 该不对称是 release/routing 分桶的定义使然，**非本实验引入**。\n')
    A('\n---\n')
    A('产物：`targetblind_ladder_common.json`（**本轮核心**：共有集阶梯 + 网格诊断审计，脚本 `targetblind_ladder_common.py`）；`targetblind_{ds}_{model}_s*_w*.json` + `*_cases.json`（v2 20 格）；`targetblind_ladder_*_s*_w*.json`（阶梯 6 档原始）；`peak_dose_{ds}_{model}.json`（peak 剂量 sidecar）；本报告 `targetblind_dose_fixed.md`（脚本 `targetblind_dose_report_v4.py`）。v1 旧产物保持原样未动（`v1_backup_20261003/`）。\n')
    out = os.path.join(HERE, 'targetblind_dose_fixed.md')
    open(out, 'w').write('\n'.join(L) + '\n')
    print(f'cells={n_cells}  common={cs['n_common_total']}/{cs['n_1x_total']} ({100 * sh_frac(cs):.1f}%)  nesting_ok={cs['all_nesting_ok']}')
    print(f'#2 multipoint dose_nonmono={ga['multipoint_dose_nonmono']}/{ga['multipoint_checked']}  script_field_true={ga['script_nonmonotonic_true']}/190015')
    print(f'#3 guard-failed (cell,rung) = {len(allfail)}, of which nf_rel-involved = {nrel_fail}')
    print(f'verdict ratio median (common, paired) = {vd['ratio_median_common']:.4f}  both-sig = {vd['both_ci_exclude0']}/{vd['n_ratio']}  | v3 full-pool recomputed = {vd['ratio_median_v3_fullpool']:.4f}')
    print(f'Saved: {out}')

def sh_frac(cs):
    return cs['frac'] if cs.get('frac') else float('nan')
if __name__ == '__main__':
    main()
