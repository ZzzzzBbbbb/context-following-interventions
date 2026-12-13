import os, json, math, argparse, glob
HERE = os.path.dirname(os.path.abspath(__file__))
ICLR = HERE
DATASETS = {'CounterFact': {'subdir': 'CounterFact', 'file': 'results/sup1_cf_boot_ci.json', 'label': 'CounterFact\n(HARD_LOSE+WIN)', 'form': 'cf', 'grad_key': 'b_grad', 'note': '单跳单关系；原始 HARD_LOSE/WIN 分类对照见 cf_report.md'}, 'MQuAKE': {'subdir': 'MQuAKE', 'file': 'results/sup1_mq_boot_ci.json', 'label': 'MQuAKE\n(SH-only)', 'form': 'cloze', 'grad_key': 'b_grad', 'note': '主表=SH-only cloze；MH-only 单独出表作 C4 证据；V3 相对判据（倍差分母=max）'}, 'TriviaQA': {'subdir': 'TriviaQA', 'file': 'results/sup1_tqa_boot_ci_v2.json', 'label': 'TriviaQA\n(sample2000)', 'form': 'tqa', 'grad_key': 'b_grad_ct', 'note': '5 模型全量重跑（09-22）；V6 已删除（ref_count 弱代理）'}, 'PopQA': {'subdir': 'PopQA', 'file': 'results/sup1_popqa_boot_ci.json', 'label': 'PopQA\n(sample2000)', 'form': 'popqa', 'grad_key': 'b_grad_ct', 'note': 'V3 OR 双分支（注入≤1.5 或 fold≥2×+CI 分离，分母=max）；V6 per-tier n_rel≥10 守卫 + 端点 z；P2 per-tier nf_rte≥10 + 端点 z'}}
V_KEYS = ('V1', 'V2', 'V3', 'V4', 'V7')
V6_ONLY_POPQA = True
FALLBACK_MODELS = ['qwen2.5-7b', 'llama-3.1-8b', 'qwen2.5-instruct', 'mistral-7b', 'qwen3-8b-base']

def default_models():
    for cfg in DATASETS.values():
        p = os.path.join(ICLR, cfg['subdir'], cfg['file'])
        try:
            ms = json.load(open(p)).get('models')
            if ms:
                return list(ms)
        except Exception:
            continue
    return list(FALLBACK_MODELS)

def fmt(x, nd=2):
    return '—' if x is None else f'{x:.{nd}f}'

def fmt_ci(ci):
    return '—' if ci is None else f'[{ci[0]:.2f}, {ci[1]:.2f}]'

def load_judg(ds_cfg, model):
    path = os.path.join(ICLR, ds_cfg['subdir'], ds_cfg['file'])
    d = json.load(open(path))
    j = d['judgments'][model]
    out = {'j': j, 'windows': d.get('windows'), 'split': d.get('split'), 'seed': d.get('seed'), 'win_n': d.get('win_n'), 'grad_key': ds_cfg['grad_key'], 'label': ds_cfg['label'], 'note': ds_cfg['note'], 'form': ds_cfg.get('form')}
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default=None, help='逗号分隔的模型列表；缺省从数据集 JSON 的 models 字段派生（防漂移）')
    ap.add_argument('--outdir', default=None)
    args = ap.parse_args()
    models = args.models.split(',') if args.models else default_models()
    outdir = args.outdir or HERE
    os.makedirs(outdir, exist_ok=True)
    data = {ds: {m: None for m in models} for ds in DATASETS}
    for ds, cfg in DATASETS.items():
        for m in models:
            try:
                data[ds][m] = load_judg(cfg, m)
            except Exception as e:
                print(f'  [warn] {ds}/{m}: {e}')
    L = ['# 四数据集 × 三臂统一总表（review3 §4 补跑后）\n', f"> 数据源：CounterFact sup_star（HARD_LOSE+WIN）、MQuAKE-CF-3k-v2（单跳+多跳）、TriviaQA（sample 2000）、PopQA（sample 2000）。统一口径：PP'+KL（剔 no_op+lev_ineff+KL>10）、flip_argmax 主判据（F1 统一，09-24）、Bootstrap CI B=2000、主剂量 rel2.0；flip_EM 降为附录/生态效度（备份 *_v_em）。模型：{', '.join(models)}。\n"]
    L.append('## §0 数据规模\n')
    L.append('| 数据集 | 池构建 | 全池 n | dev HARD(EM) n | HARD release% | 来源模型 |')
    L.append('|---|---|---:|---:|---:|---|')
    for ds in DATASETS:
        cfg = DATASETS[ds]
        scan_dir = os.path.join(ICLR, cfg['subdir'])
        glob_pat = {'CounterFact': 'scan_cf_*.json', 'MQuAKE': 'scan_mq_*.json', 'TriviaQA': 'scan_tqa_*.json', 'PopQA': 'scan_popqa_*.json'}[ds]
        scan_candidates = glob.glob(os.path.join(scan_dir, glob_pat))
        scan_files = [f for f in scan_candidates if '_full' not in f and '_q' not in f and ('health' not in f.lower())]
        pool_meta = {'CounterFact': 'HARD_LOSE+WIN（单 token）', 'MQuAKE': 'CF-3k-v2 单跳 8594 + 多跳 3000', 'TriviaQA': 'sample 2000（三模型一致）', 'PopQA': 'sample 2000（全量 14221 见 enriched）'}
        if scan_files:
            sc = json.load(open(scan_files[0]))
            rs = sc['records']
            src_model = os.path.basename(scan_files[0]).replace('scan_', '').replace('.json', '')
            if any(('split' in r for r in rs)):
                hard = [r for r in rs if r.get('is_hard_em') and r.get('split') == 'dev']
            else:
                hard = [r for r in rs if r.get('is_hard_em')]
            rel_h = sum((1 for r in hard if r['is_release']))
            n_all = len(rs)
            rel_str = f'{rel_h / len(hard):.1%}' if hard else '—'
            L.append(f'| {ds} | {pool_meta[ds]} | {n_all} | {len(hard)} | {rel_str} | {src_model} |')
        else:
            L.append(f'| {ds} | {pool_meta[ds]} | — | — | — | — |')
    L.append('')
    L.append("## §1 四数据集 × 三臂主表（late 窗，PP'+KL 池，flip_argmax）\n")
    L.append('| 数据集 | 模型 | push LR [CI] | grad_ct LR [CI] | wu LR [CI] | lift(push) | push 可作用率 |')
    L.append('|---|---|---:|---:|---:|---:|---:|')
    for ds, cfg in DATASETS.items():
        gk = cfg['grad_key']
        for m in models:
            rec = data[ds].get(m)
            if not rec:
                continue
            j = rec['j']
            bp, bg, bw = (j['b_push'], j[gk], j['b_wu'])
            act = bp.get('actionable') if isinstance(bp, dict) else None
            L.append(f'| {cfg['label']} | {m} | {fmt(bp['lr'])} {fmt_ci(bp['lr_ci'])} | {fmt(bg['lr'])} {fmt_ci(bg['lr_ci'])} | {fmt(bw['lr'])} {fmt_ci(bw['lr_ci'])} | {fmt(bp['lift'])} | {fmt(act, 3)} |')
        L.append('')
    L.append('> 可作用率 = 1 − no_op 率（原始 HARD 池分母，push 臂）；dir_unavailable 为数学产物（s=T/lev 交叉项杠杆），不作独立判据（review4 §3-1）。各数据集详细可作用率/反事实 LR 见各 analysis 报告 §1/§6.5。\n')
    L.append('## §1.5 反事实 LR（review4：dir_unavailable 按物理事实计为未翻转加回池）\n')
    L.append("> 主表 LR 的池是 PP'+KL（dir_unavailable 已被 no_op 剔除）。反事实把 dir_unavailable 样本（flip=False 物理事实）加回重算 LR。反事实 LR ≥ 主表 LR ⟹ 主表数字是保守下界（低估方向）。\n")
    L.append('| 数据集 | 模型 | push 主表 | push 反事实 | Δ | grad_ct 主表 | grad_ct 反事实 | Δ |')
    L.append('|---|---|---:|---:|---:|---:|---:|---:|')
    for ds, cfg in DATASETS.items():
        gk = cfg['grad_key']
        for m in models:
            rec = data[ds].get(m)
            if not rec:
                continue
            j = rec['j']
            bp, bg = (j['b_push'], j[gk])
            cf_push = bp.get('lr_cf') if isinstance(bp, dict) else None
            cf_grad = bg.get('lr_cf') if isinstance(bg, dict) else None
            d_p = cf_push - bp['lr'] if cf_push is not None and bp['lr'] is not None else None
            d_g = cf_grad - bg['lr'] if cf_grad is not None and bg['lr'] is not None else None
            L.append(f'| {cfg['label']} | {m} | {fmt(bp['lr'])} | {fmt(cf_push)} | {fmt(d_p)} | {fmt(bg['lr'])} | {fmt(cf_grad)} | {fmt(d_g)} |')
        L.append('')
    L.append('> 各数据集分析报告有完整逐窗逐臂反事实表（CF §6 / MQ §7 / TQA §6.5 / PopQA §7.5）。\n')
    L.append('## §2 验收判据矩阵（late 窗；V6 仅 PopQA popularity 谱，review4）\n')
    all_vkeys = list(V_KEYS) + (['V6'] if V6_ONLY_POPQA else [])
    L.append('| 数据集 | 模型 | ' + ' | '.join(all_vkeys) + ' |')
    L.append('|' + '---|' * (2 + len(all_vkeys)) + '')
    for ds, cfg in DATASETS.items():
        for m in models:
            rec = data[ds].get(m)
            if not rec:
                continue
            j = rec['j']
            cell = []
            for v in all_vkeys:
                if v not in j:
                    cell.append('·')
                    continue
                vv = j[v]
                if v == 'V6' and isinstance(j.get('V6_tier_guard_ok'), list) and (not all(j['V6_tier_guard_ok'])):
                    cell.append('N/A')
                    continue
                cell.append('✅' if vv else '❌' if vv is False else '·')
            L.append(f'| {cfg['label']} | {m} | ' + ' | '.join(cell) + ' |')
        L.append('')
    L.append('按数据集通过数（V6 仅 PopQA 计）：')
    for ds, cfg in DATASETS.items():
        ds_vkeys = all_vkeys if ds == 'PopQA' else V_KEYS
        counts = {v: 0 for v in ds_vkeys}
        for m in models:
            rec = data[ds].get(m)
            if not rec:
                continue
            j = rec['j']
            for v in ds_vkeys:
                if j.get(v) is True:
                    counts[v] += 1
        L.append(f'- **{ds}**：' + ', '.join((f'{v}:{counts[v]}' for v in ds_vkeys)))
    L.append('')
    L.append('## §3 类别属性（释放型有诊断力、注入型无）\n')
    L.append('判据（四数据集均须成立）：\n')
    L.append('- V2：push flip_argmax LR CI 下界 > 1（释放型有诊断力）')
    L.append('- V3：OR 双分支 —— 注入臂 LR≤1.5（绝对）**或** push/注入倍差 ≥2× 且 CI 分离（相对）（注入型无诊断力；恢复 OR 以修 CF release% 最高导致的 fold-only 镜像误杀，见 §0 勘误 3 修订）')
    L.append('- V4：push LR CI 下界 > 注入两臂 CI 上界 max（dichotomy）\n')
    L.append('| 数据集 | V2(push) | V3(注入≤1.5 或 倍差≥2×+CI分离) | V4(dichotomy) | grad_ct/wu 两成员 LR 范围 |')
    L.append('|---|---|---|---|---|')
    for ds, cfg in DATASETS.items():
        gk = cfg['grad_key']
        rec0 = data[ds].get(models[0])
        if not rec0:
            continue
        v2_all = all((data[ds][m]['j']['V2'] for m in models if data[ds].get(m)))
        v3_all = all((data[ds][m]['j']['V3'] for m in models if data[ds].get(m)))
        v4_all = all((data[ds][m]['j']['V4'] for m in models if data[ds].get(m)))
        g_lrs = sorted((data[ds][m]['j'][gk]['lr'] for m in models if data[ds].get(m)))
        w_lrs = sorted((data[ds][m]['j']['b_wu']['lr'] for m in models if data[ds].get(m)))
        g_range = f'{fmt(g_lrs[0])}–{fmt(g_lrs[-1])}' if g_lrs else '—'
        w_range = f'{fmt(w_lrs[0])}–{fmt(w_lrs[-1])}' if w_lrs else '—'
        L.append(f'| {ds} | {('✅' if v2_all else '❌')} | {('✅' if v3_all else '❌')} | {('✅' if v4_all else '❌')} | grad {g_range} / wu {w_range} |')
    L.append('')
    L.append("> 结论：类别属性跨四数据集成立 = 注入型两个成员（grad_ct=Σ‖∇m‖² 恒正、wu=静态嵌入）LR 相对 push 显著更低，堵死'实现差'攻击线（review3 §3.1/§3.6）。V3=效应量（OR 双分支：注入≤1.5 或 倍差≥2×）、V4=统计显著性（CI 分离），互补不冗余。注：PopQA 注入残留模型相关（grad_ct/wu LR 1.4–2.0，见 popqa_report.md §4 ⚠），靠倍差判据通过。\n")
    L.append('## §4 边界与口径标注\n')
    L.append('- 首 token 层面：ct_rank==1 与 pred_pos 单点干预均为首 token 层面判据（四数据集一致 scope limitation）。')
    L.append("- margin=0 伪失败：HARD 池部分样本 m_base=0、ct_rank=0（首 token 对、完整答案错）→ 三臂全 no_op 被 PP' 剔除。")
    L.append('- light/no-op：push 在 WIN 上恒 0（Σ‖v‖² 恒正），HARD 上 10.7–14.3%（∇m=0 交叉项归零）；grad_ct/wu no_op 同源于 m=0。')
    L.append("- grad_ct 表述：'剂量保真度最高'，不用'精确给药器'（实测 ratio 0.60–0.65）。")
    L.append('- early 窗 grad_ct 可能 LR 偏高（层窗效应）→ V 判据统一以 late 为准（已在上表）。')
    L.append("- CF 为 HARD_LOSE 原始分类，PopQA 含 popularity 分层，MQuAKE 含 sh/mh 维度——绝对强度跨数据集不可直接比，只比'释放 vs 注入'方向一致（定性跨数据集一致，绝对强度数据集依赖）。")
    L.append('- PopQA P2 双口径：主表用 f_rte 单调（分母=每层数百 routing），enriched 专项用 push LR CI 不重叠（low vs high）——两套判据口径见 popqa_report.md §4/§5 与 sup1_popqa_enriched_report.md §3。')
    md = '\n'.join(L) + '\n'
    open(os.path.join(outdir, 'unified_four_ds_table.md'), 'w').write(md)
    json.dump({'models': models, 'datasets': {ds: {m: {'b_push': data[ds][m]['j']['b_push'], 'grad': data[ds][m]['j'][DATASETS[ds]['grad_key']], 'b_wu': data[ds][m]['j']['b_wu'], 'V': {v: data[ds][m]['j'].get(v) for v in (V_KEYS + ('V6',) if ds == 'PopQA' else V_KEYS)}} for m in models if data[ds].get(m)} for ds in DATASETS}}, open(os.path.join(outdir, 'unified_four_ds_ci.json'), 'w'), indent=1, ensure_ascii=False)
    print(md)
    print(f'Saved: {os.path.join(outdir, 'unified_four_ds_table.md')} + {os.path.join(outdir, 'unified_four_ds_ci.json')}')
if __name__ == '__main__':
    main()
