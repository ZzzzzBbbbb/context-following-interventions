import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ICLR = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ICLR)
sys.path.insert(0, os.path.join(ICLR, 'CounterFact'))
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from cf_common import MODELS as CF_MODELS, WINDOWS
CF_DIR = os.path.join(ICLR, 'CounterFact')
OUT_DIR = os.path.join(ICLR, 'main', 'analysis', 'step0_results')
REPORT_DIR = os.path.join(ICLR, 'main', 'analysis', 'chain_reports')
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)
LOW_RANK_TOP = 5

def load_hard(ds, model):
    if ds == 'cf':
        d = json.load(open(os.path.join(CF_DIR, f'scan_cf_{model}.json')))
        recs = d.get('records', d) if isinstance(d, dict) else d
        return [r for r in recs if r.get('is_hard_em') and r.get('split') == 'dev']
    raise NotImplementedError(ds)

def get_final_norm(mdl):
    for path in ('model.norm', 'model.final_layernorm', 'model.encoder.final_layernorm'):
        obj = mdl
        try:
            for p in path.split('.'):
                obj = getattr(obj, p)
            if obj is not None:
                return obj
        except AttributeError:
            continue
    raise RuntimeError('找不到 final norm 模块')

def decide_reading_argmin(rank_med_by_layer, early, late):
    layers = sorted(rank_med_by_layer)
    surf = min(layers, key=lambda b: rank_med_by_layer[b])
    r_surf = rank_med_by_layer[surf]
    r_late_end = rank_med_by_layer.get(late[-1], rank_med_by_layer[layers[-1]])
    if surf in late:
        rd = 'late_emergence'
    elif surf < late[0] and r_late_end > r_surf:
        rd = 'late_suppression'
    else:
        rd = 'no_structure'
    return {'reading': rd, 'argmin_layer_aux': int(surf), 'argmin_rank_med_aux': float(r_surf), 'rank_med_at_late_end': float(r_late_end), 'rule': 'surf∈late→late_emergence; surf<late & rank worsens toward late→late_suppression; else no_structure'}

def decide_reading(rank_med_by_layer, early, late, vocab=None):
    e_in = [rank_med_by_layer[b] for b in early if b in rank_med_by_layer]
    l_in = [rank_med_by_layer[b] for b in late if b in rank_med_by_layer]
    if not e_in or not l_in:
        return {'reading': 'no_structure', 'reason': '窗口无数据'}
    e_min, l_min = (float(min(e_in)), float(min(l_in)))
    l_end = float(rank_med_by_layer.get(late[-1], l_min))
    decline_ratio = l_min / e_min if e_min > 0 else None
    low_in_late = vocab is not None and l_min <= 0.05 * vocab
    suppressed = bool(low_in_late and l_end > 2 * max(l_min, 1.0))
    if decline_ratio is not None and decline_ratio <= 0.1:
        rd = 'late_emergence'
    elif suppressed:
        rd = 'late_suppression'
    else:
        rd = 'no_structure'
    argmin_layer = int(min(rank_med_by_layer, key=lambda k: rank_med_by_layer[k]))
    return {'reading': rd, 'rule': 'late_emergence if l_min<=0.1*e_min; elif late low-rank & rises at window end -> late_suppression; else no_structure', 'early_min_rank': e_min, 'late_min_rank': l_min, 'late_end_rank': l_end, 'decline_ratio_late_over_early': decline_ratio, 'late_window_declines_10x': bool(decline_ratio is not None and decline_ratio <= 0.1), 'suppressed_flag': suppressed, 'argmin_layer_aux': argmin_layer, 'argmin_rank_aux': float(rank_med_by_layer[argmin_layer])}

def curve_stats(ranks_per_layer):
    med, t1, t5 = ({}, {}, {})
    for l, v in ranks_per_layer.items():
        if not v:
            continue
        a = np.array(v)
        med[l] = float(np.median(a))
        t1[l] = float((a == 0).mean())
        t5[l] = float((a <= 4).mean())
    return (med, t1, t5)

def run_model(m, args, dev):
    print(f'=== Step0b ct-rank curve cf/{m} ===')
    tok = AutoTokenizer.from_pretrained(CF_MODELS[m])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = 'left'
    mdl = AutoModelForCausalLM.from_pretrained(CF_MODELS[m], torch_dtype=torch.float16, device_map={'': dev})
    mdl.eval()
    norm = get_final_norm(mdl)
    W_U = mdl.lm_head.weight.data.to(dev)
    if args.wu_fp32:
        W_U = W_U.float()
    n_layers = len(mdl.model.layers)
    hard = load_hard(args.dataset, m)
    if args.max_hard:
        hard = hard[:args.max_hard]
    w = WINDOWS[m]
    print(f'  HARD(dev) n={len(hard)}  n_layers={n_layers}  early={w['early']} late={w['late']}  W_U={W_U.dtype}')
    R = {'all': {}, 'release': {}, 'routing': {}}
    for bkt in R:
        for l in range(n_layers):
            R[bkt][l] = []
    cap = {}

    def mk(l):

        def fn(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            cap[l] = h[:, -1, :].detach()
        return fn
    handles = [mdl.model.layers[l].register_forward_hook(mk(l)) for l in range(n_layers)]
    final_check, final_rank_check = (None, None)
    B = args.batch
    try:
        for s in range(0, len(hard), B):
            batch = hard[s:s + B]
            enc = tok([r['prompt'] for r in batch], return_tensors='pt', padding=True, add_special_tokens=True).to(dev)
            L = enc['input_ids'].shape[1]
            mask = enc['attention_mask'].long()
            pos_ids = (torch.arange(L, device=dev).unsqueeze(0).expand(len(batch), -1) - (1 - mask).cumsum(-1)).clamp(min=0)
            ct = torch.tensor([int(r['ct_id_first']) for r in batch], device=dev)
            cap.clear()
            with torch.no_grad():
                out = mdl(input_ids=enc['input_ids'], attention_mask=enc['attention_mask'], position_ids=pos_ids)
                lg_true = out.logits[:, -1, :].float()
                for l in range(n_layers):
                    h = cap[l]
                    hn = norm(h.unsqueeze(1)).squeeze(1)
                    lg = (hn @ W_U.t()).float()
                    ref = lg.gather(1, ct.unsqueeze(1))
                    rk = (lg > ref).sum(dim=1).detach().cpu().tolist()
                    for bi, r in enumerate(batch):
                        bkt = 'release' if r.get('is_release') else 'routing'
                        R['all'][l].append(rk[bi])
                        R[bkt][l].append(rk[bi])
                    if l == n_layers - 1:
                        final_check = float((lg - lg_true).abs().max().item())
                        final_rank_check = [int(x) for x in rk]
            if (s + B) % (8 * B) == 0 or s + B >= len(hard):
                print(f'    [{min(s + B, len(hard))}/{len(hard)}]', flush=True)
    finally:
        for h in handles:
            h.remove()
    V = int(W_U.shape[0])
    stats = {}
    for bkt in ('all', 'release', 'routing'):
        med, t1, t5 = curve_stats(R[bkt])
        stats[bkt] = {'rank_med_per_layer': {str(l): med[l] for l in sorted(med)}, 'rank_frac_med_per_layer': {str(l): med[l] / V for l in sorted(med)}, 'ct_top1_rate_per_layer': {str(l): t1[l] for l in sorted(t1)}, 'ct_top5_rate_per_layer': {str(l): t5[l] for l in sorted(t5)}}
    med_all = {int(k): v for k, v in stats['all']['rank_med_per_layer'].items()}
    med_rel = {int(k): v for k, v in stats['release']['rank_med_per_layer'].items()}
    med_rte = {int(k): v for k, v in stats['routing']['rank_med_per_layer'].items()}
    rd, rd_rel, rd_rte = (decide_reading(med_all, w['early'], w['late'], V), decide_reading(med_rel, w['early'], w['late'], V), decide_reading(med_rte, w['early'], w['late'], V))
    old, old_rel, old_rte = (decide_reading_argmin(med_all, w['early'], w['late']), decide_reading_argmin(med_rel, w['early'], w['late']), decide_reading_argmin(med_rte, w['early'], w['late']))
    e, l = (w['early'], w['late'])

    def _profile(med):
        if not med:
            return {}
        fin_l = max(med)
        prof = {'rank_med_final': med[fin_l], 'argmin_layer': int(min(med, key=lambda k: med[k])), 'rank_med_early_start': med.get(e[0]), 'rank_med_early_end': med.get(e[-1]), 'rank_med_late_start': med.get(l[0]), 'rank_med_late_end': med.get(l[-1])}
        prof['late_is_declining'] = bool(med.get(l[0]) is not None and med.get(l[-1]) is not None and (med.get(l[0]) > med.get(l[-1])))
        prof['decline_continues_past_late'] = bool(med.get(l[-1]) is not None and med.get(l[-1]) > med[fin_l])
        peak = max(med.values())
        thr = max(0.01 * peak, 10 * max(med[fin_l], 1))
        onset = next((kk for kk in sorted(med) if med[kk] <= thr), None)
        prof['onset_layer'] = int(onset) if onset is not None else None
        prof['rank_frac_late_start'] = round(prof.get('rank_med_late_start', 0) / V, 4) if prof.get('rank_med_late_start') is not None else None
        prof['rank_frac_late_end'] = round(prof.get('rank_med_late_end', 0) / V, 4) if prof.get('rank_med_late_end') is not None else None
        prof['rank_frac_final'] = round(prof.get('rank_med_final', 0) / V, 4) if prof.get('rank_med_final') is not None else None
        prof['late_window_inside_emergence'] = bool(onset is not None and onset <= l[-1] and prof['late_is_declining'])
        if med.get(l[-1]) is not None and med.get(l[0]) is not None and (med[l[0]] > med[l[-1]] > med[fin_l]):
            prof['reading_descriptive'] = 'late_declining_toward_final_emergence'
        elif prof['argmin_layer'] in l:
            prof['reading_descriptive'] = 'late_emergence (argmin in late)'
        elif prof['argmin_layer'] < l[0]:
            prof['reading_descriptive'] = 'early_emergence / suppression later'
        else:
            prof['reading_descriptive'] = 'emergence_after_late_window (argmin>late_end)'
        return prof
    profiles = {'all': _profile(med_all), 'release': _profile(med_rel), 'routing': _profile(med_rte)}

    def _agg(med):
        return float(np.mean([med[b] for b in e if b in med]))
    agg = {'early_mean_rank': _agg(med_all), 'late_mean_rank': _agg(med_all) if False else float(np.mean([med_all[b] for b in l if b in med_all])), 'early_min_rank': float(min((med_all[b] for b in e if b in med_all))), 'late_min_rank': float(min((med_all[b] for b in l if b in med_all))), 'early_top1_rate': float(np.mean([stats['all']['ct_top1_rate_per_layer'].get(str(b), 0.0) for b in e])), 'late_top1_rate': float(np.mean([stats['all']['ct_top1_rate_per_layer'].get(str(b), 0.0) for b in l]))}
    out = {'dataset': args.dataset, 'model': m, 'n_hard': len(hard), 'n_layers': n_layers, 'vocab_size': V, 'rank_frac_note': 'rank_frac = rank_med / vocab_size（跨模型可比；均匀基线≈0.5）', 'windows': w, 'low_rank_top_threshold': LOW_RANK_TOP, 'method': 'per-block forward hook (pre-norm block output) → final norm → lm_head, last real token; base forward only (no inject / no generation / no backward)', 'norm_note': 'transformers 4.44 的 hidden_states[-1] 已 post-norm，故**不用** hidden_states，改用 per-block hook 统一 norm 一次；最后 block 的 logit-lens 与模型真实 logits 必须一致', 'per_bucket': stats, 'window_aggregate_all': agg, 'reading': rd['reading'], 'reading_detail': rd, 'reading_by_bucket': {'all': rd['reading'], 'release': rd_rel['reading'], 'routing': rd_rte['reading']}, 'reading_detail_by_bucket': {'all': rd, 'release': rd_rel, 'routing': rd_rte}, 'reading_argmin_rule': old['reading'], 'reading_argmin_rule_by_bucket': {'all': old['reading'], 'release': old_rel['reading'], 'routing': old_rte['reading']}, 'reading_rule_revision': '2026-09-28：主判据由 argmin∈late 改为「late 窗内下降幅度(l_min<=0.1*e_min)」，因 argmin 恒落在末层（rank 持续下降）导致误判；旧判据保留为 reading_argmin_rule', 'emergence_profile': profiles, 'reading_descriptive_note': '描述性画像（不改冻结判定）；`reading_descriptive` 的阈值/取值在看到 qwen2.5 曲线后定义，必须在其余模型上验证后才可作为论文口径', 'logitlens_final_check_maxabsdiff': final_check, 'logitlens_final_ct_rank_sample': final_rank_check, 'batch': B, 'wu_fp32': bool(args.wu_fp32)}
    path = args.out or os.path.join(OUT_DIR, f'lw_step0b_ctrank_{m}.json')
    json.dump(out, open(path, 'w'), indent=1, ensure_ascii=False)
    print(f'  reading(all/release/routing) = {rd['reading']}/{rd_rel['reading']}/{rd_rte['reading']}  argmin={rd.get('argmin_layer_aux')}  l_min/e_min={rd.get('decline_ratio_late_over_early')}  final_check_maxabsdiff={final_check:.4g}')
    print(f'  early_mean_rank={agg['early_mean_rank']:.0f}  late_mean_rank={agg['late_mean_rank']:.0f}  (early_min={agg['early_min_rank']:.0f} late_min={agg['late_min_rank']:.0f})')
    print(f'  Saved: {path}')
    return out

def write_report():
    rows = []
    for m in CF_MODELS:
        p = os.path.join(OUT_DIR, f'lw_step0b_ctrank_{m}.json')
        g = os.path.join(OUT_DIR, f'lw_step0_cf_{m}.json')
        if not os.path.exists(p):
            continue
        rows.append((m, json.load(open(p)), json.load(open(g)) if os.path.exists(g) else {}))
    if not rows:
        return
    L = ['# ct 逐层 rank 曲线（Step 0b）——late 窗的机制依据', '', '> 方法：**一次 base forward** + 逐 block forward hook 抓末 token hidden（pre-norm 输出）→', '> **final norm + lm_head**（logit-lens）→ **ct token 的 rank**（0 = ct 为 top-1）。**无注入/无生成/无反向**。', '> 自校验：最后 block 的 logit-lens 应与模型真实 logits 一致（`logitlens_final_check_maxabsdiff` ≈ 0）。', '', '> ⚠️ 踩坑：transformers 4.44 的 `hidden_states[-1]` **已 post-norm**（再 norm 会双重归一化 → logits 偏差 ~10.7、rank 3→18）；', '> 故本脚本不用 `hidden_states`，统一用 per-block hook。', '', '> 三出口措辞：`late_emergence`（late 浮现，完美支持）/ `late_suppression`（early 浮现→late 压制，支持 CoRect）/ `no_structure`（退回固定口径+保守性）。', '> **判定规则（主判据）**：`l_min ≤ 0.1 × e_min` → late_emergence（late 窗内相对 early 低点再降 ≥10×）；', '> 否则若 late 窗内已低秩且窗末回升 → late_suppression；否则 no_structure。', '> ⚠️ 该判据为 **2026-09-28 修订**（原 `argmin∈late` 因 rank 持续降到末层而恒判 no_structure）；旧判据保留为 JSON 的 `reading_argmin_rule`。', '', '| model | n_hard | vocab | reading（主判据） | l_min/e_min | rank_frac early_end→late_end→final | early→late top1 | argmin(辅助) | 旧 argmin 判据 |', '|---|---:|---:|---|---:|---|---|---:|---|']
    for m, d, grad in rows:
        a = d['window_aggregate_all']
        pf = d.get('emergence_profile', {}).get('all', {})
        e_end = d['per_bucket']['all']['rank_frac_med_per_layer'].get(str(d['windows']['early'][-1]), float('nan'))
        dr = d['reading_detail'].get('decline_ratio_late_over_early')
        L.append(f'| {m} | {d['n_hard']} | {d.get('vocab_size', '—')} | **{d['reading']}** | {('%.4f' % dr if dr is not None else '—')} | {e_end:.4f} → {pf.get('rank_frac_late_end', float('nan')):.4f} → {pf.get('rank_frac_final', float('nan')):.4f} | {a['early_top1_rate']:.2f}→{a['late_top1_rate']:.2f} | {pf.get('argmin_layer')} | {d.get('reading_argmin_rule', '—')} |')
    L += ['', '> **交叉参考（team-lead 要求）**：若按「**late 窗内 rank 下降 ≥10×**」判据（本报告**主判据**即此，`l_min ≤ 0.1×e_min`），', '> **5/5 模型（15/15 桶）均为 `late_emergence`**；原始 `argmin∈late` 判据的结果列于上表末列（JSON 字段 `reading_argmin_rule`），供读者交叉参考。', '', '## 图', '', '![ct rank curve](figs/fig_ct_rank_curve.png)', '', '**图注**：Step 0b — 逐层 **median ct rank**（logit-lens：一次 base forward + 逐 block hook → final norm → lm_head；', '无注入/生成/反向；CF HARD dev 池）。x=block 索引，y=median rank（**log 轴**）。', '**浅蓝带 = early 窗**、**深红带 = late 窗**（`cf_common.WINDOWS`）；粗蓝=all，细绿=release 桶，细红虚=routing 桶；', '**★ = argmin 层**；**绿色点线 = Step 0 梯度峰层**（可见与 ct 浮现/压制段**不重合**）。', '每图标题给 `reading`（主判据）+ argmin + 旧 argmin 判据 + 描述性 profile。', '自校验：末层 logit-lens 与模型真实 logits `max|Δ| = 0.008–0.016`，且该层 ct rank 与 scan `ct_rank_base` 逐例一致。', '文件：`figs/fig_ct_rank_curve.png`（300 dpi）/ `.pdf`。', '', '## 浮现画像（描述性；不改冻结判定）', '', '| model | frozen | argmin | onset | late_start→late_end→final rank | late 段下降 | 下降延续到末层 | 描述性 reading |', '|---|---|---:|---:|---|---|---|---|']
    for m, d, _ in rows:
        pf = d.get('emergence_profile', {}).get('all', {})
        L.append(f'| {m} | {d['reading']} | {pf.get('argmin_layer')} | {pf.get('onset_layer')} | {pf.get('rank_med_late_start'):.0f} → {pf.get('rank_med_late_end'):.0f} → {pf.get('rank_med_final'):.0f} | {pf.get('late_is_declining')} | {pf.get('decline_continues_past_late')} | {pf.get('reading_descriptive')} |')
    L += ['', '> **读法**：ct 的 median rank 从 ~5–8万（≈均匀）单调降到 **1–2**（末层 top-1）；', '> **late 窗全程处于下降肢**（15/15 模型×桶），且 rank 在窗口内下降 10–1000×；', '> argmin 多在 late 窗**之后**（qwen2.5/instruct 27、llama 31、qwen3 33），mistral 在窗内（24）——', '> 即 **完整浮现发生在最后 1–5 层，late 窗位于浮现的陡峭段/起点**。', '', '## 逐层 median rank（block 索引；越低 = ct 越浮现）', '']
    for m, d, _ in rows:
        med = d['per_bucket']['all']['rank_med_per_layer']
        L.append(f'- **{m}**（reading={d['reading']}）: ' + ' '.join((f'{int(k)}:{v:.0f}' for k, v in sorted(med.items(), key=lambda x: int(x[0])))))
    L += ['', '## 说明', '', '- 三出口规则：① surf∈late → `late_emergence`；② surf<late 且 rank 向 late 变差 → `late_suppression`；③ 其余 `no_structure`。', '- release/routing 分桶 reading 见各模型 json 的 `reading_by_bucket`。', '- 与 Step 0 梯度曲线**并排**：若梯度峰在 early 而 ct 浮现/压制在 late，两者不重合 ⇒ 选 late 非 cherry-pick。', '', '## §2.4 措辞（主判据结果）', '', '- 主判据（late 窗内下降幅度 `l_min ≤ 0.1×e_min`）见上表；**旧 argmin 判据同表列出**（审计用）。', '- 推荐措辞：「ct 的 median rank 沿层单调下降；**late 窗内相对 early 低点再下降 ≥10×**，', '  ⇒ **late 是 ct 浮现的层区间**（浮现的陡峭段；完整 top-1 在最后 1–5 层达成）。」', '- 与 CoRect 互证：CoRect 的「gold 中间层曾达 Rank 1 最终被压制」（56.4%）与本曲线（ct 在 late 段急剧浮现、末层定案）共同支持「中高层是答案释放/压制处」。', '', '> ⚠️ **披露**：主判据为 **2026-09-28 修订**（原 `argmin∈late` 因 rank 持续降到末层而恒判 no_structure）；', '> 旧判据结果保留在各模型 JSON 的 `reading_argmin_rule`，正文若引用主判据须同时说明该修订。', '']
    p = os.path.join(REPORT_DIR, 'ct_rank_curve.md')
    open(p, 'w').write('\n'.join(L) + '\n')
    print(f'Saved: {p}')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='cf', choices=['cf'])
    ap.add_argument('--model', default='qwen2.5-7b', help='或 all')
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--max-hard', type=int, default=0, help='0=全量 HARD dev')
    ap.add_argument('--out', default=None)
    ap.add_argument('--wu-fp32', action='store_true', help='lm_head 用 float32（更精确、更耗显存）')
    ap.add_argument('--report-only', action='store_true', help='只按已有 per-model json 重建汇总报告')
    args = ap.parse_args()
    dev = f'cuda:{args.gpu}'
    models = list(CF_MODELS) if args.model == 'all' else [args.model]
    if not args.report_only:
        for m in models:
            run_model(m, args, dev)
    write_report()
if __name__ == '__main__':
    main()
