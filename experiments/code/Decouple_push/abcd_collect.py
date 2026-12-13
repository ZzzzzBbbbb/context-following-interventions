import json
import os
HERE = os.path.dirname(os.path.abspath(__file__))
ICLR = os.path.dirname(HERE)
ARMS = ('push', 'grad_ct', 'wu')
DATASETS = [('MQuAKE', 'MQuAKE/results/sup1_mq_boot_ci.json', 'b_grad', 'SH-only cloze'), ('CounterFact', 'CounterFact/results/sup1_cf_boot_ci.json', 'b_grad', '全池 cloze'), ('PopQA', 'PopQA/results/sup1_popqa_boot_ci.json', 'b_grad_ct', '全池 Q:/A:'), ('TriviaQA', 'TriviaQA/results/sup1_tqa_boot_ci_v2.json', 'b_grad_ct', '全池 Q:/A:')]

def f3(v):
    return '—' if v is None else f'{v:.3f}'

def load(path):
    return json.load(open(os.path.join(ICLR, path)))

def main():
    data = {}
    for ds, path, gk, note in DATASETS:
        d = load(path)
        data[ds] = {'j': d['judgments'], 'gk': gk, 'note': note, 'path': path}
    L = ['# abcd 诊断产物汇总（couple / DoS / 三型 / dose_fidelity）\n', '> 本文件由 `Decouple_push/abcd_collect.py` 自动生成，数据源为四个 analysis 脚本的 boot_ci JSON（就地读取，未移动）。规格见 `abcd_spec_detailed.md` §2.2/§2.3/§4.4/§4.5。', "> 口径：PP'+KL 池；couple/DoS/三型/dose_fidelity 在 **release 子集**上统计；lev中位在 pp2 池；dirU% 分母为 **原始 HARD 池**（非 pp2）。\n", '> **三型 A/B/D 互斥完备（A+B+D=1）**：原「四型 A/B/C/D」的 **C 型恒为空集**（证明见 §3 脚注），故本表按三型呈现。\n', '> **couple 对注入臂（grad_ct/wu）恒为 0.000 属定义平凡零**：二者 A 型=100%（argmax≡ct），`Δlb[ct]−Δlb[argmax]≡0`。couple 只在 push 臂有信号。\n']
    L.append('## §1 couple = median(Δlb[ct] − Δlb[argmax])（release 子集）\n')
    L.append('| dataset | model | push | grad_ct | wu |')
    L.append('|---|---|---:|---:|---:|')
    for ds, _, _, _ in DATASETS:
        for m in data[ds]['j']:
            dg = data[ds]['j'][m]['diag']
            L.append(f'| {ds} | {m} | {f3(dg['push']['couple'])} | {f3(dg['grad_ct']['couple'])} | {f3(dg['wu']['couple'])} |')
        L.append('')
    L.append('> 越负 = ct 被连带压垮越重。信号集中于 MQuAKE/TriviaQA 的 qwen2.5 系（A 型占比最低、B 型最高）。\n')
    L.append('## §2 DoS = P(argmax ≠ ct) on release（第三方上位率）\n')
    L.append('| dataset | model | push | grad_ct | wu |')
    L.append('|---|---|---:|---:|---:|')
    for ds, _, _, _ in DATASETS:
        for m in data[ds]['j']:
            dg = data[ds]['j'][m]['diag']
            L.append(f'| {ds} | {m} | {f3(dg['push']['dos'])} | {f3(dg['grad_ct']['dos'])} | {f3(dg['wu']['dos'])} |')
        L.append('')
    L.append('> **grad_ct DoS 精确 0.000（全 20 格）**：注入型从不把第三方顶上来，与 A 型=100% 互为印证。\n')
    L.append('## §3 三型 A/B/D（release 占比，互斥完备，和=1）\n')
    L.append('| dataset | model | arm | A型 | B型 | D型 |')
    L.append('|---|---|---|---:|---:|---:|')
    for ds, _, _, _ in DATASETS:
        for m in data[ds]['j']:
            dg = data[ds]['j'][m]['diag']
            for arm in ARMS:
                q = dg[arm]['quad']
                L.append(f'| {ds} | {m} | {arm} | {f3(q['A'])} | {f3(q['B'])} | {f3(q['D'])} |')
        L.append('')
    L.append('> `C型 ≡ 0（结构空集；见下方脚注）`\n')
    L.append('> **C 型恒为空集（故原「四型」实为三型）**：release 池由 `ct_rank_base == 1` 定义（ct 为亚军）；C 型条件 `m_new ≤ 0 且 ct_rank_int < ct_rank_base` 要求 `ct_rank_int < 1` 即 `ct_rank_int == 0`，而 rank==0 意味着 ct 就是 argmax ⟹ `m_new = logit_ct − logit_ft ≥ 0`，与 `m_new ≤ 0` 矛盾（仅 `m_new == 0` 的测度零例外）。「ft 落到 ct 之下、但第三方 X 居首」属 **B 型**，故该情形已被 B 覆盖。\n')
    L.append('> **grad_ct 恒为 A 型=1.000**。push 的 B 型高 = 「缺排他约束」而非架构缺陷（abcd.md §2.3 关键论点）。\n')
    L.append('## §4 dose_fidelity = median(margin_shift / T)（release 子集）\n')
    L.append('| dataset | model | push | grad_ct | wu |')
    L.append('|---|---|---:|---:|---:|')
    for ds, _, _, _ in DATASETS:
        for m in data[ds]['j']:
            dg = data[ds]['j'][m]['diag']
            L.append(f'| {ds} | {m} | {f3(dg['push']['dose_fidelity'])} | {f3(dg['grad_ct']['dose_fidelity'])} | {f3(dg['wu']['dose_fidelity'])} |')
        L.append('')
    L.append('> grad_ct 剂量保真度最高且跨模型方差最小（≈0.88–0.99），支撑其「剂量保真度最高」表述。\n')
    L.append('## §5 lev中位（pp2 池）与 dirU%（原始 HARD 池）\n')
    L.append('| dataset | model | arm | lev中位 | dirU% |')
    L.append('|---|---|---|---:|---:|')
    for ds, _, _, _ in DATASETS:
        for m in data[ds]['j']:
            dg = data[ds]['j'][m]['diag']
            for arm in ARMS:
                L.append(f'| {ds} | {m} | {arm} | {f3(dg[arm]['lev_med'])} | {f3(dg[arm]['diru'])} |')
        L.append('')
    L.append('> **grad_ct dirU% 精确 0.000（全 20 格）**：杠杆 = Σ‖∇m‖² ≥ 0 恒正 ⟹ 免疫（abcd.md §2.4）。push 0.0–12.9%，wu 0.0–0.7%。\n')
    L.append('## §6 数据源与再生\n')
    L.append('| dataset | boot_ci JSON | judgments 键 | 池 |')
    L.append('|---|---|---|---|')
    for ds, path, gk, note in DATASETS:
        L.append(f'| {ds} | `{path}` | `{gk}` | {note} |')
    L.append('')
    L.append('再生：`conda run -n ZB python Decouple_push/abcd_collect.py`\n')
    L.append('上游（生成上述 JSON）：各数据集 analysis 脚本的 `diagnostic_block()`，见 `abcd_products_index.md`。\n')
    out = os.path.join(HERE, 'abcd_diagnostic_results.md')
    open(out, 'w').write('\n'.join(L) + '\n')
    print(f'Saved: {out}')
if __name__ == '__main__':
    main()
