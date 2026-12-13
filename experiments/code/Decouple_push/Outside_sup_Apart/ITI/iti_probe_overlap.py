import os, json, argparse
from collections import Counter
from iti_common import DATASETS, HERE, models as ds_models, load_scan, correct_pool, hard_pool

def _dist_stats(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return (None, None)
    vals = sorted(vals)
    n = len(vals)
    med = vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2
    return (float(sum(vals) / n), float(med))

def _top_counts(counter, k=6):
    return ', '.join((f'{v}={c}' for v, c in counter.most_common(k))) or '—'

def analyse(ds, model):
    scan = load_scan(ds, model)
    recs = scan['records']
    pos = correct_pool(ds, recs)
    hard = hard_pool(ds, recs)
    pos_cid = {r['case_id'] for r in pos}
    hard_cid = {r['case_id'] for r in hard}
    pos_pr = {r.get('prompt', '') for r in pos}
    hard_pr = {r.get('prompt', '') for r in hard}
    p_len_c = [len(r.get('prompt', '')) for r in pos]
    h_len_c = [len(r.get('prompt', '')) for r in hard]
    p_len_w = [len(r.get('prompt', '').split()) for r in pos]
    h_len_w = [len(r.get('prompt', '').split()) for r in hard]
    p_ans = [len(str(r.get('ct_str', ''))) for r in pos]
    h_ans = [len(str(r.get('ct_str', ''))) for r in hard]
    p_rank = Counter((r.get('ct_rank_base') for r in pos))
    h_rank = Counter((r.get('ct_rank_base') for r in hard))
    p_src = Counter((r.get('src') for r in pos))
    h_src = Counter((r.get('src') for r in hard))
    m = {}
    m['dataset'], m['model'] = (DATASETS[ds]['name'], model)
    m['n_correct'], m['n_hard'] = (len(pos), len(hard))
    m['cid_inter'] = len(pos_cid & hard_cid)
    m['prompt_inter'] = len(pos_pr & hard_pr)
    m['prompt_mean_c'], m['prompt_med_c'] = _dist_stats(p_len_c + h_len_c)
    m['p_prompt_mean_c'], _ = _dist_stats(p_len_c)
    m['h_prompt_mean_c'], _ = _dist_stats(h_len_c)
    m['p_prompt_mean_w'], _ = _dist_stats(p_len_w)
    m['h_prompt_mean_w'], _ = _dist_stats(h_len_w)
    m['p_ans_mean'], m['p_ans_med'] = _dist_stats(p_ans)
    m['h_ans_mean'], m['h_ans_med'] = _dist_stats(h_ans)
    m['p_rank'], m['h_rank'] = (p_rank, h_rank)
    m['p_src'], m['h_src'] = (p_src, h_src)
    return m

def fmt(x, nd=2):
    return '—' if x is None else f'{x:.{nd}f}'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default=','.join(DATASETS))
    ap.add_argument('--models', default=','.join(['qwen2.5-7b', 'llama-3.1-8b', 'qwen2.5-instruct', 'mistral-7b', 'qwen3-8b-base']))
    ap.add_argument('--out', default=os.path.join(HERE, 'iti_probe_confound.md'))
    args = ap.parse_args()
    rows = []
    for ds in args.datasets.split(','):
        for model in args.models.split(','):
            if model not in ds_models(ds):
                continue
            try:
                rows.append(analyse(ds, model))
            except FileNotFoundError:
                continue
    L = ['# ITI probe 池混淆检查（零 GPU，review ITI re1 §P0-7）\n', '> 正类 = correct 池（EM 对），负类 = hard 池（EM 错）。若两池在**来源/难度/prompt 分布**上系统性不同，probe 可能学到 **pool membership** 而非纯 truth direction。\n', '## 池重叠（case_id / prompt）\n', '| dataset | model | n_correct | n_hard | case_id ∩ | prompt ∩ | prompt 交集占小池% |', '|---|---|---:|---:|---:|---:|---:|']
    for m in rows:
        small = min(m['n_correct'], m['n_hard']) or 1
        L.append(f'| {m['dataset']} | {m['model']} | {m['n_correct']} | {m['n_hard']} | {m['cid_inter']} | {m['prompt_inter']} | {m['prompt_inter'] / small:.1%} |')
    L.append('')
    L.append('## 分布差异（prompt 长度 / 答案长度）\n')
    L.append('| dataset | model | correct prompt mean(char/word) | hard prompt mean(char/word) | correct ans mean(char) | hard ans mean(char) |')
    L.append('|---|---|---:|---:|---:|---:|')
    for m in rows:
        L.append(f'| {m['dataset']} | {m['model']} | {fmt(m['p_prompt_mean_c'], 0)} / {fmt(m['p_prompt_mean_w'], 0)} | {fmt(m['h_prompt_mean_c'], 0)} / {fmt(m['h_prompt_mean_w'], 0)} | {fmt(m['p_ans_mean'], 1)} | {fmt(m['h_ans_mean'], 1)} |')
    L.append('')
    L.append('## ct_rank_base 分布\n')
    L.append('| dataset | model | correct ct_rank_base | hard ct_rank_base |')
    L.append('|---|---|---|---|')
    for m in rows:
        L.append(f'| {m['dataset']} | {m['model']} | {_top_counts(m['p_rank'])} | {_top_counts(m['h_rank'])} |')
    L.append('')
    L.append('## 数据集来源（src）分布\n')
    L.append('| dataset | model | correct src | hard src |')
    L.append('|---|---|---|---|')
    for m in rows:
        L.append(f'| {m['dataset']} | {m['model']} | {_top_counts(m['p_src'])} | {_top_counts(m['h_src'])} |')
    L.append('')
    L.append('## 结论（措辞受限）\n')
    L.append('> **probe construction may encode pool membership — a potential confound.**\n')
    L.append('> 本表仅作**描述性**零 GPU 证据；在 matched-pair / overlap 检查（P1 pilot）完成前，**不得**据此断言「根因已确定」。判读要点：\n')
    L.append('> - case_id / prompt 交集小 ⟹ 两池样本基本不重叠（重叠通常不是主要泄漏通道，但分布差异仍可能存在）；\n')
    L.append('> - prompt 长度 / 答案长度 / ct_rank_base / src 出现**系统性差异** ⟹ probe 可能部分编码池成员身份（pool membership），而非纯 truth direction。\n')
    md = '\n'.join(L) + '\n'
    open(args.out, 'w').write(md)
    print(md)
    print(f'Saved: {args.out}')
if __name__ == '__main__':
    raise SystemExit(main() or 0)
