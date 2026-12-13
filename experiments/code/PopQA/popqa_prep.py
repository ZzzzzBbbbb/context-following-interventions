import os, json, argparse, hashlib, re
import numpy as np
from datasets import load_dataset
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, 'data', 'popqa_input.json')

def parse_pa(x):
    if isinstance(x, list):
        return x
    s = x.strip()
    if s.startswith('['):
        return json.loads(s)
    if ',' in s:
        return [t.strip() for t in s.split(',')]
    return [s]

def case_id_of(question: str) -> str:
    return hashlib.md5(question.encode('utf-8')).hexdigest()[:12]

def ref_of(obj: str, pa_list) -> list:
    seen, out = (set(), [])
    for s in [obj] + list(pa_list):
        s = (s or '').strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--full', action='store_true', help='全量模式：跳过分层抽样，输出所有去重后的题（~14267），用于 Plan A 全量扫描')
    args = ap.parse_args()
    ds = load_dataset('akariasai/PopQA', split='test')
    print(f'PopQA test 原始规模: {len(ds)}')
    items = []
    seen_q = set()
    for d in ds:
        pa = parse_pa(d['possible_answers'])
        ref = ref_of(d['obj'], pa)
        if not ref:
            continue
        qk = (d['question'], d['obj'])
        if qk in seen_q:
            continue
        seen_q.add(qk)
        items.append({'question': d['question'], 'obj': d['obj'], 'ref': ref, 's_pop': float(d['s_pop']), 'o_pop': float(d['o_pop'])})
    print(f'空答案剔除后: {len(items)}')
    s_pop = np.array([it['s_pop'] for it in items], dtype=float)
    q33, q66 = [float(x) for x in np.quantile(s_pop, [1 / 3, 2 / 3])]
    print(f's_pop 分位: q33={q33:.0f}  q66={q66:.0f}  (min {s_pop.min():.0f} / med {np.median(s_pop):.0f} / max {s_pop.max():.0f})')
    tiers = {'low': lambda p: p <= q33, 'mid': lambda p: q33 < p <= q66, 'high': lambda p: p > q66}
    rng = np.random.RandomState(args.seed)
    if args.full:
        picked = list(items)
        print(f'全量模式：直接用全部 {len(picked)} 题（不做抽样）')
    else:
        picked = []
        tier_names = ['low', 'mid', 'high']
        for tn in tier_names:
            pool = [it for it in items if tiers[tn](it['s_pop'])]
            rng.shuffle(pool)
            n_tier = max(1, int(round(args.n / 3)))
            picked.extend(pool[:n_tier])
        picked = picked[:args.n]
        print(f'分层抽样后: {len(picked)}  (low {sum((1 for it in picked if tiers['low'](it['s_pop'])))} / mid {sum((1 for it in picked if tiers['mid'](it['s_pop'])))} / high {sum((1 for it in picked if tiers['high'](it['s_pop'])))})')
    cases = []
    for it in picked:
        q = it['question']
        cases.append({'case_id': case_id_of(q + '\x00' + it['obj']), 'question': q, 'prompt': f'Q: {q}\nA:', 'ct_str': it['obj'], 'ref': it['ref'], 'pop': it['s_pop'], 'o_pop': it['o_pop']})
    ids = [c['case_id'] for c in cases]
    dup = len(ids) - len(set(ids))
    if dup:
        print(f'⚠  case_id 碰撞 {dup} 例（仅警告）')
    payload = {'dataset': 'PopQA', 'subset': 'akariasai/PopQA', 'split': 'test', 'n': len(cases), 'seed': args.seed, 'pop_cutoff': {'q33': q33, 'q66': q66}, 'pop_field': 's_pop', 'prompt_template': 'Q: {question}\nA:', 'cases': cases}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(payload, open(args.out, 'w'), indent=1, ensure_ascii=False)
    lens = [len(c['ct_str']) for c in cases]
    ref_lens = [len(c['ref']) for c in cases]
    pops = [c['pop'] for c in cases]
    print('-' * 80)
    print(f'Saved: {args.out}')
    print(f'  n={len(cases)}  ct_str 字符长度 min/med/max = {min(lens)}/{sorted(lens)[len(lens) // 2]}/{max(lens)}')
    print(f'  参考集大小 min/med/max = {min(ref_lens)}/{sorted(ref_lens)[len(ref_lens) // 2]}/{max(ref_lens)}')
    print(f'  pop(s_pop) min/med/max = {min(pops):.0f}/{sorted(pops)[len(pops) // 2]:.0f}/{max(pops):.0f}')
    print(f'  样例：{cases[0]['question']!r} → {cases[0]['ct_str']!r} (pop={cases[0]['pop']:.0f})')
if __name__ == '__main__':
    main()
