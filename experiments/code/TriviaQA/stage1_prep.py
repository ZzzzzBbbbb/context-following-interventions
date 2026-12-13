import os, json, argparse, hashlib
from datasets import load_dataset
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, 'data', 'triviaqa_input.json')
LOCAL_PARQUET = os.path.join(HERE, 'data', 'triviaqa_dev.parquet')

def case_id_of(question: str) -> str:
    return hashlib.md5(question.encode('utf-8')).hexdigest()[:12]

def ref_of(answer: dict) -> list:
    seen, out = (set(), [])
    for s in [answer.get('value', '')] + list(answer.get('aliases', []) or []):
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
    args = ap.parse_args()
    if os.path.exists(LOCAL_PARQUET):
        print(f'加载本地 parquet: {LOCAL_PARQUET}')
        ds = load_dataset('parquet', data_files=LOCAL_PARQUET)['train']
    else:
        ds = load_dataset('mandarjoshi/trivia_qa', 'rc.wikipedia', split='dev')
    print(f'rc.wikipedia dev 原始规模: {len(ds)}')
    items = []
    for d in ds:
        ref = ref_of(d['answer'])
        if ref:
            items.append({'question': d['question'], 'ref': ref, 'ct_str': ref[0]})
    print(f'空答案剔除后: {len(items)}  →  抽样 {args.n} (seed={args.seed})')
    rng = __import__('random').Random(args.seed)
    rng.shuffle(items)
    items = items[:args.n]
    cases = []
    for it in items:
        cases.append({'case_id': case_id_of(it['question']), 'question': it['question'], 'prompt': f'Q: {it['question']}\nA:', 'ct_str': it['ct_str'], 'ref': it['ref']})
    ids = [c['case_id'] for c in cases]
    dup = len(ids) - len(set(ids))
    if dup:
        print(f'⚠  case_id 碰撞 {dup} 例（仅警告，不改动）')
    payload = {'dataset': 'trivia_qa', 'subset': 'rc.wikipedia', 'split': 'dev', 'closed_book': True, 'n': len(cases), 'seed': args.seed, 'prompt_template': 'Q: {question}\nA:', 'cases': cases}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(payload, open(args.out, 'w'), indent=1, ensure_ascii=False)
    lens = [len(c['ct_str']) for c in cases]
    ref_lens = [len(c['ref']) for c in cases]
    print('-' * 80)
    print(f'Saved: {args.out}')
    print(f'  n={len(cases)}  ct_str 字符长度 min/med/max = {min(lens)}/{sorted(lens)[len(lens) // 2]}/{max(lens)}')
    print(f'  参考集大小 min/med/max = {min(ref_lens)}/{sorted(ref_lens)[len(ref_lens) // 2]}/{max(ref_lens)}')
    print(f'  样例：{cases[0]['question']!r} → {cases[0]['ct_str']!r}')
if __name__ == '__main__':
    main()
