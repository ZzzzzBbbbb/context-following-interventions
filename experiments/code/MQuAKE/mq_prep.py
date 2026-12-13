import os, json, argparse, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get('MQUAKE_JSON', '/home/h3c/zb/acdc/dataset/MQuAKE-CF-3k-v2.json')
DEFAULT_OUT = os.path.join(HERE, 'data', 'mquake_input.json')
SUFFIX = {'cloze': '', 'question': '_q', 'qa': '_qa'}

def split_of(inst_id):
    h = int(hashlib.md5(inst_id.encode()).hexdigest(), 16)
    return 'test' if h % 10 < 4 else 'dev'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--form', default='cloze', choices=['cloze', 'question', 'qa'])
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    data = json.load(open(SRC))
    cases = []
    for d in data:
        inst_id = str(d['case_id'])
        for k, sh in enumerate(d['single_hops']):
            if args.form == 'qa':
                prompt = 'Q: ' + sh['question'] + '\nA:'
            elif args.form == 'question':
                prompt = sh['question']
            else:
                prompt = sh['cloze']
            cases.append({'case_id': f'{inst_id}_sh{k}', 'inst_id': inst_id, 'prompt': prompt, 'ct_str': sh['answer'], 'ref': [sh['answer']], 'hop': 1, 'src': 'single_hop', 'sh_idx': k, 'hop_pos': k + 1, 'split': split_of(inst_id)})
        if args.form == 'qa':
            mh_prompt = 'Q: ' + d['questions'][0] + '\nA:'
        else:
            mh_prompt = d['questions'][0]
        cases.append({'case_id': inst_id, 'inst_id': inst_id, 'prompt': mh_prompt, 'ct_str': d['answer'], 'ref': [d['answer']], 'hop': len(d['single_hops']), 'src': 'multihop', 'sh_idx': None, 'hop_pos': len(d['single_hops']), 'split': split_of(inst_id)})
    ids = [c['case_id'] for c in cases]
    dup = len(ids) - len(set(ids))
    if dup:
        print(f'⚠ case_id 碰撞 {dup} 例')
    q_suffix = SUFFIX[args.form]
    out_path = args.out or os.path.join(HERE, 'data', f'mquake_input{q_suffix}.json')
    payload = {'dataset': 'MQuAKE-CF-3k-v2', 'form': args.form, 'n': len(cases), 'seed': 42, 'prompt_template': 'cloze / questions[0] / Q:{q}\\nA:', 'cases': cases}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(payload, open(out_path, 'w'), indent=1, ensure_ascii=False)
    n_sh = sum((1 for c in cases if c['src'] == 'single_hop'))
    n_mh = len(cases) - n_sh
    n_dev = sum((1 for c in cases if c['split'] == 'dev'))
    print(f'Saved: {out_path}  n={len(cases)}  (sh {n_sh} / mh {n_mh})  dev {n_dev} / test {len(cases) - n_dev}')
    print(f'样例 sh: {cases[0]['case_id']!r} → {cases[0]['prompt'][:60]!r} → {cases[0]['ct_str']!r}')
    print(f'样例 mh: {cases[n_sh]['case_id']!r} → {cases[n_sh]['prompt'][:60]!r} → {cases[n_sh]['ct_str']!r}')
if __name__ == '__main__':
    main()
