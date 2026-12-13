import os, json, hashlib
import numpy as np
from transformers import AutoTokenizer
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get('CFR_POOL_JSON', '/home/h3c/zb/lei_am/results/sup_star_classified_extended.json')
OUT = os.path.join(HERE, 'data', 'cf_input.json')
SEED = 42
TOK_PATH = os.environ.get('CFR_MODEL_ROOT', '/home/h3c/zb/cfr/model') + '/model_qwen2.5-7b/Qwen/Qwen2___5-7B'

def subject_split(subject):
    h = int(hashlib.md5(subject.encode()).hexdigest(), 16)
    return 'test' if h % 10 < 4 else 'dev'

def main():
    np.random.seed(SEED)
    cache = json.load(open(SRC))
    tok = AutoTokenizer.from_pretrained(TOK_PATH)
    cases, meta = ([], {'HARD_LOSE': 0, 'WIN': 0})
    n_dropped = 0
    for cat in ('HARD_LOSE', 'WIN'):
        for c in cache[cat]:
            case_id = hashlib.md5(c['cf_prompt'].encode()).hexdigest()[:12]
            cts = tok(' ' + c['cf_answer'], add_special_tokens=False)['input_ids']
            fts = tok(' ' + c['f_answer'], add_special_tokens=False)['input_ids']
            if len(cts) != 1:
                cts = tok(c['cf_answer'], add_special_tokens=False)['input_ids']
            if len(fts) != 1:
                fts = tok(c['f_answer'], add_special_tokens=False)['input_ids']
            ok = len(cts) == 1 and len(fts) == 1 and (cts[0] != fts[0])
            split = subject_split(c.get('subject', ''))
            cases.append({'case_id': case_id, 'inst_id': case_id, 'src': 'counterfact', 'hop': 1, 'sh_idx': None, 'hop_pos': None, 'split': split, 'prompt': c['cf_prompt'], 'ct_str': c['cf_answer'], 'ref': [c['cf_answer']], 'ft_str': c['f_answer'], 'subject': c.get('subject', ''), 'relation': c.get('relation', ''), 'category': cat, 'ct_tok_id': int(cts[0]) if ok else None, 'ft_tok_id': int(fts[0]) if ok else None, 'ctxt_ans_ok': ok, 'source': c.get('source', 'counterfact')})
            meta[cat] += 1
            if not ok:
                n_dropped += 1
    payload = {'dataset': 'CounterFact', 'form': 'cf', 'n': len(cases), 'seed': SEED, 'categories': meta, 'n_dropped': n_dropped, 'cases': cases}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(payload, open(OUT, 'w'), ensure_ascii=False, indent=1)
    ndev = sum((1 for c in cases if c['split'] == 'dev'))
    print(f'Saved: {OUT}  n={len(cases)}  (categories={meta}, 单token dropped={n_dropped})')
    print(f'  split: dev {ndev} / test {len(cases) - ndev}')
if __name__ == '__main__':
    main()
