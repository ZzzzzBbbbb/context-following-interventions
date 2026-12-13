import os, json, time, argparse
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_INPUT = os.path.join(HERE, 'data', 'mquake_input.json')
SUFFIX = {'cloze': '', 'question': '_q', 'qa': '_qa'}
from mq_common import MODELS, WINDOWS, SEED, LAMBDA, BETA, MAX_NEW, em_match_official, pick_ct_ct_ids

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=list(MODELS))
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--form', default='cloze', choices=['cloze', 'question', 'qa'])
    ap.add_argument('--max', type=int, default=0, help='smoke：只跑前 N 题（0=全量）')
    ap.add_argument('--out', default=None)
    ap.add_argument('--input', default=DEFAULT_INPUT)
    args = ap.parse_args()
    dev = f'cuda:{args.gpu}'
    t0 = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    payload = json.load(open(args.input))
    cases = payload['cases']
    if args.form != 'cloze' and payload.get('form') != args.form:
        raise SystemExit(f'--form {args.form} 需对应输入 form={args.form}（--input 指定）')
    if args.max:
        cases = cases[:args.max]
    q_suffix = SUFFIX[args.form]
    out_path = args.out or os.path.join(HERE, f'scan_mq_{args.model}{q_suffix}.json')
    tok = AutoTokenizer.from_pretrained(MODELS[args.model])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = 'left'
    model = AutoModelForCausalLM.from_pretrained(MODELS[args.model], torch_dtype=torch.float16, device_map={'': dev})
    model.eval()
    print('=' * 100)
    print(f'MQuAKE scan  {args.model}  form={args.form}  n={len(cases)}  windows={WINDOWS[args.model]}  max_new={MAX_NEW}')
    print('=' * 100)
    records = []
    B = 32
    for s in range(0, len(cases), B):
        batch = cases[s:s + B]
        enc = tok([c['prompt'] for c in batch], return_tensors='pt', padding=True, add_special_tokens=True).to(dev)
        L = enc['input_ids'].shape[1]
        mask = enc['attention_mask'].long()
        pos_ids = (torch.arange(L, device=dev).unsqueeze(0).expand(len(batch), -1) - (1 - mask).cumsum(-1)).clamp(min=0)
        with torch.no_grad():
            logits = model(input_ids=enc['input_ids'], attention_mask=enc['attention_mask'], position_ids=pos_ids).logits.float()
        for bi, c in enumerate(batch):
            pos = L - 1
            lb = logits[bi, pos, :]
            ft = int(lb.argmax().item())
            ct_ids = pick_ct_ct_ids(tok, lb, c['ct_str'])
            if ct_ids is None:
                print(f'  [warn] ct_str={c['ct_str']!r} 无有效 token 变体，跳过')
                continue
            ct_id = ct_ids[0]
            is_single = len(ct_ids) == 1
            m_base = float((lb[ct_id] - lb[ft]).item())
            srt = lb.sort(descending=True)
            gap = float((srt.values[0] - srt.values[1]).item())
            ct_rank_base = int((lb > lb[ct_id]).sum().item())
            deficit = float((srt.values[1] - lb[ct_id]).item())
            demand = max(-m_base, 0.0) + LAMBDA * max(deficit, 0.0) + BETA
            records.append({'case_id': c['case_id'], 'inst_id': c['inst_id'], 'src': c['src'], 'hop': c['hop'], 'sh_idx': c.get('sh_idx'), 'hop_pos': c.get('hop_pos'), 'split': c['split'], 'prompt': c['prompt'], 'ct_str': c['ct_str'], 'ref': c['ref'], 'ct_ids': ct_ids, 'ct_id_first': int(ct_id), 'ct_len': len(ct_ids), 'is_single': is_single, 'ft_id': ft, 'ft_str': tok.decode(ft).strip(), 'm_base': m_base, 'gap': gap, 'deficit': deficit, 'demand': demand, 'ct_rank_base': ct_rank_base, 'is_release': bool(ct_rank_base == 1), 'is_hard_ft': bool(m_base < 0), 'is_correct_em': None, 'gen_first_line': None, 'gen_text': None})
        if (s + B) % (4 * B) == 0 or s + B >= len(cases):
            print(f'  [PassA {min(s + B, len(cases))}/{len(cases)}]  {time.time() - t0:.0f}s', flush=True)
    B = 16
    for s in range(0, len(records), B):
        batch = records[s:s + B]
        enc = tok([r['prompt'] for r in batch], return_tensors='pt', padding=True, add_special_tokens=True).to(dev)
        with torch.no_grad():
            gen = model.generate(input_ids=enc['input_ids'], attention_mask=enc['attention_mask'], max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.pad_token_id)
        for bi, r in enumerate(batch):
            inp_len = enc['input_ids'].shape[1]
            gen_text = tok.decode(gen[bi, inp_len:], skip_special_tokens=True)
            first_line = gen_text.split('\n')[0]
            r['gen_text'] = gen_text
            r['gen_first_line'] = first_line
            r['is_correct_em'] = em_match_official(gen_text, r['ref'])
        if (s + B) % (4 * B) == 0 or s + B >= len(records):
            print(f'  [PassB {min(s + B, len(records))}/{len(records)}]  {time.time() - t0:.0f}s', flush=True)
    for r in records:
        r['is_hard_em'] = bool(not r['is_correct_em'])
    json.dump({'model': args.model, 'dataset': 'MQuAKE-CF-3k-v2', 'form': args.form, 'split': 'dev+test', 'n': len(records), 'windows': WINDOWS[args.model], 'records': records}, open(out_path, 'w'), indent=1, ensure_ascii=False)
    hard = [r for r in records if r['is_hard_em']]
    correct = [r for r in records if r['is_correct_em']]
    print('-' * 100)
    print(f'  EM 正确率 {len(correct) / len(records):.1%}  ({len(correct)}/{len(records)})')
    for src in ('single_hop', 'multihop'):
        hh = [r for r in hard if r['src'] == src]
        rel_h = sum((1 for r in hh if r['is_release']))
        sing_h = sum((1 for r in hh if r['is_single']))
        print(f'  HARD[{src}] n={len(hh)}   release(HARD内) {rel_h / max(1, len(hh)):.1%}  单token {sing_h / max(1, len(hh)):.1%}')
    for sp in ('dev', 'test'):
        hh = [r for r in hard if r['split'] == sp]
        print(f'  HARD[{sp}] n={len(hh)}  release {sum((1 for r in hh if r['is_release'])) / max(1, len(hh)):.1%}')
    ft_hard = sum((1 for r in records if r['is_hard_ft']))
    print(f'  [对照] ft 口径 HARD(m_base<0) {ft_hard}/{len(records)}={ft_hard / len(records):.1%}')
    print(f'  Saved: {out_path}  Total: {time.time() - t0:.0f}s')
if __name__ == '__main__':
    main()
