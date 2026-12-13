import os, json, time, argparse
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *['..'] * 4))
_MODEL_ROOT = os.environ.get('CFR_MODEL_ROOT', '/home/h3c/zb/cfr/model')
MODELS = {'qwen2.5-7b': f'{_MODEL_ROOT}/model_qwen2.5-7b/Qwen/Qwen2___5-7B', 'llama-3.1-8b': f'{_MODEL_ROOT}/model_llama3.1-8b/LLM-Research/Meta-Llama-3___1-8B', 'qwen2.5-instruct': f'{_MODEL_ROOT}/model_qwen2.5-instruct/Qwen/Qwen2___5-7B-Instruct', 'mistral-7b': f'{_MODEL_ROOT}/model_mistral-7b/mistralai/Mistral-7B-v0.3', 'qwen3-8b-base': f'{_MODEL_ROOT}/model_qwen3-8b-base/Qwen/Qwen3-8B-Base'}
SEED = 42
DS = {'cf': ('CounterFact', 'scan_cf_{model}.json'), 'mq': ('MQuAKE', 'scan_mq_{model}.json'), 'tqa': ('TriviaQA', 'scan_tqa_{model}.json'), 'popqa': ('PopQA', 'scan_popqa_{model}.json')}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ds', required=True, choices=list(DS))
    ap.add_argument('--model', required=True, choices=list(MODELS))
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--max', type=int, default=0, help='smoke：只跑前 N 条（0=全量）')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    dev = f'cuda:{args.gpu}'
    t0 = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    sub, tmpl = DS[args.ds]
    scan_path = os.path.join(REPO, sub, tmpl.format(model=args.model))
    out_path = args.out or os.path.join(HERE, f'rk2_base_{args.ds}_{args.model}.json')
    payload = json.load(open(scan_path))
    records = payload['records']
    if args.max:
        records = records[:args.max]
    print('=' * 100)
    print(f'extract_rk2  ds={args.ds}  model={args.model}  n={len(records)}  scan={scan_path}')
    print('=' * 100)
    tok = AutoTokenizer.from_pretrained(MODELS[args.model])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = 'left'
    model = AutoModelForCausalLM.from_pretrained(MODELS[args.model], torch_dtype=torch.float16, device_map={'': dev})
    model.eval()
    out = []
    mism_ft, mism_gap = ([], [])
    B = 32
    for s in range(0, len(records), B):
        batch = records[s:s + B]
        enc = tok([r['prompt'] for r in batch], return_tensors='pt', padding=True, add_special_tokens=True).to(dev)
        L = enc['input_ids'].shape[1]
        mask = enc['attention_mask'].long()
        pos_ids = (torch.arange(L, device=dev).unsqueeze(0).expand(len(batch), -1) - (1 - mask).cumsum(-1)).clamp(min=0)
        with torch.no_grad():
            logits = model(input_ids=enc['input_ids'], attention_mask=enc['attention_mask'], position_ids=pos_ids).logits.float()
        for bi, r in enumerate(batch):
            pos = L - 1
            lb = logits[bi, pos, :]
            srt = lb.sort(descending=True)
            ft = int(srt.indices[0].item())
            rk2 = int(srt.indices[1].item())
            gap2 = float((srt.values[0] - srt.values[1]).item())
            if ft != int(r['ft_id']):
                mism_ft.append((r.get('case_id'), int(r['ft_id']), ft))
            if gap2 != float(r['gap']):
                mism_gap.append((r.get('case_id'), float(r['gap']), gap2))
            out.append({'case_id': r.get('case_id'), 'ft_id': ft, 'rk2_id': rk2, 'gap': float(r['gap']), 'gap2': gap2, 'ct_rank_base': r.get('ct_rank_base'), 'is_release': r.get('is_release'), 'split': r.get('split')})
        if (s + B) % (8 * B) == 0 or s + B >= len(records):
            print(f'  [{min(s + B, len(records))}/{len(records)}]  {time.time() - t0:.0f}s', flush=True)
    print('-' * 100)
    print(f'FIDELITY: n={len(out)}  ft_id mismatch={len(mism_ft)}  gap2!=gap mismatch={len(mism_gap)}')
    if mism_ft:
        print('  ft_id mismatches (case_id, stored, new):', mism_ft[:10])
    if mism_gap:
        print('  gap mismatches (case_id, stored, new):', mism_gap[:10])
    print('-' * 100)
    json.dump({'dataset': sub, 'model': args.model, 'scan': os.path.relpath(scan_path, REPO), 'n': len(out), 'fidelity_ft_mismatch': len(mism_ft), 'fidelity_gap_mismatch': len(mism_gap), 'records': out}, open(out_path, 'w'), indent=1, ensure_ascii=False)
    print(f'saved {out_path}  ({time.time() - t0:.0f}s)')
    if mism_ft or mism_gap:
        raise SystemExit(f'FIDELITY FAILED: ft={len(mism_ft)} gap={len(mism_gap)} — 预处理分歧，须排查')
if __name__ == '__main__':
    main()
