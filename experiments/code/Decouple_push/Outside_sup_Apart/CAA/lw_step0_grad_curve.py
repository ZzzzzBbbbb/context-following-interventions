import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ICLR = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ICLR)
sys.path.insert(0, os.path.join(ICLR, 'CounterFact'))
sys.path.insert(0, os.path.join(ICLR, 'phase3'))
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from cf_common import MODELS as CF_MODELS, WINDOWS
from p3_min_v2 import grads_all_layers
CF_DIR = os.path.join(ICLR, 'CounterFact')
OUT_DIR = os.path.join(ICLR, 'main', 'analysis')
os.makedirs(OUT_DIR, exist_ok=True)

def load_hard(ds, model):
    if ds == 'cf':
        d = json.load(open(os.path.join(CF_DIR, f'scan_cf_{model}.json')))
        recs = d.get('records', d) if isinstance(d, dict) else d
        return [r for r in recs if r.get('is_hard_em') and r.get('split') == 'dev']
    raise NotImplementedError(ds)

def resid_push_grads(model, enc, layers, target_token, pred_pos):
    caps, hooks = ({}, [])
    for l in layers:
        mod = model.model.layers[l]

        def mk(li):

            def fn(m_, i_, o_):
                hs = o_[0] if isinstance(o_, tuple) else o_
                x = hs.clone().requires_grad_(True)
                caps[li] = x
                return (x,) + tuple(o_[1:]) if isinstance(o_, tuple) else x
            return fn
        hooks.append(mod.register_forward_hook(mk(l)))
    out = model(**enc)
    loss = -out.logits[0, -1, target_token]
    g = torch.autograd.grad(loss, [caps[l] for l in layers])
    for h in hooks:
        h.remove()
    return {l: (caps[l][0, pred_pos].detach().cpu().float(), g[i][0, pred_pos].detach().cpu().float()) for i, l in enumerate(layers)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='cf', choices=['cf'])
    ap.add_argument('--model', default='qwen2.5-7b')
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--max-hard', type=int, default=0, help='0=全量 HARD')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    models = list(CF_MODELS) if args.model == 'all' else [args.model]
    dev = f'cuda:{args.gpu}'
    for m in models:
        print(f'=== Step0 grad curve {args.dataset}/{m} ===')
        tok = AutoTokenizer.from_pretrained(CF_MODELS[m])
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        mdl = AutoModelForCausalLM.from_pretrained(CF_MODELS[m], torch_dtype=torch.float16, device_map={'': dev})
        mdl.eval()
        hard = load_hard(args.dataset, m)
        if args.max_hard:
            hard = hard[:args.max_hard]
        n_layers = len(mdl.model.layers)
        lev = np.zeros(n_layers)
        print(f'  HARD n={len(hard)}  n_layers={n_layers}')
        for i, rec in enumerate(hard):
            enc = tok(rec['prompt'], return_tensors='pt', add_special_tokens=True).to(dev)
            pp = enc['input_ids'].shape[1] - 1
            with torch.no_grad():
                lb = mdl(**enc).logits[0, -1, :].float()
            pb = int(lb.argmax().item())
            g = resid_push_grads(mdl, enc, list(range(n_layers)), pb, pp)
            for l, (cap, grad) in g.items():
                lev[l] += float(grad.abs().sum().item())
            if (i + 1) % 200 == 0:
                print(f'    [{i + 1}/{len(hard)}]')
        lev /= max(len(hard), 1)
        w = WINDOWS[m]
        early = lev[w['early'][0]:w['early'][-1] + 1].mean()
        late = lev[w['late'][0]:w['late'][-1] + 1].mean()
        peak = int(np.argmax(lev))
        out = {'dataset': args.dataset, 'model': m, 'n_hard': len(hard), 'n_layers': n_layers, 'lev_mean_per_layer': [round(float(x), 4) for x in lev], 'peak_layer': peak, 'early_range': w['early'], 'early_mean': round(float(early), 4), 'late_range': w['late'], 'late_mean': round(float(late), 4), 'late_vs_early_ratio': round(float(late / early), 4) if early else None, 'reading': 'late-mechanism-backed' if peak in w['late'] else 'early-peak' if peak in w['early'] else 'peak-elsewhere'}
        path = args.out or os.path.join(OUT_DIR, f'lw_step0_{args.dataset}_{m}.json')
        json.dump(out, open(path, 'w'), indent=1, ensure_ascii=False)
        print(f'  peak={peak}  early_mean={out['early_mean']}  late_mean={out['late_mean']}  late/early={out['late_vs_early_ratio']}  reading={out['reading']}')
        print(f'  Saved: {path}')
if __name__ == '__main__':
    main()
