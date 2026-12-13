import os, sys, json, time, argparse
import numpy as np
import torch
import torch.nn.functional as F
from contextlib import contextmanager
from transformers import AutoModelForCausalLM, AutoTokenizer
HERE = os.path.dirname(os.path.abspath(__file__))
DECOUPLE = os.path.dirname(HERE)
ICLR = os.path.dirname(DECOUPLE)
TAU = 0.5
LEV_EPS = 1e-08
S_CLAMP = 10000.0
KL_EXCLUDE = 10.0
LEV_INEFF_T = 0.01
DS = {'mq': {'dir': 'MQuAKE', 'common': 'mq_common', 'scan': 'scan_mq_{model}.json', 'interv_json': 'results/sup1_mq_boot_ci.json', 'grad_key': 'b_grad', 'max_new': 16, 'sh_only': True}, 'tqa': {'dir': 'TriviaQA', 'common': 'stage0_common', 'scan': 'scan_tqa_{model}.json', 'interv_json': 'results/sup1_tqa_boot_ci_v2.json', 'grad_key': 'b_grad_ct', 'max_new': 16, 'sh_only': False}}

@contextmanager
def resid_intervention(model, spec):
    hooks = []
    for li, (pos, delta) in spec.items():
        mod = model.model.layers[li]
        d = delta.to(next(model.parameters()).device)

        def mk(p, dd):

            def fn(m, i, o):
                hs = o[0] if isinstance(o, tuple) else o
                x = hs.clone()
                x[0, p, :] += dd
                return (x,) + tuple(o[1:]) if isinstance(o, tuple) else x
            return fn
        hooks.append(mod.register_forward_hook(mk(pos, d)))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()

def grads_all_layers(model, enc, layers, target, pred_pos, kind='resid'):
    caps, hooks = ({}, [])
    for l in layers:
        mod = model.model.layers[l]

        def mk(li):

            def fn(m, i, o):
                hs = o[0] if isinstance(o, tuple) else o
                x = hs.clone().requires_grad_(True)
                caps[li] = x
                return (x,) + tuple(o[1:]) if isinstance(o, tuple) else x
            return fn
        hooks.append(mod.register_forward_hook(mk(l)))
    out = model(**enc)
    logits = out.logits[0, -1, :]
    if kind == 'resid':
        ct, ft = target
        loss = logits[ct] - logits[ft]
    else:
        loss = -logits[target]
    g = torch.autograd.grad(loss, [caps[l] for l in layers])
    for h in hooks:
        h.remove()
    return {l: (caps[l][0, pred_pos].detach().cpu().float(), g[i][0, pred_pos].detach().cpu().float()) for i, l in enumerate(layers)}

class _null:

    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False

def greedy_decode(model, enc_ids, max_new, spec, dev, keep_mask=None):
    ids = enc_ids.clone()
    for step in range(max_new):
        cm = resid_intervention(model, spec) if spec and step == 0 else _null()
        with cm:
            with torch.no_grad():
                logits_step = model(input_ids=ids).logits[0, -1, :]
        if keep_mask is not None and step == 0:
            logits_step = logits_step.masked_fill(~keep_mask.to(logits_step.device), float('-inf'))
        nxt = int(logits_step.argmax().item())
        ids = torch.cat([ids, torch.tensor([[nxt]], device=dev)], dim=1)
    return ids[0, enc_ids.shape[1]:].tolist()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=list(DS))
    ap.add_argument('--model', required=True)
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--window', default='late', choices=['early', 'late'])
    ap.add_argument('--alphas', default='0.05,0.1,0.2')
    ap.add_argument('--rel', type=float, default=2.0)
    ap.add_argument('--max', type=int, default=0, help='smoke：只处理前 N 个 case')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    cfg = DS[args.dataset]
    sys.path.insert(0, os.path.join(ICLR, cfg['dir']))
    common = __import__(cfg['common'])
    MODELS, WINDOWS = (common.MODELS, common.WINDOWS)
    SEED, LAMBDA, BETA = (common.SEED, common.LAMBDA, common.BETA)
    em_match_official = common.em_match_official
    alphas = [float(a) for a in args.alphas.split(',')]
    dev = f'cuda:{args.gpu}'
    t0 = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    layers = WINDOWS[args.model][args.window]
    scan_path = os.path.join(ICLR, cfg['dir'], cfg['scan'].format(model=args.model))
    scan = json.load(open(scan_path))
    recs = scan['records']
    if 'split' in (recs[0] if recs else {}):
        recs = [r for r in recs if r.get('split', 'dev') == 'dev']
    if cfg['sh_only']:
        recs = [r for r in recs if r.get('src') == 'single_hop']
    hard_pool = [r for r in recs if r['is_hard_em']]
    if args.max:
        hard_pool = hard_pool[:args.max]
    inj = json.load(open(os.path.join(ICLR, cfg['dir'], cfg['interv_json'])))['judgments'][args.model]
    lr_grad = inj[cfg['grad_key']]['lr']
    lr_wu = inj['b_wu']['lr']
    tok = AutoTokenizer.from_pretrained(MODELS[args.model])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODELS[args.model], torch_dtype=torch.float16, device_map={'': dev})
    model.eval()
    print('=' * 100)
    print(f'APC probe  dataset={args.dataset}  {args.model}  window={layers}({args.window})  HARD n={len(hard_pool)}  alphas={alphas}  @rel{args.rel}')
    print(f'  inj LR: grad={lr_grad}  wu={lr_wu}')
    print('=' * 100)
    records = []
    for ci, rec0 in enumerate(hard_pool):
        enc = tok(rec0['prompt'], return_tensors='pt', add_special_tokens=True).to(dev)
        pp = enc['input_ids'].shape[1] - 1
        with torch.no_grad():
            lb = model(**enc).logits[0, -1, :].float()
        ct = rec0['ct_id_first']
        ft = int(lb.argmax().item())
        m_base = float((lb[ct] - lb[ft]).item())
        deficit = rec0['deficit']
        demand = max(-m_base, 0.0) + LAMBDA * max(deficit, 0.0) + BETA
        pb_lp = F.log_softmax(lb, dim=-1)
        g_res = grads_all_layers(model, enc, layers, (ct, ft), pp, kind='resid')
        v_push = grads_all_layers(model, enc, layers, ft, pp, kind='resid_push')
        lev_push = sum((float((v_push[l][1] * g_res[l][1]).sum().item()) for l in layers))
        degen = bool(abs(lev_push) <= LEV_EPS)
        dir_un = bool(lev_push < -LEV_EPS)
        lev_ineff = bool(0.0 < lev_push < LEV_INEFF_T)
        s = min(args.rel * demand / lev_push, S_CLAMP) if lev_push > LEV_EPS else 0.0
        spec = {l: (pp, (s * v_push[l][1]).half()) for l in layers} if s else {}
        with resid_intervention(model, spec):
            with torch.no_grad():
                li = model(**enc).logits[0, -1, :].float()
        pi = F.log_softmax(li, dim=-1)
        kl = float(F.kl_div(pb_lp, pi, log_target=True, reduction='sum').nan_to_num(posinf=1000000.0, neginf=0.0).item())
        m_new = float((li[ct] - li[ft]).item())
        _argmax_int = int(li.argmax().item())
        _is_B = bool(m_new > 0 and _argmax_int != ct)
        _couple_rec = float((li[ct] - lb[ct]).item()) - float((li[_argmax_int] - lb[_argmax_int]).item())
        dd0 = greedy_decode(model, enc['input_ids'], cfg['max_new'], spec, dev)
        gen0 = tok.decode(dd0, skip_special_tokens=True).split('\n')[0]
        for sep in ('Human:', 'Assistant:', '\x08Q:', '\x08A:'):
            if sep in gen0:
                gen0 = gen0.split(sep)[0]
                break
        em0 = bool(em_match_official(gen0, rec0['ref']))
        q_base = F.softmax(lb, dim=-1)
        q_max = q_base.max()
        apc = {}
        for a in alphas:
            keep = q_base >= a * q_max
            false_mask_ct = bool(not bool(keep[ct].item()))
            dd = greedy_decode(model, enc['input_ids'], cfg['max_new'], spec, dev, keep_mask=keep)
            gen = tok.decode(dd, skip_special_tokens=True).split('\n')[0]
            for sep in ('Human:', 'Assistant:', '\x08Q:', '\x08A:'):
                if sep in gen:
                    gen = gen.split(sep)[0]
                    break
            em = bool(em_match_official(gen, rec0['ref']))
            apc[str(a)] = {'flip_em': em, 'false_mask_ct': false_mask_ct, 'n_keep': int(keep.sum().item()), 'tau_logit': float(lb.max().item() + np.log(a)), 'gen_first_line': gen, 'first_tok': int(dd[0]) if dd else None}
        records.append({'case_id': rec0['case_id'], 'is_release': bool(rec0['is_release']), 'ct_str': rec0['ct_str'], 'ct_rank_base': rec0['ct_rank_base'], 'm_base': m_base, 'm_new': m_new, 'lev_push': lev_push, 's': s, 'degenerate': degen, 'dir_unavailable': dir_un, 'lev_ineff': lev_ineff, 'kl': kl, 'no_op': bool(degen or dir_un), 'is_B': _is_B, 'couple': _couple_rec, 'baseline': {'flip_em': em0, 'gen_first_line': gen0, 'first_tok': int(dd0[0]) if dd0 else None}, 'apc': apc})
        if (ci + 1) % 50 == 0:
            print(f'  [{ci + 1}/{len(hard_pool)}]  {time.time() - t0:.0f}s', flush=True)
    out_pre = args.out or os.path.join(HERE, f'apc_{args.dataset}_{args.model}_{args.window}')
    path = f'{out_pre}.json'
    json.dump({'dataset': args.dataset, 'model': args.model, 'window': args.window, 'layers': layers, 'rel': args.rel, 'alphas': alphas, 'inj_lr': {'grad': lr_grad, 'wu': lr_wu}, 'n_hard': len(hard_pool), 'records': records}, open(path, 'w'), indent=1, ensure_ascii=False)
    print(f'Saved: {path}')
    print(f'Total: {time.time() - t0:.0f}s')
if __name__ == '__main__':
    main()
