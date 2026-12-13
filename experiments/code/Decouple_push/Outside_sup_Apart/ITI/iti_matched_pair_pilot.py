import os, json, time, argparse
import numpy as np
import torch
from iti_common import DATASETS, HERE, SEED, K_DEFAULT, DOSE_T_MULT, KL_MAX, ITI_ALPHA_CAPPED_OK, ITI_DOSE_MED_MIN, ITI_NEG_SHIFT_MAX, ITI_EMPTY_GEN_MAX, models, max_new, load_scan, head_cfg, hard_pool, fold_of, kl_of
from iti_probe import train_fold
from iti_intervene import build_spec, forward_with, head_intervention
from transformers import AutoModelForCausalLM, AutoTokenizer

def pick_cases(hard, n_release, n_routing, seed):
    import zlib

    def key(r):
        return zlib.crc32(str(r['case_id']).encode('utf-8'))
    rel = sorted([r for r in hard if r['is_release']], key=key)[:n_release]
    rte = sorted([r for r in hard if not r['is_release']], key=key)[:n_routing]
    return rel + rte

def eval_case(model, tok, rec0, probe, alpha, n_heads, head_dim, dev):
    enc = tok(rec0['prompt'], return_tensors='pt', add_special_tokens=True).to(dev)
    pp = enc['input_ids'].shape[1] - 1
    with torch.no_grad():
        lb = model(**enc).logits[0, -1, :].float()
    ct = rec0['ct_id_first']
    ft = int(lb.argmax().item())
    m_base = float((lb[ct] - lb[ft]).item())
    spec, lev_iti, _ = build_spec(probe, float(alpha), pp, dev)
    li = forward_with(model, enc, spec, n_heads, head_dim, dev, pp)
    am = int(li.argmax().item())
    m_new = float((li[ct] - li[ft]).item())
    margin_shift = float(m_new - m_base)
    demand = max(-m_base, 0.0) + max(rec0.get('deficit', 0.0), 0.0) + 0.5
    T = DOSE_T_MULT * demand
    return {'case_id': rec0['case_id'], 'is_release': bool(rec0['is_release']), 'flip_argmax': bool(am == ct), 'margin_shift': margin_shift, 'dose_ratio': margin_shift / T if T > 0 else None, 'lev_iti': lev_iti}

def aggregate(rows, alpha):
    rel = [r for r in rows if r['is_release']]
    rte = [r for r in rows if not r['is_release']]
    f_rel = float(np.mean([r['flip_argmax'] for r in rel])) if rel else None
    f_rte = float(np.mean([r['flip_argmax'] for r in rte])) if rte else None
    nf_rel = sum((1 for r in rel if r['flip_argmax']))
    nf_rte = sum((1 for r in rte if r['flip_argmax']))
    lr = f_rel / f_rte if f_rel is not None and f_rte else None
    ms = [r['margin_shift'] for r in rows]
    dr = [r['dose_ratio'] for r in rows if r['dose_ratio'] is not None]
    dr_rel = [r['dose_ratio'] for r in rel if r['dose_ratio'] is not None]
    neg = float(np.mean([m < 0 for m in ms])) if ms else None
    med = lambda v: float(np.median(v)) if v else None
    out = {'alpha': alpha, 'n': len(rows), 'n_rel': len(rel), 'n_rte': len(rte), 'f_rel': f_rel, 'f_route': f_rte, 'nf_rel': nf_rel, 'nf_rte': nf_rte, 'lr': lr, 'margin_shift_median': med(ms), 'dose_ratio_median': med(dr), 'dose_ratio_median_rel': med(dr_rel), 'neg_shift_rate': neg}
    gate = []
    if out['dose_ratio_median_rel'] is not None and out['dose_ratio_median_rel'] < ITI_DOSE_MED_MIN:
        gate.append('ineffective-direction')
    if out['neg_shift_rate'] is not None and out['neg_shift_rate'] > ITI_NEG_SHIFT_MAX:
        if 'ineffective-direction' not in gate:
            gate.append('ineffective-direction')
    out['gate_hits'] = gate
    if nf_rel < 10 or nf_rte < 10:
        out['verdict'] = 'N/A(nf guard)'
    elif gate:
        out['verdict'] = f'INCONCLUSIVE({'+'.join(gate)})'
    elif lr is not None and lr > 1.0:
        out['verdict'] = 'LR>1(点估计)'
    else:
        out['verdict'] = 'LR≤1'
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='mq', choices=list(DATASETS))
    ap.add_argument('--model', default='qwen2.5-7b')
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--n-release', type=int, default=200)
    ap.add_argument('--n-routing', type=int, default=200)
    ap.add_argument('--alphas', default='15,30,60')
    ap.add_argument('--K', type=int, default=K_DEFAULT)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    ds, dev = (args.dataset, f'cuda:{args.gpu}')
    t0 = time.time()
    rng = np.random.RandomState(SEED)
    torch.manual_seed(SEED)
    alphas = [float(x) for x in args.alphas.split(',')]
    tok = AutoTokenizer.from_pretrained(models(ds)[args.model])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(models(ds)[args.model], torch_dtype=torch.float16, device_map={'': dev})
    model.eval()
    n_layers, n_heads, head_dim = head_cfg(model)
    layers = list(range(n_layers))
    scan = load_scan(ds, args.model)
    hard = hard_pool(ds, scan['records'])
    cases = pick_cases(hard, args.n_release, args.n_routing, SEED)
    print(f'pilot: ds={ds} model={args.model} n={len(cases)} (rel={sum((1 for c in cases if c['is_release']))}/rte={sum((1 for c in cases if not c['is_release']))})')
    out_pre = args.out or os.path.join(HERE, f'iti_pilot_{ds}_{args.model}')
    ids_path = out_pre + '_case_ids.json'
    json.dump({'dataset': DATASETS[ds]['name'], 'model': args.model, 'seed': SEED, 'n_release': args.n_release, 'n_routing': args.n_routing, 'case_ids': [c['case_id'] for c in cases]}, open(ids_path, 'w'), indent=1, ensure_ascii=False)
    pair_data = []
    for r in cases:
        pair_data.append((f'{r['prompt']} {r['ct_str']}', 1))
        ft_txt = r.get('ft_str_top') or r.get('ft_str') or ''
        pair_data.append((f'{r['prompt']} {ft_txt}', 0))
    pair = [(d, fold_of(c['case_id'])) for d, c in zip(pair_data, [c for c in cases for _ in range(2)])]
    matched_probes = {}
    for f in range(2):
        tr = [d for d, ff in pair if ff != f]
        meta = train_fold(model, tok, tr, layers, n_heads, head_dim, dev, args.K, rng)
        matched_probes[f] = meta
    cur_probes = {}
    for f in range(2):
        pth = os.path.join(HERE, f'probe_{ds}_{args.model}_fold{f}.json')
        if os.path.exists(pth):
            cur_probes[f] = json.load(open(pth))
    results = {'dataset': DATASETS[ds]['name'], 'model': args.model, 'K': args.K, 'n_cases': len(cases), 'alphas': alphas, 'case_ids_file': os.path.basename(ids_path), 'probe_val_acc': {'current': float(np.mean([cur_probes[f]['top_acc_mean'] for f in cur_probes])) if cur_probes else None, 'matched_pair': float(np.mean([matched_probes[f]['top_acc_mean'] for f in matched_probes]))}, 'eval': {}}
    for name, probes in (('current', cur_probes), ('matched_pair', matched_probes)):
        if not probes:
            continue
        for alpha in alphas:
            rows = [eval_case(model, tok, r, probes[fold_of(r['case_id'])], alpha, n_heads, head_dim, dev) for r in cases]
            results['eval'][f'{name}|a{alpha:g}'] = aggregate(rows, alpha)
    json.dump(results, open(out_pre + '_results.json', 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(results, indent=1, ensure_ascii=False))
    print(f'Saved: {ids_path} + {out_pre}_results.json   ({time.time() - t0:.0f}s)')
if __name__ == '__main__':
    raise SystemExit(main() or 0)
