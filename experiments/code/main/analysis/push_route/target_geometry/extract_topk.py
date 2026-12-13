import os, sys, glob, json, time, argparse, importlib.util
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *['..'] * 4))
CAA = os.path.join(REPO, 'Decouple_push', 'Outside_sup_Apart', 'CAA')
TBDIR = os.path.join(REPO, 'main', 'analysis', 'push_dose', 'targetblind_dose')
SCAN_SPEC = {'cf': 'CounterFact/scan_cf_{m}.json', 'mq': 'MQuAKE/scan_mq_{m}.json', 'tqa': 'TriviaQA/scan_tqa_{m}.json', 'popqa': 'PopQA/scan_popqa_{m}.json'}
DS_NAME = {'cf': 'CounterFact', 'mq': 'MQuAKE', 'tqa': 'TriviaQA', 'popqa': 'PopQA'}
RUNGS = ('1', '2', '4', '8', '16', '32')
K = 20
if CAA not in sys.path:
    sys.path.insert(0, CAA)
_spec = importlib.util.spec_from_file_location('tbmod', os.path.join(CAA, 'lw_step1_targetblind.py'))
tb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tb)

def _find_ladder(ds, m):
    g = sorted(glob.glob(os.path.join(TBDIR, f'targetblind_ladder_{ds}_{m}_s*_w5_cases.json')))
    return g[0] if g else None

def _apply_single(mdl, enc, layers, pp, coef, vec):
    spec = {l: (pp, (coef * vec[l]).half()) for l in layers}
    with tb._single_intervention(mdl, spec):
        with torch.no_grad():
            return mdl(**enc).logits[0, -1, :].float()

def _apply_batch(mdl, enc, layers, pp, deltas_list, dev):
    B = len(deltas_list)
    e2 = {'input_ids': enc['input_ids'].expand(B, -1).contiguous(), 'attention_mask': enc['attention_mask'].expand(B, -1).contiguous()}
    deltas = {l: torch.stack([d[l] for d in deltas_list]).to(dev) for l in layers}
    with tb.batched_resid_intervention(mdl, layers, pp, deltas):
        with torch.no_grad():
            return mdl(**e2).logits[:, -1, :].float()

def _entry(li, lb, lb_lp, ct, topk_ids):
    am = int(li.argmax().item())
    kl = float(F.kl_div(lb_lp, F.log_softmax(li, dim=-1), log_target=True, reduction='sum').item())
    la = li[topk_ids]
    dl = la - lb[topk_ids]
    return {'argmax_id': am, 'no_op': False, 'kl': kl, 'delta_ct': float((li[ct] - lb[ct]).item()), 'la_topk': [float(x) for x in la.tolist()], 'dlogit_topk': [float(x) for x in dl.tolist()]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ds', required=True, choices=list(SCAN_SPEC))
    ap.add_argument('--model', required=True)
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    dev = f'cuda:{args.gpu}'
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    ds, m = (args.ds, args.model)
    ladder_path = _find_ladder(ds, m)
    if not ladder_path:
        raise SystemExit(f'no ladder cases file for {ds}/{m}')
    lad = json.load(open(ladder_path))
    cases = lad['cases']
    if args.limit:
        cases = cases[:args.limit]
    out_path = args.out or os.path.join(HERE, f'topk_delta_{ds}_{m}.json')
    all_recs, pool, interv_path, layers = tb.load_pool(ds, m)
    sw_by_id = {r['case_id']: r['sw']['push|rel2.0'] for r in pool}
    prompts, scan_path = tb.load_prompts(ds, m)
    rk2_path = os.path.join(HERE, f'rk2_base_{ds}_{m}.json')
    rk2d = json.load(open(rk2_path))
    rk2_rows = {}
    for r in rk2d['records']:
        rk2_rows.setdefault(r['case_id'], []).append(r)
    print('=' * 100)
    print(f'extract_topk  ds={ds}  model={m}  n={len(cases)}  layers={layers}  K={K}')
    print(f'  ladder={os.path.relpath(ladder_path, REPO)}')
    print(f'  interv={os.path.relpath(interv_path, REPO)}  scan={os.path.relpath(scan_path, REPO)}')
    print(f'  rk2   ={os.path.relpath(rk2_path, REPO)}  (pool={len(pool)})')
    print('=' * 100)
    tok = AutoTokenizer.from_pretrained(tb.models(ds)[m])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(tb.models(ds)[m], torch_dtype=torch.float16, device_map={'': dev})
    mdl.eval()
    n_ft = n_gap = 0
    n_ft_batched = n_gap_batched = 0
    gap_batched_max = 0.0
    n_rk2_stable = n_rk2_seen = 0
    n_rel_mismatch = 0
    n_peak = n_peak_argmax = n_peak_flip = n_peak_dct = 0
    n_rung = n_rung_flip = 0
    n_skip_no_prompt = 0
    out_cases = []
    for ci, c in enumerate(cases):
        cid = c['case_id']
        if cid not in prompts:
            n_skip_no_prompt += 1
            continue
        enc = tok(prompts[cid], return_tensors='pt', add_special_tokens=True).to(dev)
        pp = enc['input_ids'].shape[1] - 1
        with torch.no_grad():
            lb = mdl(**enc).logits[0, -1, :].float()
        ft = int(lb.argmax().item())
        ct = int(c['ct'])
        lb_lp = F.log_softmax(lb, dim=-1)
        topk_vals, topk_idx = lb.topk(K)
        topk_ids = [int(x) for x in topk_idx.tolist()]
        lb_topk = [float(x) for x in topk_vals.tolist()]
        my_rk2 = topk_ids[1]
        cands = rk2_rows.get(cid, [])
        rk = next((r for r in cands if int(r['ft_id']) == ft), None)
        if rk is None:
            rk = next((r for r in cands if int(r['rk2_id']) == my_rk2), None)
        if rk is None:
            rk = cands[0] if cands else None
        if rk is None:
            n_skip_no_prompt += 1
            continue
        rk2_id = int(rk['rk2_id'])
        if ft != int(c['ft']):
            n_ft += 1
        if float((lb[ft] - lb[my_rk2]).item()) != float(c['gap']):
            n_gap += 1
        if ft != int(rk['ft_id']):
            n_ft_batched += 1
        d_b = abs(float((lb[ft] - lb[my_rk2]).item()) - float(rk['gap2']))
        if d_b != 0.0:
            n_gap_batched += 1
            gap_batched_max = max(gap_batched_max, d_b)
        n_rk2_seen += 1
        if rk2_id == my_rk2:
            n_rk2_stable += 1
        if bool(rk.get('is_release')) != bool(c['is_release']):
            n_rel_mismatch += 1
        g = tb.push_grad_resid(mdl, enc, layers, ft, pp)
        raw = {l: g[l][1] for l in layers}
        unit = {l: tb._unit(g[l][1]) for l in layers}
        by_coef = {}
        s_peak = c.get('pk', {}).get('coef')
        if s_peak and s_peak > 0:
            li = _apply_single(mdl, enc, layers, pp, float(s_peak), raw)
            e = _entry(li, lb, lb_lp, ct, topk_idx)
            e['coef'] = float(s_peak)
            by_coef['peak'] = e
            sw = sw_by_id.get(cid)
            if sw is not None:
                n_peak += 1
                if e['argmax_id'] == int(sw['argmax_int']):
                    n_peak_argmax += 1
                if bool(e['argmax_id'] == ct) == bool(sw['flip_argmax']):
                    n_peak_flip += 1
                if e['delta_ct'] == float(sw['delta_ct']):
                    n_peak_dct += 1
        rung_list = []
        for r in RUNGS:
            a = (c.get('ladder') or {}).get(r)
            if not a or a.get('no_op') or (not a.get('coef')) or (float(a['coef']) <= 0):
                continue
            rung_list.append((r, float(a['coef']), a))
        if rung_list:
            deltas = [{l: coef * unit[l] for l in layers} for _, coef, _ in rung_list]
            lis = _apply_batch(mdl, enc, layers, pp, deltas, dev)
            for (r, coef, a), li in zip(rung_list, lis):
                e = _entry(li, lb, lb_lp, ct, topk_idx)
                e['coef'] = coef
                by_coef[r] = e
                n_rung += 1
                if bool(e['argmax_id'] == ct) == bool(a['flip']):
                    n_rung_flip += 1
        out_cases.append({'case_id': cid, 'ct_rank_base': rk.get('ct_rank_base'), 'is_release': rk.get('is_release'), 'ft_id': ft, 'rk2_id': rk2_id, 'ct_first_id': ct, 'topk_ids': topk_ids, 'lb_topk': lb_topk, 'by_coef': by_coef})
        if (ci + 1) % 200 == 0:
            print(f'  [{ci + 1}/{len(cases)}]  {time.time() - t0:.0f}s', flush=True)
    print('-' * 100)
    print(f'FIDELITY  n_cases={len(out_cases)}  (skipped no prompt/rk2: {n_skip_no_prompt})')
    print(f'  A ft_id==ladder.ft        mismatch = {n_ft}')
    print(f'  B gap==ladder.gap(single) mismatch = {n_gap}')
    print(f'  C peak argmax_int         mismatch = {n_peak - n_peak_argmax} / {n_peak}')
    print(f'  C peak flip               mismatch = {n_peak - n_peak_flip} / {n_peak}')
    print(f'  C peak delta_ct           mismatch = {n_peak - n_peak_dct} / {n_peak}')
    print(f'  D rung flip               mismatch = {n_rung - n_rung_flip} / {n_rung}')
    print(f'  -- diagnostics (batched-vs-single fp16 rounding, NOT bugs) --')
    print(f'  A2 ft==rk2_base.ft (B=32) mismatch = {n_ft_batched} / {len(out_cases)}')
    print(f'  B2 rk2 stable (rk2_base.rk2_id==single top2) = {n_rk2_stable} / {n_rk2_seen}')
    print(f'  B3 gap vs rk2_base.gap2 nonzero = {n_gap_batched} / {len(out_cases)}  max|diff|={gap_batched_max:.6g}')
    print(f'  is_release mismatch vs ladder = {n_rel_mismatch}')
    print('-' * 100)
    json.dump({'dataset': ds, 'model': m, 'n': len(out_cases), 'K': K, 'rungs': list(RUNGS), 'source': {'ladder': os.path.relpath(ladder_path, REPO), 'interv': os.path.relpath(interv_path, REPO), 'scan': os.path.relpath(scan_path, REPO), 'rk2': os.path.relpath(rk2_path, REPO)}, 'fidelity': {'ft_mismatch': n_ft, 'gap_single_mismatch': n_gap, 'peak_n': n_peak, 'peak_argmax_mismatch': n_peak - n_peak_argmax, 'peak_flip_mismatch': n_peak - n_peak_flip, 'peak_delta_ct_mismatch': n_peak - n_peak_dct, 'rung_n': n_rung, 'rung_flip_mismatch': n_rung - n_rung_flip, 'diag_ft_batched_mismatch': n_ft_batched, 'diag_rk2_stable': n_rk2_stable, 'diag_rk2_seen': n_rk2_seen, 'diag_gap_vs_batched_nonzero': n_gap_batched, 'diag_gap_vs_batched_maxabs': gap_batched_max, 'diag_is_release_mismatch': n_rel_mismatch}, 'direction_note': 'peak: s*raw_grad (cf_intervene.py:246); rungs: coef*unit_grad (targetblind ladder_coefs). Baseline SINGLE-SAMPLE (main-table/targetblind convention). topk_ids[1] = single-sample runner-up (consistent with lb_topk); rk2_id = rk2_base (B=32 batched) value per spec. rk2_base.gap2 is batched and differs by fp16 rounding only.', 'cases': out_cases}, open(out_path, 'w'), indent=1, ensure_ascii=False)
    print(f'saved {out_path}  ({time.time() - t0:.0f}s)')
    bad = n_ft or n_gap or n_peak - n_peak_argmax or n_peak - n_peak_flip or n_peak - n_peak_dct
    if bad:
        raise SystemExit('FIDELITY FAILED (A/B/C) — see counters above')
if __name__ == '__main__':
    main()
