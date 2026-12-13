import os, json, time, argparse
import numpy as np
import torch
import torch.nn.functional as F
from contextlib import contextmanager
from transformers import AutoModelForCausalLM, AutoTokenizer
from popqa_common import MODELS, WINDOWS, SEED, LAMBDA, BETA, MAX_NEW, WIN_N, S_EXTREME, em_match_official, load_scan
TAU = 0.5
LEV_EPS = 1e-08
S_CLAMP = 10000.0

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

def measure(li, lb, pb, ct, ft, T, m_base, s=None, degenerate=False, dir_unavailable=False):
    am = int(li.argmax().item())
    m_new = float((li[ct] - li[ft]).item())
    pi = F.log_softmax(li, dim=-1)
    _kl = F.kl_div(pb, pi, log_target=True, reduction='sum')
    _kl = torch.nan_to_num(_kl, posinf=1000000.0, neginf=0.0)
    _kl_finite = bool(torch.isfinite(_kl).item())
    return {'flip_margin': bool(m_new > 0), 'flip_argmax': bool(am == ct), 'm_new': m_new, 'margin_shift': float(m_new - m_base), 'ratio': float((m_new - m_base) / T) if T > 0 else None, 'ct_rank_int': int((li > li[ct]).sum().item()), 'argmax_int': am, 'delta_ct': float((li[ct] - lb[ct]).item()), 'delta_argmax': float((li[am] - lb[am]).item()), 'kl': float(_kl.item()) if _kl_finite else float('nan'), 'kl_valid': _kl_finite, 'T': float(T), 's': float(s) if s is not None else None, 's_extreme': bool(s is not None and s > S_EXTREME), 'degenerate': bool(degenerate), 'dir_unavailable': bool(dir_unavailable), 'no_op': bool(degenerate or dir_unavailable)}

class _null:

    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False

def greedy_decode(model, enc_ids, max_new, spec, dev):
    ids = enc_ids.clone()
    for step in range(max_new):
        cm = resid_intervention(model, spec) if spec and step == 0 else _null()
        with cm:
            with torch.no_grad():
                logits_step = model(input_ids=ids).logits[0, -1, :]
        nxt = int(logits_step.argmax().item())
        ids = torch.cat([ids, torch.tensor([[nxt]], device=dev)], dim=1)
    return ids[0, enc_ids.shape[1]:].tolist()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=list(MODELS))
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--window', default='late', choices=['early', 'late'])
    ap.add_argument('--max', type=int, default=0, help='smoke：每池只处理前 N 个 case')
    ap.add_argument('--out', default=None)
    ap.add_argument('--scan', default=None, help='scan JSON 路径（默认 load_scan(model)，即抽样版）')
    ap.add_argument('--enriched', type=int, default=0, help='enriched 池：HARD 池 = 全量 release + 每 tier 按 s_pop 分层抽 N 个 routing（仅 late 窗适用）。0 = 不用 enriched（默认 2000 抽样版全 HARD）。WIN 池不受影响（仍 seed=42 抽 300）。')
    ap.add_argument('--tiers', default='low,mid,high', help='enriched routing 分层（默认低/中/高）')
    ap.add_argument('--no-win', action='store_true', help='跳过 WIN 池（enriched 模式建议打开：WIN 分析不随池扩张变化，省 GPU）')
    ap.add_argument('--case-ids', default=None, help='逗号分隔 case_id 子集：只干预指定 case（review3 §2.2 补跑 EM 翻转行用），可与 --scan 组合（用 patch 后的 scan 重新选池）')
    ap.add_argument('--rel', type=float, default=2.0, help='剂量相对倍数 T = rel*demand（默认 2.0；C4 剂量验证用 rel1.0）')
    args = ap.parse_args()
    rel = args.rel
    key = f'rel{rel}'
    dev = f'cuda:{args.gpu}'
    t0 = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    layers = WINDOWS[args.model][args.window]
    scan = load_scan(args.model)
    if args.scan:
        scan = json.load(open(args.scan))
    recs = scan['records']
    hard_pool = [r for r in recs if r['is_hard_em']]
    win_pool = [r for r in recs if r['is_correct_em']]
    rng = np.random.RandomState(SEED)
    rng.shuffle(win_pool)
    win_pool = win_pool[:WIN_N]
    subset_ids = None
    if args.case_ids:
        subset_ids = set(args.case_ids.split(','))
        hard_pool = [r for r in hard_pool if r['case_id'] in subset_ids]
        win_pool = [r for r in win_pool if r['case_id'] in subset_ids]
    if args.enriched > 0:
        q33 = scan.get('pop_cutoff', {}).get('q33', None)
        q66 = scan.get('pop_cutoff', {}).get('q66', None)
        if q33 is None or q66 is None:
            raise SystemExit('--enriched 需要 scan JSON 含 pop_cutoff（全量 scan 产物）')

        def tier_of(r):
            if r.get('pop') is None:
                return None
            if r['pop'] <= q33:
                return 'low'
            if r['pop'] <= q66:
                return 'mid'
            return 'high'
        rel_pool = [r for r in hard_pool if r['is_release']]
        rte_pool = [r for r in hard_pool if not r['is_release']]
        tiers = [t.strip() for t in args.tiers.split(',')]
        rte_sel = []
        for t in tiers:
            pool_t = [r for r in rte_pool if tier_of(r) == t]
            rng.shuffle(pool_t)
            rte_sel.extend(pool_t[:args.enriched])
        hard_pool = rel_pool + rte_sel
        print(f'[enriched] HARD 池 = 全量 release {len(rel_pool)} + 每 tier routing {args.enriched}（low/mid/high）→ 共 {len(hard_pool)}')
        for t in tiers:
            pool_t = [r for r in rte_sel if tier_of(r) == t]
            print(f'    [{t}] routing 选取 {len(pool_t)}')
    if args.max:
        hard_pool, win_pool = (hard_pool[:args.max], win_pool[:args.max])
    tok = AutoTokenizer.from_pretrained(MODELS[args.model])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODELS[args.model], torch_dtype=torch.float16, device_map={'': dev})
    model.eval()
    W_U = model.lm_head.weight.data.float().cpu()
    print('=' * 100)
    print(f'PopQA intervene  {args.model}  window={layers} ({args.window})  HARD n={len(hard_pool)}  WIN n={len(win_pool)}  @rel{rel}')
    print('=' * 100)

    def run_pool(pool, mode):
        records = []
        for ci, rec0 in enumerate(pool):
            enc = tok(rec0['prompt'], return_tensors='pt', add_special_tokens=True).to(dev)
            pp = enc['input_ids'].shape[1] - 1
            with torch.no_grad():
                lb = model(**enc).logits[0, -1, :].float()
            ct = rec0['ct_id_first']
            ft = int(lb.argmax().item())
            m_base = float((lb[ct] - lb[ft]).item())
            srt = lb.sort(descending=True)
            gap = float((srt.values[0] - srt.values[1]).item())
            deficit = rec0['deficit']
            demand = max(-m_base, 0.0) + LAMBDA * max(deficit, 0.0) + BETA
            pb_lp = F.log_softmax(lb, dim=-1)
            g_res = grads_all_layers(model, enc, layers, (ct, ft), pp, kind='resid')
            v_push = grads_all_layers(model, enc, layers, ft, pp, kind='resid_push')
            w_ct = W_U[ct].clone()
            w_ct = w_ct / w_ct.norm().clamp_min(1e-08)
            v_grad = {l: g_res[l][1] for l in layers}
            lev_grad_ct = sum((float((v_grad[l] @ v_grad[l]).item()) for l in layers))
            if mode == 'hard':
                lev_push = sum((float((v_push[l][1] * g_res[l][1]).sum().item()) for l in layers))
                lev_wu = sum((float((w_ct * g_res[l][1]).sum().item()) for l in layers))
                spec_tag = 'full_grad_residual'
            else:
                lev_push = sum((float((v_push[l][1] ** 2).sum().item()) for l in layers))
                lev_wu = -sum((float((w_ct * v_push[l][1]).sum().item()) for l in layers))
                spec_tag = 'unified_win'
            degen_push = bool(abs(lev_push) <= LEV_EPS)
            dir_unavail_push = bool(lev_push < -LEV_EPS)
            degen_grad = bool(abs(lev_grad_ct) <= LEV_EPS)
            dir_unavail_grad = bool(lev_grad_ct < -LEV_EPS)
            degen_wu = bool(abs(lev_wu) <= LEV_EPS)
            dir_unavail_wu = bool(lev_wu < -LEV_EPS)
            rec = {'case_id': rec0['case_id'], 'question': rec0['question'], 'ct_str': rec0['ct_str'], 'ref': rec0['ref'], 'pop': rec0.get('pop'), 'o_pop': rec0.get('o_pop'), 'ct_first': int(ct), 'ct_ids': rec0['ct_ids'], 'ct_len': rec0['ct_len'], 'is_single': rec0['is_single'], 'is_release': rec0['is_release'], 'ct_rank_base': rec0['ct_rank_base'], 'is_correct_em_base': rec0['is_correct_em'], 'ref_n': len(rec0['ref']), 'spec': spec_tag, 'm_base': m_base, 'gap': gap, 'deficit': deficit, 'demand': demand, 'lev_push': lev_push, 'lev_grad_ct': lev_grad_ct, 'lev_wu': lev_wu, 'ft_scan_match': bool(ft == rec0['ft_id']), 'sw': {}}
            for arm in ('push', 'grad_ct', 'wu'):
                if arm == 'push':
                    lev, degen, dir_un = (lev_push, degen_push, dir_unavail_push)
                elif arm == 'grad_ct':
                    lev, degen, dir_un = (lev_grad_ct, degen_grad, dir_unavail_grad)
                else:
                    lev, degen, dir_un = (lev_wu, degen_wu, dir_unavail_wu)
                s = min(rel * demand / lev, S_CLAMP) if lev > LEV_EPS else 0.0
                if s:
                    if arm == 'push':
                        spec = {l: (pp, (s * v_push[l][1]).half()) for l in layers}
                    elif arm == 'grad_ct':
                        spec = {l: (pp, (s * v_grad[l]).half()) for l in layers}
                    else:
                        spec = {l: (pp, (s * w_ct).half()) for l in layers}
                else:
                    spec = {}
                with resid_intervention(model, spec):
                    with torch.no_grad():
                        li = model(**enc).logits[0, -1, :].float()
                m = measure(li, lb, pb_lp, ct, ft, rel * demand, m_base, s=s, degenerate=degen, dir_unavailable=dir_un)
                dd = greedy_decode(model, enc['input_ids'], MAX_NEW, spec, dev)
                gen_line = tok.decode(dd, skip_special_tokens=True).split('\n')[0]
                em_int = em_match_official(gen_line, rec0['ref'])
                if mode == 'hard':
                    m['flip_em'] = bool(em_int)
                else:
                    m['flip_em'] = bool(not em_int)
                m['em_int'] = bool(em_int)
                m['gen_first_line'] = gen_line
                rec['sw'][f'{arm}|{key}'] = m
            records.append(rec)
            if (ci + 1) % 50 == 0:
                print(f'  [{mode} {ci + 1}/{len(pool)}]  {time.time() - t0:.0f}s', flush=True)
        return records
    hard_recs = run_pool(hard_pool, 'hard')
    win_recs = run_pool(win_pool, 'win') if not args.no_win else []
    out_pre = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), f'interv_popqa_{args.model}_{args.window}')
    for mode, recs in (('hard', hard_recs), ('win', win_recs)):
        if args.no_win and mode == 'win':
            continue
        path = f'{out_pre}_{mode}_{key}.json'
        json.dump({'model': args.model, 'dataset': 'PopQA', 'split': 'test', 'window': args.window, 'layers': layers, 'mode': mode, 'key': key, 'n_record': len(recs), 'records': recs}, open(path, 'w'), indent=1, ensure_ascii=False)
        rel = [r for r in recs if r['is_release']]
        rte = [r for r in recs if not r['is_release']]

        def flip(rs, arm):
            return sum((1 for r in rs if r['sw'][f'{arm}|{key}']['flip_em'])) / len(rs) if rs else None
        print(f'[{args.model}@{args.window}/{mode}] release n={len(rel)} flip_em push/grad_ct/wu = {flip(rel, 'push')}/{flip(rel, 'grad_ct')}/{flip(rel, 'wu')}   routing n={len(rte)} flip_em push/grad_ct/wu = {flip(rte, 'push')}/{flip(rte, 'grad_ct')}/{flip(rte, 'wu')}')
        print(f'  Saved: {path}')
    print(f'Total: {time.time() - t0:.0f}s')
if __name__ == '__main__':
    main()
