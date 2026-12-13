import os, json, time, argparse
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from dola_common import DATASETS, SEED, ALPHA_APC, REPETITION_PENALTY, KL_MAX, NO_OP_KL, KEY, ARM, HERE, models, max_new, em_official, load_scan, get_layer_candidates, select_pool
EPS = 1e-12

def forward_capture(model, model_kwargs, layers):
    caps, hooks = ({}, [])
    for l in layers:

        def mk(li):

            def fn(m, i, o):
                hs = o[0] if isinstance(o, tuple) else o
                caps[li] = hs[0, -1, :].detach().clone()
                return o
            return fn
        hooks.append(model.model.layers[l].register_forward_hook(mk(l)))
    try:
        with torch.no_grad():
            out = model(**model_kwargs)
        mature = out.logits[0, -1, :].float()
    finally:
        for h in hooks:
            h.remove()
    return (mature, caps)

def lm_logits(model, h, head='norm'):
    if head == 'raw':
        return model.lm_head(h).float()
    norm = getattr(model.model, 'norm', None)
    hh = norm(h.unsqueeze(0)).squeeze(0) if norm is not None else h
    return model.lm_head(hh).float()

def compute_dola(model, mature, caps, layers, alpha=ALPHA_APC, head='norm'):
    qN = F.softmax(mature, dim=-1)
    log_qN = F.log_softmax(mature, dim=-1)
    log_qN_safe = torch.log(qN.clamp_min(EPS))
    best_jsd, best_layer, best_logits = (-1.0, None, None)
    for l in layers:
        lg = lm_logits(model, caps[l], head)
        qj = F.softmax(lg, dim=-1)
        m = 0.5 * (qN + qj)
        logm = torch.log(m.clamp_min(EPS))
        jsd = 0.5 * ((qN * (log_qN_safe - logm)).sum() + (qj * (torch.log(qj.clamp_min(EPS)) - logm)).sum())
        jsd_v = float(jsd.item())
        if jsd_v > best_jsd:
            best_jsd, best_layer, best_logits = (jsd_v, l, lg)
    log_qM = F.log_softmax(best_logits, dim=-1)
    dola = log_qN - log_qM
    mask = qN >= alpha * qN.max()
    dola = torch.where(mask, dola, torch.full_like(dola, float('-inf')))
    return (dola, best_layer, best_jsd)

def kl_dola_mature(mature, dola):
    p_m = F.softmax(mature, dim=-1)
    p_d = F.softmax(dola, dim=-1)
    kl = (p_d * (torch.log(p_d.clamp_min(EPS)) - torch.log(p_m.clamp_min(EPS)))).sum()
    kl = torch.nan_to_num(kl, posinf=1000000.0, neginf=0.0)
    return (float(kl.item()), bool(torch.isfinite(kl).item()))

def apply_repetition_penalty(logits, prev_ids, penalty=REPETITION_PENALTY):
    if penalty == 1.0 or prev_ids.numel() == 0:
        return logits
    uniq = torch.unique(prev_ids)
    sc = logits[uniq]
    sc = torch.where(sc < 0, sc * penalty, sc / penalty)
    out = logits.clone()
    out[uniq] = sc
    return out

def _mask_eos(logits, eos_ids):
    if not eos_ids:
        return logits
    out = logits.clone()
    for e in eos_ids:
        e = int(e)
        if 0 <= e < out.shape[-1]:
            out[e] = float('-inf')
    return out

def greedy_from_first(model, enc_ids, max_new_, first_tok, dev, min_new_tokens=6, eos_ids=None):
    ids = enc_ids.clone()
    gen = [int(first_tok)]
    ids = torch.cat([ids, torch.tensor([[int(first_tok)]], device=dev)], dim=1)
    for _ in range(max_new_ - 1):
        with torch.no_grad():
            lg = model(input_ids=ids).logits[0, -1, :]
        forced = bool(eos_ids) and len(gen) < min_new_tokens
        if forced:
            lg = _mask_eos(lg, eos_ids)
        nxt = int(lg.argmax().item())
        gen.append(nxt)
        ids = torch.cat([ids, torch.tensor([[nxt]], device=dev)], dim=1)
        if eos_ids and (not forced) and (nxt in eos_ids):
            break
    return gen

def multi_step_decode(model, enc_ids, max_new_, layers, dev, alpha=ALPHA_APC, penalty=REPETITION_PENALTY, head='norm', min_new_tokens=6, eos_ids=None):
    ids = enc_ids.clone()
    gen, step0, layers_hist = ([], None, [])
    gen_ids = enc_ids.new_empty((1, 0))
    for step in range(max_new_):
        mature, caps = forward_capture(model, {'input_ids': ids}, layers)
        dola, layer_l, jsd_v = compute_dola(model, mature, caps, layers, alpha, head)
        kl, kl_valid = kl_dola_mature(mature, dola)
        layers_hist.append(int(layer_l))
        dola_p = apply_repetition_penalty(dola, gen_ids[0], penalty)
        forced = bool(eos_ids) and len(gen) < min_new_tokens
        if forced:
            dola_p = _mask_eos(dola_p, eos_ids)
        nxt = int(dola_p.argmax().item())
        if step == 0:
            step0 = {'layer': layer_l, 'jsd': jsd_v, 'kl': kl, 'kl_valid': kl_valid, 'argmax': nxt, 'argmax_premask': int(dola.argmax().item()), 'mature_argmax': int(mature.argmax().item()), 'mature': mature, 'dola': dola}
        gen.append(nxt)
        gen_ids = torch.cat([gen_ids, torch.tensor([[nxt]], device=dev)], dim=1)
        ids = torch.cat([ids, torch.tensor([[nxt]], device=dev)], dim=1)
        if eos_ids and (not forced) and (nxt in eos_ids):
            break
    return (gen, step0, layers_hist)

def run_dry(args):
    ds = args.dataset
    dev = f'cuda:{args.gpu}'
    tok, model, rec0, layers, J, nl = _load(args, dev)
    enc = tok(rec0['prompt'], return_tensors='pt', add_special_tokens=True).to(dev)
    ct = rec0['ct_id_first']
    mature, caps = forward_capture(model, enc, layers)
    dola, layer_l, jsd_v = compute_dola(model, mature, caps, layers, head=args.head)
    kl, klv = kl_dola_mature(mature, dola)
    am_mature = int(mature.argmax().item())
    am_dola = int(dola.argmax().item())
    print('=' * 100)
    print(f'DoLA dry-run  ds={ds} model={args.model} sel={args.sel} bucket={args.bucket} NL={nl} J={J} layers_used={layers} alpha={ALPHA_APC} head={args.head}')
    print('=' * 100)
    print(f'  case_id      = {rec0['case_id']}')
    print(f'  ct_id/str    = {ct} / {rec0['ct_str']!r}')
    print(f'  mature argmax= {am_mature} ({tok.decode([am_mature])!r})   dola argmax = {am_dola} ({tok.decode([am_dola])!r})')
    LN2 = float(np.log(2.0))
    qN = F.softmax(mature, dim=-1)
    log_qN = F.log_softmax(mature, dim=-1)
    print(f'  --- per-layer JSD(q_N‖q_j)  (ln2={LN2:.4f}, 饱和阈 0.99·ln2={0.99 * LN2:.4f}) ---')
    for l in layers:
        lg = lm_logits(model, caps[l], args.head)
        qj = F.softmax(lg, dim=-1)
        m = 0.5 * (qN + qj)
        logm = torch.log(m.clamp_min(EPS))
        jsd = 0.5 * ((qN * (torch.log(qN.clamp_min(EPS)) - logm)).sum() + (qj * (torch.log(qj.clamp_min(EPS)) - logm)).sum())
        t1 = int(lg.argmax().item())
        print(f'    layer {l:3d}  JSD={float(jsd.item()):.4f}  top1={tok.decode([t1])!r}')
    print(f'  selected layer M = {layer_l}   JSD(q_N||q_M) = {jsd_v:.4f}')
    print(f'  dola argmax == ct ? {am_dola == ct}   mature argmax == ct ? {am_mature == ct}')
    print(f'  kl(dola||mature) = {kl:.4f} (valid={klv})   no_op(kl<{NO_OP_KL}) = {kl < NO_OP_KL}')
    print(f'  V_head size = {int((F.softmax(mature, -1) >= ALPHA_APC * F.softmax(mature, -1).max()).sum())}')
    return 0

def _load(args, dev):
    ds = args.dataset
    MODELS = models(ds)
    if args.model not in MODELS:
        raise SystemExit(f'--model 必须属于 {ds}: {list(MODELS)}')
    scan = load_scan(ds, args.model)
    pool = select_pool(ds, scan['records'], args.pool)
    rec0 = pool[0]
    tok = AutoTokenizer.from_pretrained(MODELS[args.model])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODELS[args.model], torch_dtype=torch.float16, device_map={'': dev})
    model.eval()
    nl = int(model.config.num_hidden_layers)
    J = get_layer_candidates(ds, args.model, nl=nl, bucket=args.bucket)
    if args.sel == 'static':
        sl = args.static_layer if args.static_layer is not None else J[len(J) // 2]
        layers = [int(sl)]
    else:
        layers = J
    return (tok, model, rec0, layers, J, nl)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='cf', choices=list(DATASETS))
    ap.add_argument('--model', default=None)
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--mode', default='single_step', choices=['single_step', 'multi_step'])
    ap.add_argument('--sel', default='dynamic', choices=['dynamic', 'static'], help='选层：dynamic=每步 argmax JSD（论文默认）；static=固定层（论文 DoLa-static 对照）')
    ap.add_argument('--bucket', default='high', help='论文层桶：high（默认，短答案事实/TruthfulQA 式）| low | 整数桶索引')
    ap.add_argument('--static-layer', type=int, default=None, help='--sel static 时的固定 premature 层（默认取 J 中位；论文用验证集搜层）')
    ap.add_argument('--head', default='norm', choices=['norm', 'raw'], help='φ 定义：norm=norm∘lm_head（默认，论文 language head）；raw=DESIGN 伪代码无 norm')
    ap.add_argument('--penalty', type=float, default=REPETITION_PENALTY, help='重复惩罚 θ（仅 multi_step 生效；默认 %(default)s=论文值）。B1 对照：--penalty 1.0 关闭惩罚，分离「每步对比」与「惩罚」两变量')
    ap.add_argument('--min-new-tokens', type=int, default=6, help='强制最小生成 token 数（此前屏蔽 EOS）；论文 force-N-tokens 的短答版，默认 6')
    ap.add_argument('--pool', default='hard', choices=['hard', 'win'])
    ap.add_argument('--max', type=int, default=0, help='smoke：只处理前 N 条')
    ap.add_argument('--out', default=None, help='输出前缀（smoke 用 /tmp/... 防覆盖全量）')
    ap.add_argument('--dry-run', action='store_true', help='处理 1 条并打印选层/JSD/argmax（需模型）')
    args = ap.parse_args()
    if args.model is None:
        ap.error('--model 必填')
    if args.dry_run:
        return run_dry(args)
    ds = args.dataset
    dev = f'cuda:{args.gpu}'
    t0 = time.time()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    tok, model, _, layers, J, nl = _load(args, dev)
    MAX_NEW = max_new(ds)
    em_fn = em_official(ds)
    eos_ids = set()
    for _src in (getattr(model, 'generation_config', None), getattr(model, 'config', None), tok):
        _e = getattr(_src, 'eos_token_id', None) if _src is not None else None
        if _e is not None:
            eos_ids |= set(_e if isinstance(_e, (list, tuple)) else [_e])
    if getattr(tok, 'eos_token_id', None) is not None:
        eos_ids.add(tok.eos_token_id)
    scan = load_scan(ds, args.model)
    pool = select_pool(ds, scan['records'], args.pool)
    if args.max:
        pool = pool[:args.max]
    print('=' * 100)
    print(f'DoLA intervene  ds={ds} ({DATASETS[ds]['name']})  model={args.model}  mode={args.mode}  pool={args.pool}  head={args.head}  sel={args.sel}  bucket={args.bucket}  NL={nl}  J={J}  layers_used={layers}  alpha={ALPHA_APC}  theta={REPETITION_PENALTY}  min_new_tokens={args.min_new_tokens}  eos_ids={sorted(eos_ids)}  KL_MAX={KL_MAX}  n={len(pool)}')
    print('=' * 100)
    records = []
    for ci, rec0 in enumerate(pool):
        enc = tok(rec0['prompt'], return_tensors='pt', add_special_tokens=True).to(dev)
        ct = rec0['ct_id_first']
        if args.mode == 'single_step':
            mature, caps = forward_capture(model, enc, layers)
            dola, layer_l, jsd_v = compute_dola(model, mature, caps, layers, head=args.head)
            kl, kl_valid = kl_dola_mature(mature, dola)
            dola_sel = _mask_eos(dola, eos_ids) if eos_ids and args.min_new_tokens > 0 else dola
            am = int(dola_sel.argmax().item())
            gen = greedy_from_first(model, enc['input_ids'], MAX_NEW, am, dev, args.min_new_tokens, eos_ids)
            layers_hist = [int(layer_l)]
        else:
            gen, step0, layers_hist = multi_step_decode(model, enc['input_ids'], MAX_NEW, layers, dev, head=args.head, penalty=args.penalty, min_new_tokens=args.min_new_tokens, eos_ids=eos_ids)
            mature = step0['mature']
            dola = step0['dola']
            layer_l, jsd_v, kl, kl_valid = (step0['layer'], step0['jsd'], step0['kl'], step0['kl_valid'])
            am = step0['argmax']
        ft = int(mature.argmax().item())
        m_base = float((mature[ct] - mature[ft]).item())
        if bool(torch.isfinite(dola[ct]).item()) and bool(torch.isfinite(dola[ft]).item()):
            m_new = float((dola[ct] - dola[ft]).item())
        else:
            m_new = None
        gen_line = tok.decode(gen, skip_special_tokens=True).split('\n')[0]
        em_int = bool(em_fn(gen_line, rec0['ref']))
        no_op = bool(kl < NO_OP_KL)
        gen_n_tokens = len(gen)
        _eos_pos = next((i for i, t in enumerate(gen) if t in eos_ids), -1)
        gen_hit_eos = _eos_pos >= 0
        gen_first_eos_pos = _eos_pos
        sw = {'flip_argmax': bool(am == ct), 'flip_em': bool(em_int), 'm_new': m_new, 'margin_shift': None if m_new is None else float(m_new - m_base), 'kl': kl, 'kl_valid': kl_valid, 's': None, 's_extreme': False, 'degenerate': False, 'dir_unavailable': False, 'no_op': no_op, 'gen_first_line': gen_line, 'gen_full': tok.decode(gen, skip_special_tokens=True), 'gen_n_tokens': gen_n_tokens, 'gen_hit_eos': bool(gen_hit_eos), 'gen_first_eos_pos': int(gen_first_eos_pos), 'em_int': bool(em_int), 'dola_layer': layer_l, 'dola_jsd': jsd_v, 'mature_argmax': ft, 'dola_argmax': am, 'ct_in_Vhead': bool(torch.isfinite(dola[ct]).item()), 'ft_in_Vhead': bool(torch.isfinite(dola[ft]).item())}
        records.append({'case_id': rec0['case_id'], 'ct_str': rec0['ct_str'], 'ft_str': rec0.get('ft_str'), 'ref': rec0['ref'], 'is_release': bool(rec0['is_release']), 'ct_rank_base': rec0['ct_rank_base'], 'm_base': m_base, 'm_new': m_new, 'dola_layer': layer_l, 'dola_jsd': jsd_v, 'dola_kl': kl, 'dola_layers_hist': layers_hist, 'no_op': no_op, 'sw': {f'{ARM}|{KEY}': sw}})
        if (ci + 1) % 20 == 0:
            print(f'  [{ci + 1}/{len(pool)}]  {time.time() - t0:.0f}s  layer~{np.median([r['dola_layer'] for r in records]):.0f}  no_op={sum((1 for r in records if r['no_op']))}', flush=True)
    head_tag = '' if args.head == 'norm' else f'_{args.head}'
    sel_tag = f'b{args.bucket}' if args.sel == 'dynamic' else f'b{args.bucket}s{int(args.static_layer if args.static_layer is not None else layers[0])}'
    pen_tag = '' if abs(args.penalty - REPETITION_PENALTY) < 1e-09 else f'_p{args.penalty:g}'
    pool_tag = '' if args.pool == 'hard' else f'_{args.pool}'
    out_pre = args.out or os.path.join(HERE, f'dola_{ds}_{args.model}_{sel_tag}{pool_tag}_{args.mode}{pen_tag}{head_tag}')
    path = out_pre if out_pre.endswith('.json') else out_pre + '.json'
    _LN2 = float(np.log(2.0))
    jsd_all = [r['dola_jsd'] for r in records if r.get('dola_jsd') is not None]
    jsd_stats = {'median': float(np.median(jsd_all)) if jsd_all else None, 'mean': float(np.mean(jsd_all)) if jsd_all else None, 'ln2': _LN2, 'frac_saturated': sum((1 for v in jsd_all if v >= 0.99 * _LN2)) / len(jsd_all) if jsd_all else None, 'n': len(jsd_all)}
    json.dump({'dataset': DATASETS[ds]['name'], 'dataset_key': ds, 'model': args.model, 'method': 'DoLA', 'mode': args.mode, 'sel': args.sel, 'bucket': args.bucket, 'static_layer': None if args.sel == 'dynamic' else layers[0], 'NL': nl, 'J': J, 'layers': layers, 'n_cand': len(J), 'tag': sel_tag, 'alpha': ALPHA_APC, 'repetition_penalty': args.penalty, 'head': args.head, 'min_new_tokens': args.min_new_tokens, 'eos_ids': sorted(eos_ids), 'split': 'dev', 'pool': args.pool, 'key': KEY, 'n_hard': len(records), 'jsd_stats': jsd_stats, 'records': records}, open(path, 'w'), indent=1, ensure_ascii=False)
    n_rel = sum((1 for r in records if r['is_release']))
    n_flip = sum((1 for r in records if r['sw'][f'{ARM}|{KEY}']['flip_em']))
    print(f'[{ds}/{args.model}@{args.mode}] sel={args.sel} bucket={args.bucket} J={J} layers={layers} n={len(records)} release n={n_rel} flip_em_total={n_flip}/{len(records)}  no_op={sum((1 for r in records if r['no_op']))}  KL>10={sum((1 for r in records if r['dola_kl'] == r['dola_kl'] and r['dola_kl'] > KL_MAX))}  layer_med={int(np.median([r['dola_layer'] for r in records]))}  jsd_med={jsd_stats['median']:.3f} sat={jsd_stats['frac_saturated']:.3f}')
    print(f'  Saved: {path}')
    print(f'Total: {time.time() - t0:.0f}s')
    return 0
if __name__ == '__main__':
    raise SystemExit(main() or 0)
