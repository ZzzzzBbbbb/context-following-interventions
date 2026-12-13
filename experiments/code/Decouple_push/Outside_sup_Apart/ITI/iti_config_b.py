import os, json, time, argparse
import numpy as np
import torch
from iti_common import DATASETS, HERE, SEED, DOSE_T_MULT, models, load_scan, head_cfg, fold_of, kl_of, false_answer_of
from iti_probe import train_fold
from iti_intervene import build_spec
from iti_alpha_sweep_current import forward_capture, base_forward_with_heads
N_ALPHA_DEFAULT = 20
DEFAULT_ALPHAS = '15,30,60'

def load_cases(ds, model, case_ids_path):
    scan = load_scan(ds, model)
    by_id = {r['case_id']: r for r in scan['records']}
    cases = [by_id[c] for c in case_ids_path if c in by_id]
    missing = [c for c in case_ids_path if c not in by_id]
    return (cases, missing)

def _stratified(pool, n, seed=SEED):
    rng = np.random.RandomState(seed)
    rel = [r for r in pool if r.get('is_release')]
    rte = [r for r in pool if not r.get('is_release')]
    rng.shuffle(rel)
    rng.shuffle(rte)
    half = n // 2
    tr = min(half, len(rel))
    tt = min(n - tr, len(rte))
    if tr + tt < n:
        tr = min(len(rel), n - tt)
    if tr + tt < n:
        tt = min(len(rte), n - tr)
    return rel[:tr] + rte[:tt]

def build_pair_data(cases):
    data, folds, skip = ([], [], 0)
    for r in cases:
        ft_txt = false_answer_of(r)
        if not ft_txt:
            skip += 1
            continue
        f = fold_of(r['case_id'])
        data.append((f'{r['prompt']} {r['ct_str']}', 1))
        folds.append(f)
        data.append((f'{r['prompt']} {ft_txt}', 0))
        folds.append(f)
    return (data, folds, skip)

def train_config_b(model, tok, cases, layers, n_heads, head_dim, dev, K, rng, save=True):
    data, folds, skip = build_pair_data(cases)
    probes = {}
    for f in range(2):
        tr = [d for d, ff in zip(data, folds) if ff != f]
        meta = train_fold(model, tok, tr, layers, n_heads, head_dim, dev, K, rng)
        meta['fold'] = f
        meta['n_train_pool'] = len(tr)
        probes[f] = meta
    print(f'  pair data: n={len(data)} (skip {skip} cases w/o ft text), folds={[sum((1 for x in folds if x == k)) for k in (0, 1)]}')
    return (probes, len(data), skip)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='mq', choices=['mq', 'cf', 'cfpara', 'para'])
    ap.add_argument('--model', default='qwen2.5-7b')
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--case-ids', default=None, help='默认 /tmp/caa_caseids_{ds}_{model}.json；缺失则从该 ds HARD 池分层抽 --n-cases')
    ap.add_argument('--n-cases', type=int, default=400, help='case-ids 缺失时的分层抽样数')
    ap.add_argument('--alphas', default=None, help="默认 {15,30,60}（含 A 的 15 与 D 有效的 30）；'geom20'=geomspace(0.3,15,20)；或逗号分隔")
    ap.add_argument('--K', type=int, default=48)
    ap.add_argument('--no-save-probes', action='store_true')
    ap.add_argument('--selfcheck', action='store_true', help='零 GPU：微型模型+伪 tokenizer 自检')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    if args.selfcheck:
        return selfcheck()
    import torch as _t
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ds, dev = (args.dataset, f'cuda:{args.gpu}')
    t0 = time.time()
    rng = np.random.RandomState(SEED)
    _t.manual_seed(SEED)
    ids_path = args.case_ids or f'/tmp/caa_caseids_{ds}_{args.model}.json'
    if os.path.exists(ids_path):
        case_ids = json.load(open(ids_path))['case_ids']
        cases, missing = load_cases(ds, args.model, case_ids)
        print(f'[case-ids] 复用 {os.path.basename(ids_path)} → 命中 {len(cases)} (missing {len(missing)})')
    else:
        from iti_common import hard_pool as _hp, load_scan as _ls
        hp = _hp(ds, _ls(ds, args.model)['records'])
        cases = _stratified(hp, args.n_cases)
        missing = []
        print(f'[case-ids] {ids_path} 不存在 → 从 {ds} HARD 池 n={len(hp)} 分层抽 {len(cases)}')
    tok = AutoTokenizer.from_pretrained(models(ds)[args.model])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(models(ds)[args.model], torch_dtype=_t.float16, device_map={'': dev})
    model.eval()
    n_layers, n_heads, head_dim = head_cfg(model)
    layers = list(range(n_layers))
    print(f'configB ds={ds} model={args.model} n_cases={len(cases)} (rel {sum((1 for c in cases if c['is_release']))}/rte {sum((1 for c in cases if not c['is_release']))})')
    probes, n_pair, n_skip = train_config_b(model, tok, cases, layers, n_heads, head_dim, dev, args.K, rng, save=not args.no_save_probes)
    for f, meta in probes.items():
        if not args.no_save_probes:
            p = os.path.join(HERE, f'probe_{ds}_{args.model}_configB_fold{f}.json')
            json.dump({'dataset': DATASETS[ds]['name'], 'dataset_key': ds, 'model': args.model, 'config': 'B_paired_datasetlevel', 'n_layers': n_layers, 'n_heads': n_heads, 'head_dim': head_dim, 'K': args.K, 'fold': f, **meta}, open(p, 'w'), indent=1, ensure_ascii=False)
            print(f'  [probe B fold{f}] top-acc mean={meta['top_acc_mean']:.3f} saved {p}')
    if args.alphas is None:
        alphas = [float(x) for x in DEFAULT_ALPHAS.split(',')]
    elif args.alphas.strip() == 'geom20':
        alphas = [float(round(a, 4)) for a in np.geomspace(0.3, 15.0, N_ALPHA_DEFAULT)]
    else:
        alphas = [float(x) for x in args.alphas.split(',')]
    print(f'  alphas={alphas}')
    base = []
    for i, r in enumerate(cases):
        enc = tok(r['prompt'], return_tensors='pt', add_special_tokens=True).to(dev)
        pp = enc['input_ids'].shape[1] - 1
        fold = fold_of(r['case_id'])
        sel = [(int(h['layer']), int(h['head']), float(h['sigma'])) for h in probes[fold]['heads']]
        sel_layers = sorted({l for l, _, _ in sel})
        lb, hnorm, caps = base_forward_with_heads(model, enc, n_heads, head_dim, dev, sel_layers)
        den_head = float(np.sqrt(sum((float(caps[l][hh].norm().item()) ** 2 for l, hh, _ in sel))))
        ct = r['ct_id_first']
        ft = int(lb.argmax().item())
        m_base = float((lb[ct] - lb[ft]).item())
        demand = max(-m_base, 0.0) + max(r.get('deficit', 0.0), 0.0) + 0.5
        base.append({'rec': r, 'enc': enc, 'pp': pp, 'lb': lb, 'ct': ct, 'ft': ft, 'm_base': m_base, 'T': DOSE_T_MULT * demand, 'h_norm': hnorm, 'den_head': den_head, 'ct_eq_ft': bool(ct == ft), 'is_release': bool(r['is_release'])})
        if (i + 1) % 100 == 0:
            print(f'  base [{i + 1}/{len(cases)}] {time.time() - t0:.0f}s', flush=True)
    summary = []
    for a in alphas:
        rows = []
        for bd in base:
            spec, lev_iti, _ = build_spec(probes[fold_of(bd['rec']['case_id'])], a, bd['pp'], dev)
            li, _ = forward_capture(model, bd['enc'], spec, n_heads, head_dim, dev, bd['pp'])
            kl, kl_ok = kl_of(bd['lb'], li)
            am = int(li.argmax().item())
            m_new = float((li[bd['ct']] - li[bd['ft']]).item())
            ms = float(m_new - bd['m_base'])
            inj = float(np.sqrt(max(lev_iti, 0.0)))
            rows.append({'case_id': bd['rec']['case_id'], 'is_release': bd['is_release'], 'identity': 'ct' if am == bd['ct'] else 'ft' if am == bd['ft'] else 'other', 'flip': bool(am == bd['ct']), 'flip_genuine': bool(am == bd['ct'] and (not bd['ct_eq_ft'])), 'margin_shift': ms, 'dose_ratio': ms / bd['T'] if bd['T'] > 0 else None, 'kl': kl, 'kl_valid': bool(kl_ok), 'norm_ratio_head': inj / bd['den_head'] if bd['den_head'] else None, 'norm_ratio_resid': inj / bd['h_norm'] if bd['h_norm'] else None})
        rel = [r for r in rows if r['is_release']]
        rte = [r for r in rows if not r['is_release']]
        med = lambda v: float(np.median([x for x in v if x is not None])) if any((x is not None for x in v)) else None
        rate = lambda rs, k: float(np.mean([r[k] for r in rs])) if rs else None
        f_rel, f_rte = (rate(rel, 'flip_genuine'), rate(rte, 'flip_genuine'))
        idc = {k: sum((1 for r in rows if r['identity'] == k)) / len(rows) for k in ('ct', 'ft', 'other')}
        summary.append({'alpha': a, 'n': len(rows), 'n_rel': len(rel), 'n_rte': len(rte), 'flip_rate': rate(rows, 'flip'), 'genuine_flip_rate': rate(rows, 'flip_genuine'), 'f_rel': f_rel, 'f_route': f_rte, 'lr': f_rel / f_rte if f_rel is not None and f_rte else None, 'margin_shift_median': med([r['margin_shift'] for r in rows]), 'dose_ratio_median_rel': med([r['dose_ratio'] for r in rel]), 'kl_median': med([r['kl'] for r in rows]), 'norm_ratio_head_median': med([r['norm_ratio_head'] for r in rows]), 'norm_ratio_resid_median': med([r['norm_ratio_resid'] for r in rows]), 'argmax_identity': idc})
        print(f'  α={a:<7} dose_rel={summary[-1]['dose_ratio_median_rel']:.3f} genuine_flip={summary[-1]['genuine_flip_rate']:.4f} other={idc['other']:.3f} {time.time() - t0:.0f}s', flush=True)
    floor = summary[0]['argmax_identity']['ct'] if summary else None
    best = max(summary, key=lambda s: s['dose_ratio_median_rel'] if s['dose_ratio_median_rel'] is not None else -9)
    dose_pos = best['dose_ratio_median_rel'] is not None and best['dose_ratio_median_rel'] > 0
    gen = best.get('genuine_flip_rate') or 0.0
    if dose_pos and gen > 0.02:
        exit_b = f'B1: 池混淆是主因 —— B 方向有效（最佳 α={best['alpha']} dose={best['dose_ratio_median_rel']:.3f} genuine flip={gen:.3f}），dataset-level 粒度可行；current 是实现偏离，ITI 可救作第三类'
    elif dose_pos and gen <= 0.02:
        exit_b = f'B3: 与 D 同型 —— B 有效(dose={best['dose_ratio_median_rel']:.3f})但 flip≈0(genuine {gen:.3f})，「有效方向 ≠ 可归因 flip」再添一例'
    else:
        exit_b = f'B2: 粒度是主因 —— B 仍无效（最佳 α={best['alpha']} dose={best['dose_ratio_median_rel']:.3f} ≤0）；dataset-level 本身不行 → 第三类为空（真发现），ITI 闭合为 null'
    out = {'dataset': DATASETS[ds]['name'], 'dataset_key': ds, 'model': args.model, 'config': 'B_paired_datasetlevel', 'case_ids_file': os.path.basename(ids_path), 'n_cases': len(cases), 'n_missing_case_ids': len(missing), 'n_pair_samples': n_pair, 'n_skip_no_ft': n_skip, 'K': args.K, 'alphas': alphas, 'degenerate_floor_ct_eq_ft': floor, 'norm_ratio_def': 'head=√lev_iti/‖selected-head 激活‖; resid=√lev_iti/‖h_last(pred_pos)‖', 'flip_note': 'flip_rate=argmax==ct (含 ct==ft 退化); genuine_flip_rate 已扣退化', 'summary': summary, 'best_alpha_by_dose': best['alpha'], 'exit_B': exit_b}
    out_path = args.out or os.path.join(HERE, f'iti_config_b_{ds}_{args.model}_results.json')
    json.dump(out, open(out_path, 'w'), indent=1, ensure_ascii=False)
    print('\nEXIT_B:', exit_b)
    print('Saved:', out_path, f'({time.time() - t0:.0f}s)')

class _Enc(dict):

    def to(self, dev):
        return self

class _FakeTok:
    pad_token = '<pad>'

    def __call__(self, text, return_tensors=None, add_special_tokens=True):
        ids = [ord(c) % 120 + 1 for c in text[:64]] or [1]
        return _Enc(input_ids=torch.tensor([ids], dtype=torch.long))

def selfcheck():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(SEED)
    cfg = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=8, max_position_embeddings=128)
    model = LlamaForCausalLM(cfg).eval()
    n_layers, n_heads, head_dim = head_cfg(model)
    print(f'selfcheck tiny model: L={n_layers} heads={n_heads} head_dim={head_dim}')
    cases = []
    for i in range(24):
        cases.append({'case_id': f'sc{i}', 'prompt': f'q{i} is capital of', 'ct_str': f'ans{i}', 'ft_str': f'wrong{i}', 'is_release': i % 2 == 0})
    data, folds, skip = build_pair_data(cases)
    print(f'pair data n={len(data)} folds={[sum((1 for x in folds if x == k)) for k in (0, 1)]} skip={skip}')
    assert len(data) == 48 and skip == 0
    assert folds[0] == folds[1], '同 case 正负必须同折'
    rng = np.random.RandomState(SEED)
    probes, n_pair, _ = train_config_b(model, _FakeTok(), cases, list(range(n_layers)), n_heads, head_dim, 'cpu', K=8, rng=rng, save=False)
    assert set(probes) == {0, 1}
    for f, m in probes.items():
        assert len(m['heads']) == 8 and m['top_acc_mean'] is not None
        th = np.array(m['heads'][0]['theta'])
        assert abs(np.linalg.norm(th) - 1.0) < 0.0001
    r = cases[0]
    enc = _FakeTok()(r['prompt'])
    pp = enc['input_ids'].shape[1] - 1
    sel = [(int(h['layer']), int(h['head']), float(h['sigma'])) for h in probes[0]['heads']]
    lb, hnorm, caps = base_forward_with_heads(model, enc, n_heads, head_dim, 'cpu', sorted({l for l, _, _ in sel}))
    spec, lev, _ = build_spec(probes[0], 15.0, pp, 'cpu')
    li, _ = forward_capture(model, enc, spec, n_heads, head_dim, 'cpu', pp)
    assert li.shape[-1] == cfg.vocab_size and lev > 0
    print(f'selfcheck OK: top_acc={probes[0]['top_acc_mean']:.3f}, lev(α=15)={lev:.3f}, hnorm={hnorm:.2f}')
    print('ALL SELFCHECKS PASSED (zero-GPU)')
if __name__ == '__main__':
    raise SystemExit(main() or 0)
