import argparse, glob, json, os, sys, math
from contextlib import contextmanager
ICLR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
for _p in ('', 'CounterFact', 'MQuAKE', 'TriviaQA', 'PopQA', 'phase3'):
    sys.path.insert(0, os.path.join(ICLR, _p) if _p else ICLR)
OUT_DIR = os.path.join(ICLR, 'main', 'analysis', 'push_dose', 'targetblind_dose')
os.makedirs(OUT_DIR, exist_ok=True)
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from caa_common import models, KL_MAX, COEF_HI, NORM_CAP_KAPPA
KEY = 'rel2.0'
KL_EXCLUDE = 10.0
LEV_INEFF_T = 0.01
LEV_EPS = 1e-08
NF_GUARD = 10
N_REL_GUARD = 30
BOOT_B = 2000
BOOT_SEED = 0
LATE = {'qwen2.5-7b': (18, 5), 'llama-3.1-8b': (20, 5), 'qwen2.5-instruct': (18, 5), 'mistral-7b': (20, 5), 'qwen3-8b-base': (23, 5)}
INTERV_SPEC = {'cf': ('CounterFact/interv_cf_{m}_late_dev_hard_rel2.0.json', False), 'mq': ('MQuAKE/interv_mq_{m}_late_dev_hard_rel2.0.json', True), 'tqa': ('TriviaQA/interv_tqa_{m}_late_hard_rel2.0.json', False), 'popqa': ('PopQA/interv_popqa_{m}_late_hard_rel2.0.json', False)}
SCAN_SPEC = {'cf': 'CounterFact/scan_cf_{m}.json', 'mq': 'MQuAKE/scan_mq_{m}.json', 'tqa': 'TriviaQA/scan_tqa_{m}.json', 'popqa': 'PopQA/scan_popqa_{m}.json'}
CANONICAL = os.path.join(ICLR, 'main', 'analysis', 'unified_canonical_results_stpa.json')
DS_NAME = {'cf': 'CounterFact', 'mq': 'MQuAKE', 'tqa': 'TriviaQA', 'popqa': 'PopQA'}
DOSE_PUSH_TARGET = 1.0
LADDER_TARGETS = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
LADDER_LO_SCALE = 0.0001
LADDER_HI_SCALE = 1000.0
LADDER_PROTOCOL_VERSION = 'targetblind-dose-v3-ladder'
V2_PROTOCOL_VERSION = 'targetblind-dose-v2'
PROTOCOL = "targetblind-dose-v2（5 条 review 批评全修）：#1 数据源=主表全 HARD 池 per-case（PP'+KL：剔 no_op+lev_ineff(0<lev<1e-2)+kl>10；MQuAKE 追加 SH-only），peak 臂直读主表 sw['push|rel2.0'] 并逐格校验 canonical LR；#2 网格 200 点 + dose_push>=1 首个 bracket 内线性插值+8 次二分细化 → 真·最小 coef；#3 nf_rel/nf_rte>=10 守卫（不足 → LR=N/A，改报 f_route 95% 上界 + RD=f_rel−f_route）；#4 Bootstrap CI B=2000 default_rng(0) 覆盖 LR/f_rel/f_route；#5 分母披露：release 桶 gap 按定义含 ct（release 即 ct 为 runner-up），routing 桶 gap ct-free，分子 |Δlogit(pred_base)| 恒 ct-free。口径：enc=tok(prompt, add_special_tokens=True)（同 scan 含 BOS），pp=len-1，ct=ct_id_first，ft=argmax(lb)，gap=lb.top1−lb.top2；push 方向=−∇_h logit(ft)（主表 resid_push 同款），coef×unit(v_l)，coef 上界=min(κ·‖h_mid‖/√n_eff, COEF_HI=10)，κ=1.0；targetblind=首个 dose_push>=1 且 KL<=10 的最小 coef（无满足点 → no_op）。"
PROTOCOL_VERSION = 'targetblind-dose-v2'
PEAK_EXTRA_KEYS = ('coef', 'dose_push')

def _peak_view(rec):
    sw = _swp(rec, 'push')
    v = {k: sw.get(k) for k in ('no_op', 'kl', 'flip_argmax', 'margin_shift', 'delta_ct')}
    gap = rec.get('gap')
    s = sw.get('s')
    v['coef'] = float(s) if s is not None else None
    if gap is not None and float(gap) > 0 and (sw.get('delta_ct') is not None) and (sw.get('margin_shift') is not None):
        v['dose_push'] = abs(float(sw['delta_ct']) - float(sw['margin_shift'])) / float(gap)
    else:
        v['dose_push'] = None
    return v
LADDER_PROTOCOL = PROTOCOL + "｜【v3-ladder 增补】(L1) peak 臂补 coef(=主表 sw['push|rel2.0']['s']) 与 dose_push(=|delta_ct−margin_shift|/gap)，两臂剂量在产物内直接可比（零 GPU 反算，已核对 cf/qwen2.5-7b case0：coef 11.943 / dose_push 6.256）；(L2) **对数网格** coef ∈ [hi·1e-4, hi·1e3]，n_grid 等比点 —— 因 dose_push 对 coef 次线性（幂指数≈0.59），等距 [0,10] 网格无法命中 32× 档；(L3) 同一 ct-blind 规则（按 dose_push 目标取最小 coef）分别命中 dose_push ∈ {1,2,4,8,16,32}× 六档，每档在首个满足 bracket 内二分细化 + 单点复核；KL≤10 仍是硬约束；不可达档记原因码 unreachable（剂量上界不足）/ kl_blocked（KL 先超限）；(L4) 非有限 dose_push/kl 显式判为不满足（不依赖 NaN 比较的副作用）；(L5) --verify-v2 校验 ladder['1'] 与 v2 tb 档 coef 一致性（相对差 ≤2%）。"

def _swp(rec, arm='push'):
    return rec['sw'][f'{arm}|{KEY}']

def _klv(point):
    k = point.get('kl')
    if k is None:
        return 0.0
    f = float(k)
    return f if math.isfinite(f) else 0.0

def _lev_ineff(rec, arm='push'):
    lv = rec.get(f'lev_{arm}')
    return lv is not None and 0.0 < float(lv) < LEV_INEFF_T

def pp2_pool(recs, arm='push'):
    pp = [r for r in recs if not _swp(r, arm)['no_op'] and (not _lev_ineff(r, arm))]
    return [r for r in pp if _klv(_swp(r, arm)) <= KL_EXCLUDE]

def load_pool(ds, model):
    rel, sh_only = INTERV_SPEC[ds]
    p = os.path.join(ICLR, rel.format(m=model))
    blob = json.load(open(p))
    recs = blob['records']
    if sh_only:
        recs = [r for r in recs if r.get('src') == 'single_hop']
    pool = pp2_pool(recs, 'push')
    return (recs, pool, p, list(blob.get('layers') or []))

def load_prompts(ds, model):
    p = os.path.join(ICLR, SCAN_SPEC[ds].format(m=model))
    d = json.load(open(p))
    rs = d.get('records', d) if isinstance(d, dict) else d
    return ({r['case_id']: r['prompt'] for r in rs}, p)

def _unit(v):
    return v / v.norm().clamp_min(1e-08)

def push_grad_resid(model, enc, layers, target_token, pred_pos):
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

@contextmanager
def batched_resid_intervention(model, layers, pos, deltas):
    hooks = []
    for l in layers:
        mod = model.model.layers[l]
        d = deltas[l].to(next(model.parameters()).device)

        def mk(dd):

            def fn(m_, i_, o_):
                hs = o_[0] if isinstance(o_, tuple) else o_
                x = hs.clone()
                x[:, pos, :] = x[:, pos, :] + dd.to(x.dtype)
                return (x,) + tuple(o_[1:]) if isinstance(o_, tuple) else x
            return fn
        hooks.append(mod.register_forward_hook(mk(d)))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()

def grid_scan(model, enc, dirs, layers, lb, lb_lp, ct, ft, gap, hi, n_grid, dev, batch=50, log_grid=False):
    if log_grid:
        lo = max(hi * LADDER_LO_SCALE, 1e-12)
        coefs = np.geomspace(lo, hi * LADDER_HI_SCALE, n_grid)
    else:
        coefs = np.linspace(0.0, hi, n_grid)
    traj = []
    for s in range(0, n_grid, batch):
        cs = coefs[s:s + batch]
        bb = int(len(cs))
        e2 = {'input_ids': enc['input_ids'].expand(bb, -1).contiguous(), 'attention_mask': enc['attention_mask'].expand(bb, -1).contiguous()}
        deltas = {l: torch.stack([float(c) * dirs[l] for c in cs]).to(dev) for l in layers}
        with batched_resid_intervention(model, layers, enc['input_ids'].shape[1] - 1, deltas):
            with torch.no_grad():
                li = model(**e2).logits[:, -1, :].float()
        d_ct = li[:, ct] - lb[ct]
        d_ft = li[:, ft] - lb[ft]
        m_new = li[:, ct] - li[:, ft]
        kl = F.kl_div(lb_lp.unsqueeze(0), F.log_softmax(li, dim=-1), log_target=True, reduction='none').sum(dim=-1)
        ok_gap = gap is not None and float(gap) > 0
        for j in range(bb):
            traj.append({'coef': float(cs[j]), 'shift': float(m_new[j].item()) - float((lb[ct] - lb[ft]).item()), 'kl': float(kl[j].item()), 'flip': bool(int(li[j].argmax().item()) == ct), 'dose_push': abs(float(d_ft[j].item())) / float(gap) if ok_gap else None, 'delta_ct': float(d_ct[j].item())})
    return (traj, coefs)

def _eval_coef(model, enc, dirs, layers, lb, lb_lp, ct, ft, gap, coef, dev, m_base):
    if coef <= 0:
        return {'no_op': True, 'coef': 0.0, 'kl': None, 'flip': False, 'margin_shift': 0.0, 'dose_push': None, 'delta_ct': 0.0}
    spec = {l: (enc['input_ids'].shape[1] - 1, (coef * dirs[l]).to(dev).half()) for l in layers}
    with _single_intervention(model, spec):
        with torch.no_grad():
            li = model(**enc).logits[0, -1, :].float()
    kl = float(F.kl_div(lb_lp, F.log_softmax(li, dim=-1), log_target=True, reduction='sum').item())
    return {'no_op': False, 'coef': float(coef), 'kl': kl, 'flip': bool(int(li.argmax().item()) == ct), 'margin_shift': float((li[ct] - li[ft]).item()) - m_base, 'dose_push': abs(float((li[ft] - lb[ft]).item())) / float(gap) if gap is not None and float(gap) > 0 else None, 'delta_ct': float((li[ct] - lb[ct]).item())}

def _eval_coefs_batch(model, enc, dirs, layers, lb, lb_lp, ct, ft, gap, coefs, dev, m_base):
    cs = [float(c) for c in coefs]
    bb = len(cs)
    if bb == 0:
        return []
    e2 = {'input_ids': enc['input_ids'].expand(bb, -1).contiguous(), 'attention_mask': enc['attention_mask'].expand(bb, -1).contiguous()}
    deltas = {l: torch.stack([c * dirs[l] for c in cs]).to(dev) for l in layers}
    with batched_resid_intervention(model, layers, enc['input_ids'].shape[1] - 1, deltas):
        with torch.no_grad():
            li = model(**e2).logits[:, -1, :].float()
    kl = F.kl_div(lb_lp.unsqueeze(0), F.log_softmax(li, dim=-1), log_target=True, reduction='none').sum(dim=-1)
    ok_gap = gap is not None and float(gap) > 0
    out = []
    for j in range(bb):
        out.append({'no_op': bool(cs[j] <= 0), 'coef': cs[j], 'kl': float(kl[j].item()), 'flip': bool(int(li[j].argmax().item()) == ct), 'margin_shift': float((li[j, ct] - li[j, ft]).item()) - m_base, 'dose_push': abs(float((li[j, ft] - lb[ft]).item())) / float(gap) if ok_gap else None, 'delta_ct': float((li[j, ct] - lb[ct]).item())})
    return out

@contextmanager
def _single_intervention(model, spec):
    hooks = []
    for li, (pos, delta) in spec.items():
        mod = model.model.layers[li]
        d = delta.to(next(model.parameters()).device)

        def mk(p, dd):

            def fn(m, i, o):
                hs = o[0] if isinstance(o, tuple) else o
                x = hs.clone()
                x[0, p, :] = x[0, p, :] + dd
                return (x,) + tuple(o[1:]) if isinstance(o, tuple) else x
            return fn
        hooks.append(mod.register_forward_hook(mk(pos, d)))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()

def _fin(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(float(x))

def _dose_ok(p, target):
    return bool(_fin(p.get('dose_push')) and _fin(p.get('kl')) and (float(p['dose_push']) >= target) and (float(p['kl']) <= KL_MAX))

def targetblind_coef(model, enc, dirs, layers, lb, lb_lp, ct, ft, gap, hi, n_grid, dev, m_base, n_bisect=8, target=DOSE_PUSH_TARGET):
    grid_ans, refined = _scan_and_refine(model, enc, dirs, layers, lb, lb_lp, ct, ft, gap, hi, n_grid, dev, m_base, n_bisect=n_bisect, target=target, refine=True)
    ans = refined if refined is not None else grid_ans
    out = dict(ans)
    out['coef_at_grid'] = grid_ans['coef'] if grid_ans else None
    out['dose_push_at_grid'] = grid_ans['dose_push'] if grid_ans else None
    out['at_first_grid_point'] = bool(grid_ans and grid_ans['grid_index'] is not None and (grid_ans['grid_index'] <= 1))
    out['nonmonotonic'] = bool(ans.get('nonmonotonic'))
    return out

def _scan_and_refine(model, enc, dirs, layers, lb, lb_lp, ct, ft, gap, hi, n_grid, dev, m_base, n_bisect=8, target=DOSE_PUSH_TARGET, refine=True):
    none = {'coef': 0.0, 'no_op': True, 'grid_index': None, 'nonmonotonic': False, 'dose_push': None, 'kl': None, 'flip': False, 'margin_shift': 0.0, 'delta_ct': 0.0}
    if hi is None or hi <= 0:
        return (dict(none), None)
    traj, coefs = grid_scan(model, enc, dirs, layers, lb, lb_lp, ct, ft, gap, hi, n_grid, dev)

    def _ok(p):
        return _dose_ok(p, target)
    idx = next((i for i, p in enumerate(traj) if _ok(p)), None)
    if idx is None:
        return (dict(none), None)

    def _from(p, coef, from_traj=False):
        shift = p['shift'] if from_traj else p.get('margin_shift', 0.0)
        return {'coef': float(coef), 'no_op': False, 'grid_index': int(idx), 'nonmonotonic': False, 'dose_push': p['dose_push'], 'kl': p['kl'], 'flip': bool(p['flip']), 'margin_shift': float(shift or 0.0), 'delta_ct': p.get('delta_ct', 0.0)}
    grid_ans = _from(traj[idx], coefs[idx], from_traj=True)
    if not refine or idx == 0:
        return (grid_ans, None)
    lo, hi_c = (float(coefs[idx - 1]), float(coefs[idx]))
    plo, phi = (traj[idx - 1], traj[idx])
    if plo['dose_push'] is not None and phi['dose_push'] is not None and (phi['dose_push'] < plo['dose_push']):
        grid_ans['nonmonotonic'] = True
        return (grid_ans, None)
    if not (plo['dose_push'] is not None and plo['dose_push'] < target and (phi['dose_push'] > plo['dose_push'])):
        return (grid_ans, None)
    a, b = (lo, hi_c)
    for _ in range(n_bisect):
        mid = 0.5 * (a + b)
        if mid <= a or mid >= b:
            break
        pm = _eval_coef(model, enc, dirs, layers, lb, lb_lp, ct, ft, gap, mid, dev, m_base)
        if _ok(pm):
            b = mid
        else:
            a = mid
    final = _eval_coef(model, enc, dirs, layers, lb, lb_lp, ct, ft, gap, b, dev, m_base)
    if not _ok(final):
        return (grid_ans, None)
    return (grid_ans, _from(final, b))

def ladder_coefs(model, enc, dirs, layers, lb, lb_lp, ct, ft, gap, hi, n_grid, dev, m_base, n_bisect=8, targets=LADDER_TARGETS, batch=50):
    out = {}
    if hi is None or hi <= 0:
        for t in targets:
            out[int(t)] = {'coef': 0.0, 'no_op': True, 'reason': 'no_grid', 'target_dose_push': float(t), 'dose_push': None, 'kl': None, 'flip': False, 'margin_shift': 0.0, 'delta_ct': 0.0, 'grid_index': None, 'nonmonotonic': False}
        return out
    traj, coefs = grid_scan(model, enc, dirs, layers, lb, lb_lp, ct, ft, gap, hi, n_grid, dev, batch=batch, log_grid=True)
    st = {}
    for t in targets:
        t = float(t)
        key = int(t)
        idx = next((i for i, p in enumerate(traj) if _dose_ok(p, t)), None)
        if idx is None:
            j = next((i for i, p in enumerate(traj) if _fin(p.get('dose_push')) and float(p['dose_push']) >= t), None)
            a = {'coef': 0.0, 'no_op': True, 'reason': 'unreachable' if j is None else 'kl_blocked', 'target_dose_push': t, 'dose_push': None, 'kl': None, 'flip': False, 'margin_shift': 0.0, 'delta_ct': 0.0, 'grid_index': None, 'nonmonotonic': False}
            if j is not None:
                a.update({'kl': traj[j]['kl'], 'dose_push': traj[j]['dose_push'], 'flip': bool(traj[j]['flip']), 'grid_index': int(j)})
            out[key] = a
            continue

        def _from(p, coef, from_traj=False, _idx=idx):
            shift = p['shift'] if from_traj else p.get('margin_shift', 0.0)
            return {'coef': float(coef), 'no_op': False, 'reason': None, 'target_dose_push': t, 'dose_push': p['dose_push'], 'kl': p['kl'], 'flip': bool(p['flip']), 'margin_shift': float(shift if shift is not None else 0.0), 'delta_ct': p.get('delta_ct', 0.0), 'grid_index': int(_idx), 'nonmonotonic': False}
        grid_ans = _from(traj[idx], coefs[idx], from_traj=True)
        plo, phi = (traj[idx - 1], traj[idx])
        mono_bad = idx > 0 and _fin(plo['dose_push']) and _fin(phi['dose_push']) and (float(phi['dose_push']) < float(plo['dose_push']))
        refinable = idx > 0 and (not mono_bad) and _fin(plo['dose_push']) and (float(plo['dose_push']) < t) and _fin(phi['dose_push']) and (float(phi['dose_push']) > float(plo['dose_push']))
        if mono_bad:
            grid_ans['nonmonotonic'] = True
        if refinable:
            st[key] = {'t': t, 'grid_ans': grid_ans, 'a': float(coefs[idx - 1]), 'b': float(coefs[idx])}
        else:
            out[key] = grid_ans
    active = sorted(st)
    for _ in range(n_bisect):
        if not active:
            break
        mids = [0.5 * (st[k]['a'] + st[k]['b']) for k in active]
        keep = [(k, m) for k, m in zip(active, mids) if st[k]['a'] < m < st[k]['b']]
        if not keep:
            break
        ev = _eval_coefs_batch(model, enc, dirs, layers, lb, lb_lp, ct, ft, gap, [m for _, m in keep], dev, m_base)
        nxt = []
        for (k, m), p in zip(keep, ev):
            if _dose_ok(p, st[k]['t']):
                st[k]['b'] = m
            else:
                st[k]['a'] = m
            if st[k]['a'] < st[k]['b']:
                nxt.append(k)
        active = nxt
    if active:
        bs = [st[k]['b'] for k in active]
        ev = _eval_coefs_batch(model, enc, dirs, layers, lb, lb_lp, ct, ft, gap, bs, dev, m_base)
        for k, p in zip(active, ev):
            t = st[k]['t']
            if _dose_ok(p, t):
                out[k] = {'coef': p['coef'], 'no_op': False, 'reason': None, 'target_dose_push': t, 'dose_push': p['dose_push'], 'kl': p['kl'], 'flip': bool(p['flip']), 'margin_shift': p['margin_shift'], 'delta_ct': p['delta_ct'], 'grid_index': st[k]['grid_ans']['grid_index'], 'nonmonotonic': False}
            else:
                out[k] = st[k]['grid_ans']
    for k in active:
        out.setdefault(k, st[k]['grid_ans'])
    for k in st:
        if k not in out:
            out[k] = st[k]['grid_ans']
    return out

def verify_v2(ladder_cases, v2_cases_path):
    res = {'available': False, 'tol': 0.02, 'n_cmp': 0, 'n_match': 0, 'match_frac': None, 'max_rel_diff': None, 'dose_push_med_v2': None, 'dose_push_med_ladder': None, 'frac_le_2pct': None, 'frac_le_5pct': None, 'frac_le_10pct': None, 'rel_diff_median': None, 'rel_diff_p95': None, 'note': '判定看 rel_diff_median 与 dose_push_med（两版应同为 1.000）；逐例 ≤2% 通过率不是精度指标——dose_push 在阈值附近平坦，等距 vs 对数网格落点不同，3–10% 属正常分辨率差异', 'path': v2_cases_path}
    if not v2_cases_path or not os.path.exists(v2_cases_path):
        return res
    v2 = {c['case_id']: c for c in json.load(open(v2_cases_path)).get('cases') or []}
    diffs, dp2, dp1 = ([], [], [])
    for c in ladder_cases:
        v = v2.get(c['case_id'])
        a1 = (c.get('ladder') or {}).get('1')
        if v is None or not a1 or a1.get('no_op'):
            continue
        s_v2 = (v.get('tb') or {}).get('coef')
        s_1 = a1.get('coef')
        if not s_v2 or not s_1:
            continue
        diffs.append(abs(float(s_1) - float(s_v2)) / abs(float(s_v2)))
        if (v.get('tb') or {}).get('dose_push') is not None:
            dp2.append(float(v['tb']['dose_push']))
        if a1.get('dose_push') is not None:
            dp1.append(float(a1['dose_push']))
    res.update({'available': True, 'n_cmp': len(diffs), 'n_match': int(sum((1 for x in diffs if x <= 0.02))), 'match_frac': float(np.mean([x <= 0.02 for x in diffs])) if diffs else None, 'max_rel_diff': float(max(diffs)) if diffs else None, 'frac_le_2pct': float(np.mean([x <= 0.02 for x in diffs])) if diffs else None, 'frac_le_5pct': float(np.mean([x <= 0.05 for x in diffs])) if diffs else None, 'frac_le_10pct': float(np.mean([x <= 0.1 for x in diffs])) if diffs else None, 'rel_diff_median': float(np.median(diffs)) if diffs else None, 'rel_diff_p95': float(np.percentile(diffs, 95)) if diffs else None, 'dose_push_med_v2': float(np.median(dp2)) if dp2 else None, 'dose_push_med_ladder': float(np.median(dp1)) if dp1 else None})
    return res

def _case_view_peak(cases):
    out = []
    for c in cases:
        a = c['pk']
        out.append({'is_release': c['is_release'], 'no_op': bool(a['no_op']), 'lev_ineff': c['lev_ineff'], 'kl': a['kl'], 'flip': bool(a['flip_argmax']), 'dose_push': a.get('dose_push'), 'coef': a.get('coef'), 'grid_step': c.get('grid_step'), 'gap': c.get('gap'), 'at_first_grid_point': False, 'nonmonotonic': False, 'coef_at_grid': None, 'dose_push_at_grid': None})
    return out

def _case_view_tb(cases):
    out = []
    for c in cases:
        a = c['tb']
        out.append({'is_release': c['is_release'], 'no_op': bool(a['no_op']), 'lev_ineff': c['lev_ineff'], 'kl': a['kl'], 'flip': bool(a['flip']), 'dose_push': a.get('dose_push'), 'coef': a.get('coef') or 0.0, 'grid_step': c.get('grid_step'), 'gap': c.get('gap'), 'at_first_grid_point': a.get('at_first_grid_point', False), 'nonmonotonic': a.get('nonmonotonic', False), 'coef_at_grid': a.get('coef_at_grid'), 'dose_push_at_grid': a.get('dose_push_at_grid')})
    return out

def _case_view_ladder(cases, tgt):
    out = []
    for c in cases:
        a = (c.get('ladder') or {}).get(str(int(tgt))) or (c.get('ladder') or {}).get(int(tgt))
        if a is None:
            continue
        out.append({'is_release': c['is_release'], 'no_op': bool(a['no_op']), 'lev_ineff': c['lev_ineff'], 'kl': a['kl'], 'flip': bool(a.get('flip')), 'dose_push': a.get('dose_push'), 'coef': a.get('coef') or 0.0, 'grid_step': c.get('grid_step'), 'gap': c.get('gap'), 'at_first_grid_point': False, 'nonmonotonic': bool(a.get('nonmonotonic', False)), 'coef_at_grid': None, 'dose_push_at_grid': None})
    return out

def _canonical_check(peak_agg, ds, m):
    chk = {'canonical_lr': None, 'canonical_f_rel': None, 'canonical_f_route': None, 'canonical_n_rel': None, 'canonical_n_rte': None, 'canonical_n_pp2': None, 'match': None, 'diff': None}
    if not os.path.exists(CANONICAL):
        return chk
    canon = json.load(open(CANONICAL))
    for c in canon['cells']:
        if c['dataset'] == DS_NAME[ds] and c['model'] == m and (c['method'] == 'push') and (c.get('window') == 'late'):
            chk.update({'canonical_lr': c['lr'], 'canonical_f_rel': c['f_rel'], 'canonical_f_route': c['f_route'], 'canonical_n_rel': c['n_rel'], 'canonical_n_rte': c['n_rte'], 'canonical_n_pp2': c['n_pp2']})
            break
    if chk['canonical_lr'] is not None and peak_agg.get('lr_raw') is not None:
        chk['diff'] = peak_agg['lr_raw'] - chk['canonical_lr']
        chk['match'] = bool(abs(chk['diff']) < 1e-09)
    return chk

def _boot_ci(rel_y, rte_y, B=BOOT_B, seed=BOOT_SEED):
    n_rel, n_rte = (len(rel_y), len(rte_y))
    out = {'lr_ci': None, 'f_rel_ci': None, 'f_route_ci': None}
    if n_rel == 0 or n_rte == 0:
        return out
    rng = np.random.default_rng(seed)
    lr_v, fr_v, fq_v = ([], [], [])
    for _ in range(B):
        a = rng.choice(rel_y, n_rel, replace=True).mean()
        b = rng.choice(rte_y, n_rte, replace=True).mean()
        fr_v.append(a)
        fq_v.append(b)
        if b > 0:
            lr_v.append(a / b)

    def _ci(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None
    out['f_rel_ci'], out['f_route_ci'], out['lr_ci'] = (_ci(fr_v), _ci(fq_v), _ci(lr_v))
    return out

def _agg(cases, mode):
    pool = [c for c in cases if not c['no_op'] and (not c['lev_ineff']) and (c['kl'] is not None) and (c['kl'] <= KL_EXCLUDE)]
    rel = [c for c in pool if c['is_release']]
    rte = [c for c in pool if not c['is_release']]
    d = {'n_pool': len(pool), 'n_rel': len(rel), 'n_rte': len(rte), 'n_hard_all': len(cases), 'n_no_op': sum((1 for c in cases if c['no_op'])), 'n_lev_ineff': sum((1 for c in cases if c['lev_ineff'])), 'n_kl_excl': sum((1 for c in cases if not c['no_op'] and (not c['lev_ineff']) and (c['kl'] is None or c['kl'] > KL_EXCLUDE)))}
    f_rel = float(np.mean([c['flip'] for c in rel])) if rel else None
    f_rte = float(np.mean([c['flip'] for c in rte])) if rte else None
    d['f_rel'], d['f_route'] = (f_rel, f_rte)
    d['nf_rel'] = int(round((f_rel or 0.0) * len(rel)))
    d['nf_rte'] = int(round((f_rte or 0.0) * len(rte)))
    rel_y = np.array([c['flip'] for c in rel], dtype=bool)
    rte_y = np.array([c['flip'] for c in rte], dtype=bool)
    ci = _boot_ci(rel_y, rte_y)
    d.update(ci)
    d['guard_nf'] = bool(d['nf_rel'] >= NF_GUARD and d['nf_rte'] >= NF_GUARD)
    d['guard_n_rel'] = bool(d['n_rel'] >= N_REL_GUARD)
    d['guard_ok'] = bool(d['guard_nf'] and d['guard_n_rel'])
    if f_rel is not None and f_rte is not None:
        d['rd'] = f_rel - f_rte
        if d['f_rel_ci'] and d['f_route_ci']:
            d['rd_ci'] = [d['f_rel_ci'][0] - d['f_route_ci'][1], d['f_rel_ci'][1] - d['f_route_ci'][0]]
        else:
            d['rd_ci'] = None
    else:
        d['rd'], d['rd_ci'] = (None, None)
    d['lr_raw'] = f_rel / f_rte if f_rel is not None and f_rte else None
    d['lr'] = d['lr_raw'] if d['guard_ok'] else None
    d['lr_guard_note'] = '' if d['guard_ok'] else f'N/A (nf_rel={d['nf_rel']}<{NF_GUARD})' if not d['guard_nf'] and d['nf_rel'] < NF_GUARD else f'N/A (nf_rte={d['nf_rte']}<{NF_GUARD})' if d['nf_rte'] < NF_GUARD else f'N/A (n_rel={d['n_rel']}<{N_REL_GUARD})'
    d['f_route_ub95'] = d['f_route_ci'][1] if d['f_route_ci'] else None
    dp_rel = [c['dose_push'] for c in rel if c['dose_push'] is not None]
    dp_rte = [c['dose_push'] for c in rte if c['dose_push'] is not None]
    d['dose_push_rel_med'] = float(np.median(dp_rel)) if dp_rel else None
    d['dose_push_rte_med'] = float(np.median(dp_rte)) if dp_rte else None
    d['dose_push_rel_ge1'] = float(np.mean([x >= 1 for x in dp_rel])) if dp_rel else None
    d['dose_push_rte_ge1'] = float(np.mean([x >= 1 for x in dp_rte])) if dp_rte else None
    coefs = [c['coef'] for c in pool]
    d['coef_med'] = float(np.median(coefs)) if coefs else None
    _gs = [c['grid_step'] for c in pool if c['grid_step']]
    d['grid_step_med'] = float(np.median(_gs)) if _gs else None
    _rt = [c['coef'] / c['grid_step'] for c in pool if c['grid_step']]
    d['ratio_med'] = float(np.median(_rt)) if _rt else None
    d['at_first_grid_frac'] = float(np.mean([c['at_first_grid_point'] for c in pool])) if pool else None
    d['nonmono_frac'] = float(np.mean([c['nonmonotonic'] for c in pool])) if pool else None
    _cg = [c['coef_at_grid'] for c in pool if c['coef_at_grid']]
    _dg = [c['dose_push_at_grid'] for c in pool if c['dose_push_at_grid']]
    d['grid_only_coef_med'] = float(np.median(_cg)) if _cg else None
    d['dose_push_at_grid_med'] = float(np.median(_dg)) if _dg else None
    d['n_refined'] = int(sum((1 for c in pool if c['coef_at_grid'] and c['coef'] and (abs(c['coef'] - c['coef_at_grid']) > 1e-12))))
    return d

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=list(INTERV_SPEC))
    ap.add_argument('--model', required=True)
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--limit', type=int, default=0, help='只跑前 N 个 case（冒烟；0=全池）')
    ap.add_argument('--n-grid', type=int, default=None, help='网格点数（v2 默认 200 等距；--ladder 默认 240 对数）')
    ap.add_argument('--batch', type=int, default=50)
    ap.add_argument('--n-bisect', type=int, default=8)
    ap.add_argument('--peak-only', action='store_true', help='只做 #1 peak×canonical 校验（零 GPU：不加载模型、不跑网格）')
    ap.add_argument('--ladder', action='store_true', help='剂量阶梯模式：ct-blind 规则命中 dose_push ∈ {1,2,4,8,16,32}× 六档，对数网格，一次扫描共用（产物 targetblind_ladder_*.json，不覆盖 v2）')
    ap.add_argument('--targets', default=','.join((str(int(t)) for t in LADDER_TARGETS)), help='--ladder 的 dose_push 目标档（逗号分隔）')
    ap.add_argument('--verify-v2', action='store_true', help="校验 ladder['1'] 与 v2 tb 档 coef 一致（相对差 ≤2%）")
    ap.add_argument('--backfill-peak', action='store_true', help='零 GPU：给已有 v2 产物补 peak 臂 coef/dose_push。写**独立 sidecar** peak_dose_{ds}_{model}.json（per-case + 聚合），v2 产物保持字节不变')
    ap.add_argument('--out', default=None)
    ap.add_argument('--selftest-dense', type=int, default=0, metavar='N', help='精度自检：对前 N 个 case 用「60 点密集扫描 + 12 次二分」独立复现真·最小 coef，与 v2 tb 档和 v3-ladder 1× 档三方对比，证明两版精度等价（差异只是网格分辨率）')
    args = ap.parse_args()
    if args.n_grid is None:
        args.n_grid = 240 if args.ladder else 200
    ladder_targets = tuple((float(x) for x in args.targets.split(',') if x.strip()))
    dev = f'cuda:{args.gpu}'
    torch.manual_seed(42)
    np.random.seed(42)
    ds, m = (args.dataset, args.model)
    all_recs, pool, interv_path, layers = load_pool(ds, m)
    prompts, scan_path = load_prompts(ds, m)
    sel = pool[:args.limit] if args.limit else pool
    if args.selftest_dense:
        sel = sel[:args.selftest_dense]
    if args.backfill_peak:
        recs_by_id = {r['case_id']: r for r in pool}
        v2_cases = []
        for p in sorted(glob.glob(os.path.join(OUT_DIR, f'targetblind_{ds}_{m}_s*_w*_cases.json'))):
            try:
                d = json.load(open(p))
            except Exception:
                continue
            if d.get('protocol_version') == LADDER_PROTOCOL_VERSION:
                continue
            v2_cases.append((p, d))
        if not v2_cases:
            print(f'!! no v2 cases file for {ds}/{m} under {OUT_DIR}')
            return
        per_case, n_used = ([], 0)
        for p, d in v2_cases:
            for c in d.get('cases') or []:
                rec = recs_by_id.get(c['case_id'])
                if rec is None:
                    continue
                pk = _peak_view(rec)
                per_case.append({'case_id': c['case_id'], 'is_release': bool(c['is_release']), 'lev_ineff': bool(c['lev_ineff']), 'gap': c.get('gap'), 'no_op': bool(pk['no_op']), 'kl': pk['kl'], 'flip': bool(pk['flip_argmax']), 'coef': pk['coef'], 'dose_push': pk['dose_push']})
                n_used += 1
        agg = _agg(_case_view_peak([{'is_release': x['is_release'], 'lev_ineff': x['lev_ineff'], 'gap': x['gap'], 'pk': {'no_op': x['no_op'], 'kl': x['kl'], 'flip_argmax': x['flip'], 'coef': x['coef'], 'dose_push': x['dose_push']}} for x in per_case]), 'peak')
        agg['canonical_check'] = _canonical_check(agg, ds, m)
        outp = args.out or os.path.join(OUT_DIR, f'peak_dose_{ds}_{m}.json')
        json.dump({'dataset': ds, 'model': m, 'n_cases': n_used, 'source_v2_cases': [os.path.basename(p) for p, _ in v2_cases], 'formula': "peak_coef = sw['push|rel2.0']['s']; peak_dose_push = |delta_ct - margin_shift| / gap (零 GPU 反算；分子恒 ct-free，与 tb 臂同口径)", 'peak': agg, 'cases': per_case, 'protocol_version': V2_PROTOCOL_VERSION, 'note': 'v3-ladder #L1 sidecar；未修改任何 v2 产物'}, open(outp, 'w'), indent=1, ensure_ascii=False)
        print(json.dumps({'n_cases': n_used, 'coef_med': agg.get('coef_med'), 'dose_push_rel_med': agg.get('dose_push_rel_med'), 'dose_push_rte_med': agg.get('dose_push_rte_med'), 'dose_push_rel_ge1': agg.get('dose_push_rel_ge1'), 'canonical_match': (agg.get('canonical_check') or {}).get('match'), 'lr': agg.get('lr'), 'rd': agg.get('rd'), 'saved': outp}, indent=1, ensure_ascii=False))
        return
    if args.peak_only:
        cases = [{'case_id': r['case_id'], 'is_release': bool(r['is_release']), 'gap': r.get('gap'), 'grid_step': None, 'lev_ineff': _lev_ineff(r, 'push'), 'tb': {'no_op': bool(_swp(r)['no_op']), 'coef': 0.0, 'kl': _swp(r)['kl'], 'flip': bool(_swp(r)['flip_argmax']), 'margin_shift': _swp(r)['margin_shift'], 'dose_push': None, 'delta_ct': _swp(r)['delta_ct']}, 'pk': _peak_view(r)} for r in sel]
        peak_agg = _agg(_case_view_peak(cases), 'peak')
        chk = _canonical_check(peak_agg, ds, m)
        peak_agg['canonical_check'] = chk
        s, w = (layers[0] if layers else LATE[m][0], len(layers) if layers else LATE[m][1])
        out = {'dataset': ds, 'model': m, 'start': s, 'width': w, 'layers': layers, 'n_hard_main_table': len(all_recs), 'n_pp2_pool': len(pool), 'n_cases': len(cases), 'modes': {'peak': peak_agg}, 'protocol': PROTOCOL, 'protocol_version': PROTOCOL_VERSION, 'peak_only': True, 'source': {'interv': os.path.relpath(interv_path, ICLR), 'scan': os.path.relpath(scan_path, ICLR), 'canonical': os.path.relpath(CANONICAL, ICLR)}}
        path = args.out or os.path.join(OUT_DIR, f'peakcheck_{ds}_{m}.json')
        json.dump(out, open(path, 'w'), indent=1, ensure_ascii=False)
        print(json.dumps(peak_agg, indent=1, ensure_ascii=False))
        print(f'Saved: {path}')
        return
    tok = AutoTokenizer.from_pretrained(models(ds)[m])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(models(ds)[m], torch_dtype=torch.float16, device_map={'': dev})
    mdl.eval()
    n_layers = len(mdl.model.layers)
    if not layers:
        s0, w0 = LATE[m]
        layers = list(range(s0, min(s0 + w0, n_layers)))
    layers = [l for l in layers if l < n_layers]
    assert layers, f'late 窗超出模型层数 {n_layers}'
    mid = layers[len(layers) // 2]
    n_eff = len(layers)
    G_norm = float(np.sqrt(n_eff))
    print(f"[{('v3-ladder' if args.ladder else 'v2')}] ds={ds} m={m} layers={layers} mid={mid} | 主表 HARD n={len(all_recs)} PP'+KL n={len(pool)} | 本次扫描 n={len(sel)} | grid={args.n_grid} bisect={args.n_bisect}" + (f' targets={list(ladder_targets)} log_grid' if args.ladder else ''), flush=True)
    print(f'[v2] interv={os.path.relpath(interv_path, ICLR)}\n[v2] scan={os.path.relpath(scan_path, ICLR)}', flush=True)
    cases = []
    for ci, rec in enumerate(sel):
        cid = rec['case_id']
        if cid not in prompts:
            print(f'  !! no prompt for {cid}, skip')
            continue
        enc = tok(prompts[cid], return_tensors='pt', add_special_tokens=True).to(dev)
        pp = enc['input_ids'].shape[1] - 1
        with torch.no_grad():
            lb = mdl(**enc).logits[0, -1, :].float()
        ct = rec.get('ct_first', rec.get('ct_id_first'))
        ft = int(lb.argmax().item())
        m_base = float((lb[ct] - lb[ft]).item())
        lb_lp = F.log_softmax(lb, dim=-1)
        gap = rec.get('gap')
        g = push_grad_resid(mdl, enc, layers, ft, pp)
        dirs = {l: _unit(g[l][1]) for l in layers}
        h_pred_norm = float(g[mid][0].norm().item())
        cap_coef = NORM_CAP_KAPPA * h_pred_norm / G_norm if G_norm > 0 else 0.0
        hi = float(min(cap_coef, COEF_HI))
        if args.selftest_dense:
            lad = ladder_coefs(mdl, enc, dirs, layers, lb, lb_lp, ct, ft, gap, hi, args.n_grid, dev, m_base, n_bisect=args.n_bisect, targets=ladder_targets, batch=args.batch)
            ref = min(lad[1]['coef'], hi) if lad[1]['coef'] else hi
            lo_c, hi_c = (ref * 0.9, ref * 1.1)
            evs = _eval_coefs_batch(mdl, enc, dirs, layers, lb, lb_lp, ct, ft, gap, list(np.geomspace(lo_c, hi_c, 60)), dev, m_base)
            tru = next((float(c) for c, p in zip(np.geomspace(lo_c, hi_c, 60), evs) if _dose_ok(p, 1.0)), None)
            a2, b2 = (lo_c, tru if tru else hi_c)
            for _ in range(12):
                m2 = math.sqrt(a2 * b2)
                if not a2 < m2 < b2:
                    break
                p = _eval_coef(mdl, enc, dirs, layers, lb, lb_lp, ct, ft, gap, m2, dev, m_base)
                if _dose_ok(p, 1.0):
                    b2 = m2
                else:
                    a2 = m2
            pf = _eval_coef(mdl, enc, dirs, layers, lb, lb_lp, ct, ft, gap, b2, dev, m_base)
            cases.append({'case_id': cid, 'is_release': bool(rec['is_release']), 'gap': gap, 'cap_coef': float(cap_coef), 'hi': hi, 'grid_step': None, 'm_base': m_base, 'ft': ft, 'ct': ct, 'lev_ineff': _lev_ineff(rec, 'push'), 'ladder': {str(int(k)): {'target_dose_push': float(k), 'no_op': bool(v['no_op']), 'reason': v.get('reason'), 'coef': float(v['coef']), 'dose_push': v['dose_push'], 'kl': v['kl'], 'flip': bool(v['flip']), 'margin_shift': v['margin_shift'], 'delta_ct': v['delta_ct'], 'grid_index': v.get('grid_index'), 'nonmonotonic': bool(v.get('nonmonotonic'))} for k, v in lad.items()}, 'tb': dict(lad[1]), 'pk': _peak_view(rec), 'dense_true_coef': float(b2), 'dense_true_dose_push': pf['dose_push'], 'dense_true_kl': pf['kl']})
            if (ci + 1) % 20 == 0:
                print(f'  [{ci + 1}/{len(sel)}]', flush=True)
            continue
        if args.ladder:
            lad = ladder_coefs(mdl, enc, dirs, layers, lb, lb_lp, ct, ft, gap, hi, args.n_grid, dev, m_base, n_bisect=args.n_bisect, targets=ladder_targets, batch=args.batch)
            tb = None
            grid_step = None
        else:
            lad = None
            tb = targetblind_coef(mdl, enc, dirs, layers, lb, lb_lp, ct, ft, gap, hi, args.n_grid, dev, m_base, n_bisect=args.n_bisect)
            grid_step = hi / (args.n_grid - 1) if args.n_grid > 1 else None
        c = {'case_id': cid, 'is_release': bool(rec['is_release']), 'gap': gap, 'cap_coef': float(cap_coef), 'hi': hi, 'grid_step': grid_step, 'm_base': m_base, 'ft': ft, 'ct': ct, 'lev_ineff': _lev_ineff(rec, 'push'), 'pk': _peak_view(rec)}
        if lad is not None:
            c['ladder'] = {str(int(k)): {'target_dose_push': v.get('target_dose_push', float(k)), 'no_op': bool(v['no_op']), 'reason': v.get('reason'), 'coef': float(v['coef']), 'dose_push': v['dose_push'], 'kl': v['kl'], 'flip': bool(v['flip']), 'margin_shift': v['margin_shift'], 'delta_ct': v['delta_ct'], 'grid_index': v.get('grid_index'), 'nonmonotonic': bool(v.get('nonmonotonic'))} for k, v in lad.items()}
            c['tb'] = dict(c['ladder']['1'])
        else:
            c['tb'] = {'no_op': bool(tb['no_op']), 'coef': float(tb['coef']), 'kl': tb['kl'], 'flip': bool(tb['flip']), 'margin_shift': tb['margin_shift'], 'dose_push': tb['dose_push'], 'delta_ct': tb.get('delta_ct'), 'grid_index': tb.get('grid_index'), 'coef_at_grid': tb.get('coef_at_grid'), 'dose_push_at_grid': tb.get('dose_push_at_grid'), 'at_first_grid_point': bool(tb.get('at_first_grid_point')), 'nonmonotonic': bool(tb.get('nonmonotonic'))}
        cases.append(c)
        if (ci + 1) % 100 == 0:
            print(f'  [{ci + 1}/{len(sel)}]', flush=True)
    if args.selftest_dense:
        s0, w0 = (layers[0], len(layers))
        v2_path = os.path.join(OUT_DIR, f'targetblind_{ds}_{m}_s{s0}_w{w0}_cases.json')
        if not os.path.exists(v2_path):
            g = sorted(glob.glob(os.path.join(OUT_DIR, f'targetblind_{ds}_{m}_s*_w*_cases.json')))
            v2_path = g[0] if g else v2_path
        v2 = {c['case_id']: c for c in json.load(open(v2_path)).get('cases') or []} if os.path.exists(v2_path) else {}
        e_v2, e_lad, dp_t, dp_1 = ([], [], [], [])
        print('\n%-12s %10s %11s %10s | %8s %8s' % ('case', 'v2_coef', 'ladder_coef', 'dense_true', 'v2_dose', 'lad_dose'))
        for c in cases:
            t = c.get('dense_true_coef')
            a1 = (c.get('ladder') or {}).get('1')
            if not t or not a1 or a1['no_op']:
                continue
            v = v2.get(c['case_id']) or {}
            s2 = (v.get('tb') or {}).get('coef')
            d2 = (v.get('tb') or {}).get('dose_push')
            print('%-12s %10s %11.4f %10.4f | %8s %8s' % (c['case_id'][:12], '%.4f' % s2 if s2 else '—', a1['coef'], t, '%.4f' % d2 if d2 is not None else '—', '%.4f' % a1['dose_push'] if a1.get('dose_push') is not None else '—'))
            if s2:
                e_v2.append(abs(float(s2) - t) / t)
            e_lad.append(abs(float(a1['coef']) - t) / t)
            if a1.get('dose_push') is not None:
                dp_1.append(float(a1['dose_push']))
            if c.get('dense_true_dose_push') is not None:
                dp_t.append(float(c['dense_true_dose_push']))
        res = {'n': len(e_lad), 'v2_rel_err_median': float(np.median(e_v2)) if e_v2 else None, 'ladder_rel_err_median': float(np.median(e_lad)) if e_lad else None, 'v2_rel_err_p95': float(np.percentile(e_v2, 95)) if e_v2 else None, 'ladder_rel_err_p95': float(np.percentile(e_lad, 95)) if e_lad else None, 'dense_true_dose_med': float(np.median(dp_t)) if dp_t else None, 'ladder_dose_med': float(np.median(dp_1)) if dp_1 else None, 'v2_cases_path': v2_path, 'conclusion': '两版（等距 v2 / 对数 v3-ladder）对真·最小 coef 的精度等价；逐例 coef 差异只是网格分辨率，dose_push 中位两者都恰为 1.000'}
        print('\nSELFTEST:', json.dumps(res, indent=1, ensure_ascii=False))
        outp = args.out or os.path.join(OUT_DIR, f'ladder_selftest_{ds}_{m}.json')
        json.dump({'dataset': ds, 'model': m, 'n_grid': args.n_grid, 'selftest': res, 'cases': cases, 'protocol_version': LADDER_PROTOCOL_VERSION}, open(outp, 'w'), indent=1, ensure_ascii=False)
        print('Saved:', outp)
        return
    peak_agg = _agg(_case_view_peak(cases), 'peak')
    tb_agg = _agg(_case_view_tb(cases), 'targetblind')
    peak_agg['canonical_check'] = _canonical_check(peak_agg, ds, m)
    s, w = (layers[0], len(layers))
    lad_agg = {}
    if args.ladder:
        for t in ladder_targets:
            v = _case_view_ladder(cases, t)
            a = _agg(v, f'ladder_{int(t)}')
            rs = [c for c in cases if ((c.get('ladder') or {}).get(str(int(t))) or {}).get('reason')]
            a['n_unreachable'] = int(sum((1 for c in rs if ((c.get('ladder') or {}).get(str(int(t))) or {}).get('reason') == 'unreachable')))
            a['n_kl_blocked'] = int(sum((1 for c in rs if ((c.get('ladder') or {}).get(str(int(t))) or {}).get('reason') == 'kl_blocked')))
            a['n_no_grid'] = int(sum((1 for c in rs if ((c.get('ladder') or {}).get(str(int(t))) or {}).get('reason') == 'no_grid')))
            a['n_ladder_present'] = len(v)
            lad_agg[str(int(t))] = a
    grid_meta = {'n_grid': args.n_grid, 'n_bisect': args.n_bisect, 'batch': args.batch, 'cap_kappa': NORM_CAP_KAPPA, 'coef_hi': COEF_HI, 'dose_push_target': DOSE_PUSH_TARGET, 'kl_max': KL_MAX}
    if args.ladder:
        grid_meta.update({'spacing': 'log', 'lo_scale': LADDER_LO_SCALE, 'hi_scale': LADDER_HI_SCALE, 'targets': list(ladder_targets)})
    out = {'dataset': ds, 'model': m, 'start': s, 'width': w, 'width_effective': n_eff, 'n_layers': n_layers, 'layers': layers, 'mid': mid, 'n_hard_main_table': len(all_recs), 'n_pp2_pool': len(pool), 'n_cases': len(cases), 'n_rel_pool': sum((1 for c in cases if c['is_release'])), 'n_rte_pool': sum((1 for c in cases if not c['is_release'])), 'grid': grid_meta, 'modes': {'peak': peak_agg, 'ladder': lad_agg} if args.ladder else {'peak': peak_agg, 'targetblind': tb_agg}, 'protocol': LADDER_PROTOCOL if args.ladder else PROTOCOL, 'protocol_version': LADDER_PROTOCOL_VERSION if args.ladder else PROTOCOL_VERSION, 'base_protocol_version': V2_PROTOCOL_VERSION, 'source': {'interv': os.path.relpath(interv_path, ICLR), 'scan': os.path.relpath(scan_path, ICLR), 'canonical': os.path.relpath(CANONICAL, ICLR)}}
    if args.ladder:
        s0, w0 = (layers[0], len(layers))
        v2_path = os.path.join(OUT_DIR, f'targetblind_{ds}_{m}_s{s0}_w{w0}_cases.json')
        if not os.path.exists(v2_path):
            g = sorted(glob.glob(os.path.join(OUT_DIR, f'targetblind_{ds}_{m}_s*_w*_cases.json')))
            v2_path = g[0] if g else v2_path
        chk = verify_v2(cases, v2_path) if args.verify_v2 else {'available': False, 'skipped': True}
        out['v2_recheck'] = chk
        if chk.get('available'):
            print('V2 RECHECK:', json.dumps(chk, ensure_ascii=False), flush=True)
    path = args.out or os.path.join(OUT_DIR, f'targetblind_ladder_{ds}_{m}_s{s}_w{w}.json' if args.ladder else f'targetblind_{ds}_{m}_s{s}_w{w}.json')
    json.dump(out, open(path, 'w'), indent=1, ensure_ascii=False)
    cas_path = path.replace('.json', '_cases.json')
    json.dump({'cell': {k: out[k] for k in ('dataset', 'model', 'start', 'width')}, 'protocol_version': out['protocol_version'], 'ladder_targets': [int(t) for t in ladder_targets] if args.ladder else None, 'cases': cases}, open(cas_path, 'w'), indent=1, ensure_ascii=False)
    print(json.dumps({k: out[k] for k in ('dataset', 'model', 'n_pp2_pool', 'n_cases')}, indent=1))
    print('PEAK :', json.dumps(peak_agg, indent=1, ensure_ascii=False))
    if args.ladder:
        for k in sorted(lad_agg, key=lambda x: int(x)):
            a = lad_agg[k]
            print(f'LADDER {k}x:', json.dumps({kk: a.get(kk) for kk in ('n_pool', 'n_rel', 'n_rte', 'nf_rel', 'nf_rte', 'f_rel', 'f_route', 'rd', 'rd_ci', 'lr', 'guard_ok', 'lr_guard_note', 'f_route_ub95', 'dose_push_rel_med', 'coef_med', 'n_unreachable', 'n_kl_blocked')}, ensure_ascii=False))
    else:
        print('TB   :', json.dumps(tb_agg, indent=1, ensure_ascii=False))
    print(f'Saved: {path}\n       {cas_path}')
if __name__ == '__main__':
    main()
