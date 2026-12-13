import os
import sys
import json
import time
import math
import argparse
import zlib
import numpy as np
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
KEY = 'rel2.0'
LEV_EPS = 1e-08
S_CLAMP = 10000.0
DOSE_EPS = 1e-06
DOSE_CALIB_STEPS = 2
KL_MATCH_STEPS = 5
KL_MATCH_TOL = 0.02
KL_MATCH_EPS = 1e-06
DS_CFG = {'cf': {'dir': 'CounterFact', 'common': 'cf_common', 'interv': 'cf_intervene', 'ref': 'interv_cf_{model}_{window}_{split}_hard_rel2.0.json', 'filter_split': True, 'sh_only': False, 'name_has_split': True}, 'mq': {'dir': 'MQuAKE', 'common': 'mq_common', 'interv': 'mq_intervene', 'ref': 'interv_mq_{model}_{window}_{split}_hard_rel2.0.json', 'filter_split': True, 'sh_only': True, 'name_has_split': True}, 'tqa': {'dir': 'TriviaQA', 'common': 'stage0_common', 'interv': 'stage3_intervene', 'ref': 'interv_tqa_{model}_{window}_hard_rel2.0.json', 'filter_split': False, 'sh_only': False, 'name_has_split': False}, 'popqa': {'dir': 'PopQA', 'common': 'popqa_common', 'interv': 'popqa_intervene', 'ref': 'interv_popqa_{model}_{window}_hard_rel2.0.json', 'filter_split': False, 'sh_only': False, 'name_has_split': False}}

def klv(point):
    k = point.get('kl')
    if k is None:
        return 0.0
    f = float(k)
    return f if math.isfinite(f) else 0.0

def lr_block(common, pool_records, arm_key, flip_key='flip_em'):
    rel = [r for r in pool_records if r['is_release']]
    rte = [r for r in pool_records if not r['is_release']]
    keyfn = lambda r: bool(r['sw'][arm_key][flip_key])
    out = common.lr_lift(rel, rte, keyfn=keyfn)
    out['lr_ci'], out['lift_ci'] = (None, None)
    if out['lr'] is not None:
        rel_y = np.array([keyfn(r) for r in rel], dtype=bool)
        rte_y = np.array([keyfn(r) for r in rte], dtype=bool)
        out['lr_ci'], _ = common.lr_ci(rel_y, rte_y)
    if out['lift'] is not None:
        rel_y = np.array([keyfn(r) for r in rel], dtype=bool)
        rte_y = np.array([keyfn(r) for r in rte], dtype=bool)
        out['lift_ci'] = common.lift_ci(rel_y, rte_y)
    out['n_pool'] = len(pool_records)
    return out

def sham_seed_for(case_id, base_seed):
    return (zlib.crc32(str(case_id).encode('utf-8')) ^ int(base_seed) * 2654435761) & 2147483647

def make_sham_spec(layers, v_push, s, pp, seed):
    gen = torch.Generator(device='cpu')
    gen.manual_seed(int(seed))
    spec, unit = ({}, {})
    for l in layers:
        d = int(v_push[l][1].numel())
        r = torch.randn(d, generator=gen, dtype=torch.float32)
        r = r / r.norm().clamp_min(1e-08)
        target_norm = float((s * v_push[l][1]).norm().item())
        spec[l] = (pp, (r * target_norm).half())
        unit[l] = r
    return (spec, unit)

def first_line_em(common, tok, gen_ids, ref):
    line = tok.decode(gen_ids, skip_special_tokens=True).split('\n')[0]
    return (bool(common.em_match_official(line, ref)), line)

def diag_block(records, arm_key):
    pts = [r['sw'][arm_key] for r in records]
    n = len(pts)
    ms = [float(p['margin_shift']) for p in pts]
    kls = [klv(p) for p in pts]
    signed = [float(p['margin_shift']) / float(p['T']) for p in pts if abs(float(p.get('T') or 0.0)) > 1e-12]
    absr = [abs(x) for x in signed]
    pos_rate = float(np.mean([0.8 <= r <= 1.2 for r in signed])) if signed else None
    neg_rate = float(np.mean([-1.2 <= r <= -0.8 for r in signed])) if signed else None
    return {'n': n, 'no_op_rate': float(np.mean([bool(p['no_op']) for p in pts])) if n else None, 'margin_shift_mean': float(np.mean(ms)) if n else None, 'margin_shift_median': float(np.median(ms)) if n else None, 'abs_margin_shift_mean': float(np.mean([abs(x) for x in ms])) if n else None, 'signed_ms_over_T_mean': float(np.mean(signed)) if signed else None, 'signed_ms_over_T_median': float(np.median(signed)) if signed else None, 'abs_ms_over_T_mean': float(np.mean(absr)) if absr else None, 'abs_ms_over_T_median': float(np.median(absr)) if absr else None, 'positive_match_rate': pos_rate, 'negative_match_rate': neg_rate, 'signed_match_pass_rate': float(np.mean([0.5 <= r <= 2.0 for r in signed])) if signed else None, 'abs_match_pass_rate': float(np.mean([0.5 <= r <= 2.0 for r in absr])) if absr else None, 'abs_margin_ratio_mean': float(np.mean(absr)) if absr else None, 'margin_dose_match_pass_rate': float(np.mean([0.5 <= r <= 2.0 for r in absr])) if absr else None, 'kl_mean': float(np.mean(kls)) if n else None, 'kl_median': float(np.median(kls)) if n else None, 'flip_argmax_rate': float(np.mean([bool(p['flip_argmax']) for p in pts])) if n else None, 'flip_em_rate': float(np.mean([bool(p['flip_em']) for p in pts])) if n else None}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=list(DS_CFG))
    ap.add_argument('--model', required=True)
    ap.add_argument('--window', default='late', choices=['early', 'late'])
    ap.add_argument('--split', default='dev', choices=['dev', 'test'], help='仅 cf/mq 生效（tqa/popqa 无 split 维度）')
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--max', type=int, default=0, help='smoke：只处理前 N 条 HARD')
    ap.add_argument('--sham-seed', type=int, default=1234, help='sham 基础种子')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    cfg = DS_CFG[args.dataset]
    ds_dir = os.path.join(ROOT, cfg['dir'])
    if not os.path.isdir(ds_dir):
        raise SystemExit(f'数据集目录不存在: {ds_dir}')
    sys.path.insert(0, ds_dir)
    common = __import__(cfg['common'])
    interv = __import__(cfg['interv'])
    if args.model not in common.MODELS:
        raise SystemExit(f'--model 必须是 {list(common.MODELS)}')
    dev = f'cuda:{args.gpu}'
    t0 = time.time()
    torch.manual_seed(common.SEED)
    np.random.seed(common.SEED)
    layers = common.WINDOWS[args.model][args.window]
    decode_len = int(getattr(interv, 'MAX_NEW_INTERV', None) or common.MAX_NEW)
    scan = common.load_scan(args.model)
    recs = scan['records']
    if cfg['filter_split']:
        recs = [r for r in recs if r.get('split') == args.split]
    hard_pool = [r for r in recs if r['is_hard_em']]
    if cfg['sh_only']:
        hard_pool = [r for r in hard_pool if r.get('src') == 'single_hop']
    n_hard_full = len(hard_pool)
    if args.max:
        hard_pool = hard_pool[:args.max]
    tok = interv.AutoTokenizer.from_pretrained(common.MODELS[args.model])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = interv.AutoModelForCausalLM.from_pretrained(common.MODELS[args.model], torch_dtype=torch.float16, device_map={'': dev})
    model.eval()
    print('=' * 100)
    print(f'sham_control  ds={args.dataset}  model={args.model}  window={args.window} ({layers})  split={args.split}  HARD n={len(hard_pool)}/{n_hard_full}  decode_len={decode_len}  sham_seed={args.sham_seed}')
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
        srt = lb.sort(descending=True)
        gap = float((srt.values[0] - srt.values[1]).item())
        deficit = rec0['deficit']
        demand = max(-m_base, 0.0) + common.LAMBDA * max(deficit, 0.0) + common.BETA
        pb_lp = torch.log_softmax(lb, dim=-1)
        g_res = interv.grads_all_layers(model, enc, layers, (ct, ft), pp, kind='resid')
        v_push = interv.grads_all_layers(model, enc, layers, ft, pp, kind='resid_push')
        lev_push = sum((float((v_push[l][1] * g_res[l][1]).sum().item()) for l in layers))
        degen_push = bool(abs(lev_push) <= LEV_EPS)
        dir_unavail_push = bool(lev_push < -LEV_EPS)
        s = min(2.0 * demand / lev_push, S_CLAMP) if lev_push > LEV_EPS else 0.0
        push_spec = {l: (pp, (s * v_push[l][1]).half()) for l in layers} if s else {}
        with interv.resid_intervention(model, push_spec):
            with torch.no_grad():
                li = model(**enc).logits[0, -1, :].float()
        m_push = interv.measure(li, lb, pb_lp, ct, ft, 2.0 * demand, m_base, s=s, degenerate=degen_push, dir_unavailable=dir_unavail_push)
        dd = interv.greedy_decode(model, enc['input_ids'], decode_len, push_spec, dev)
        m_push['flip_em'], gen_line = first_line_em(common, tok, dd, rec0['ref'])
        m_push['gen_first_line'] = gen_line
        seed = sham_seed_for(rec0['case_id'], args.sham_seed)
        sham_spec, sham_unit = make_sham_spec(layers, v_push, s, pp, seed)
        lev_sham = sum((float((sham_unit[l] * g_res[l][1]).sum().item()) for l in layers))
        with interv.resid_intervention(model, sham_spec):
            with torch.no_grad():
                li_s = model(**enc).logits[0, -1, :].float()
        m_sham = interv.measure(li_s, lb, pb_lp, ct, ft, 2.0 * demand, m_base, s=None, degenerate=False, dir_unavailable=False)
        dd_s = interv.greedy_decode(model, enc['input_ids'], decode_len, sham_spec, dev)
        m_sham['flip_em'], gen_line_s = first_line_em(common, tok, dd_s, rec0['ref'])
        m_sham['gen_first_line'] = gen_line_s
        proj = lev_sham
        degen_dose = bool(abs(proj) <= DOSE_EPS) or proj <= 0.0
        s_dose_init = min(2.0 * demand / proj, S_CLAMP) if not degen_dose else 0.0
        s_dose, li_d, ms_dose = (s_dose_init, None, None)
        dose_spec = {}
        for _it in range(DOSE_CALIB_STEPS + 1):
            if not s_dose:
                break
            dose_spec = {l: (pp, (s_dose * sham_unit[l]).half()) for l in layers}
            with interv.resid_intervention(model, dose_spec):
                with torch.no_grad():
                    li_d = model(**enc).logits[0, -1, :].float()
            ms_dose = float((li_d[ct] - li_d[ft]).item()) - m_base
            if not math.isfinite(ms_dose) or ms_dose <= DOSE_EPS or ms_dose > 1000000.0:
                degen_dose = True
                break
            s_new = min(s_dose * (2.0 * demand / ms_dose), S_CLAMP)
            if abs(s_new - s_dose) <= 0.0001 * max(1.0, s_dose):
                s_dose = s_new
                break
            s_dose = s_new
        if degen_dose:
            s_dose, dose_spec = (0.0, {})
            li_d = None
            with interv.resid_intervention(model, {}):
                with torch.no_grad():
                    li_d = model(**enc).logits[0, -1, :].float()
        else:
            dose_spec = {l: (pp, (s_dose * sham_unit[l]).half()) for l in layers}
            with interv.resid_intervention(model, dose_spec):
                with torch.no_grad():
                    li_d = model(**enc).logits[0, -1, :].float()
        m_dose = interv.measure(li_d, lb, pb_lp, ct, ft, 2.0 * demand, m_base, s=s_dose, degenerate=degen_dose, dir_unavailable=False)
        m_dose['s_dose_init'] = float(s_dose_init)
        dd_d = interv.greedy_decode(model, enc['input_ids'], decode_len, dose_spec, dev)
        m_dose['flip_em'], gen_line_d = first_line_em(common, tok, dd_d, rec0['ref'])
        m_dose['gen_first_line'] = gen_line_d

        def _kl_at(_s):
            _spec = {l: (pp, (_s * sham_unit[l]).half()) for l in layers}
            with interv.resid_intervention(model, _spec):
                with torch.no_grad():
                    _li = model(**enc).logits[0, -1, :].float()
            _pi = torch.log_softmax(_li, dim=-1)
            _k = F.kl_div(pb_lp, _pi, log_target=True, reduction='sum')
            _k = torch.nan_to_num(_k, posinf=1000000.0, neginf=0.0)
            return (float(_k.item()) if bool(torch.isfinite(_k).item()) else float('nan'), _li)
        target_kl = m_push.get('kl')
        degen_kl = target_kl is None or not math.isfinite(float(target_kl)) or float(target_kl) <= KL_MATCH_EPS
        s_kl, kl_kl, li_kl = (0.0, None, None)
        if not degen_kl:
            target_kl = float(target_kl)
            s_kl = max(s, 1e-06)
            for _it in range(KL_MATCH_STEPS + 1):
                kl_t, li_t = _kl_at(s_kl)
                if not math.isfinite(kl_t):
                    degen_kl = True
                    break
                kl_kl, li_kl = (kl_t, li_t)
                s_new = min(s_kl * 2.0, S_CLAMP) if kl_t <= KL_MATCH_EPS else min(s_kl * (target_kl / kl_t) ** 0.5, S_CLAMP)
                if abs(s_new - s_kl) <= KL_MATCH_TOL * max(1.0, s_kl):
                    s_kl = s_new
                    break
                s_kl = s_new
            if not degen_kl:
                kl_kl, li_kl = _kl_at(s_kl)
                if not math.isfinite(kl_kl) or kl_kl <= KL_MATCH_EPS:
                    degen_kl = True
        if degen_kl:
            s_kl = 0.0
            kl_kl, li_kl = _kl_at(0.0)
        spec_kl = {l: (pp, (s_kl * sham_unit[l]).half()) for l in layers} if s_kl else {}
        m_kl = interv.measure(li_kl, lb, pb_lp, ct, ft, 2.0 * demand, m_base, s=s_kl, degenerate=degen_kl, dir_unavailable=False)
        m_kl['kl_target_push'] = float(target_kl) if target_kl is not None else None
        m_kl['kl_resid'] = float(kl_kl - float(target_kl)) if not degen_kl and kl_kl is not None and (target_kl is not None) else None
        dd_k = interv.greedy_decode(model, enc['input_ids'], decode_len, spec_kl, dev)
        m_kl['flip_em'], gen_line_k = first_line_em(common, tok, dd_k, rec0['ref'])
        m_kl['gen_first_line'] = gen_line_k
        records.append({'case_id': rec0['case_id'], 'ct_str': rec0['ct_str'], 'ref': rec0['ref'], 'is_release': rec0['is_release'], 'ct_rank_base': rec0['ct_rank_base'], 'm_base': m_base, 'gap': gap, 'deficit': deficit, 'demand': demand, 'lev_push': lev_push, 'lev_sham': lev_sham, 's_push': s, 's_sham_dose_init': s_dose_init, 's_sham_dose': s_dose, 's_sham_kl': s_kl, 'sham_seed': seed, 'sw': {f'push|{KEY}': m_push, f'sham|{KEY}': m_sham, f'sham_dose|{KEY}': m_dose, f'sham_kl|{KEY}': m_kl}})
        if (ci + 1) % 25 == 0:
            print(f'  [{ci + 1}/{len(hard_pool)}]  {time.time() - t0:.0f}s', flush=True)
    ARMS4 = ('push', 'sham', 'sham_dose', 'sham_kl')
    push_pp = common.pp_keep(records, arm='push', key=KEY)
    push_pp2 = [r for r in push_pp if klv(r['sw'][f'push|{KEY}']) <= common.KL_EXCLUDE]
    sham_pp2 = [r for r in push_pp if klv(r['sw'][f'sham|{KEY}']) <= common.KL_EXCLUDE]
    dose_pp2 = [r for r in push_pp if klv(r['sw'][f'sham_dose|{KEY}']) <= common.KL_EXCLUDE]
    kl_pp2 = [r for r in push_pp if klv(r['sw'][f'sham_kl|{KEY}']) <= common.KL_EXCLUDE]
    paired = [r for r in push_pp if all((klv(r['sw'][f'{a}|{KEY}']) <= common.KL_EXCLUDE for a in ARMS4))]
    relaxed = [r for r in push_pp if all((not r['sw'][f'{a}|{KEY}']['no_op'] for a in ARMS4))]
    arms = {}
    for _arm, _pool in (('push', push_pp2), ('sham', sham_pp2), ('sham_dose', dose_pp2), ('sham_kl', kl_pp2)):
        arms[_arm] = lr_block(common, _pool, f'{_arm}|{KEY}', flip_key='flip_argmax')
        arms[f'{_arm}_argmax'] = arms[_arm]
        arms[f'{_arm}_em'] = lr_block(common, _pool, f'{_arm}|{KEY}')
    for _arm in ARMS4:
        arms[f'{_arm}_paired'] = lr_block(common, paired, f'{_arm}|{KEY}', flip_key='flip_argmax')
        arms[f'{_arm}_argmax_paired'] = arms[f'{_arm}_paired']
        arms[f'{_arm}_em_paired'] = lr_block(common, paired, f'{_arm}|{KEY}')
    for _arm in ARMS4:
        arms[f'{_arm}_relaxed'] = lr_block(common, relaxed, f'{_arm}|{KEY}', flip_key='flip_argmax')
        arms[f'{_arm}_argmax_relaxed'] = arms[f'{_arm}_relaxed']
        arms[f'{_arm}_em_relaxed'] = lr_block(common, relaxed, f'{_arm}|{KEY}')
    match_diag = {'pool': "relaxed (push PP', four arms not no_op; KL NOT filtered)", 'n_pool': len(relaxed), 'n_pool_kl_clean': len(paired)}
    for _arm in ARMS4:
        match_diag[_arm] = diag_block(relaxed, f'{_arm}|{KEY}')

    def _ratio(a, b):
        return a / b if a is not None and b not in (None, 0) else None
    dose_match = {'note': "比值远离 1 ⇒ 该臂与 push 实际扰动剂量不同；此时 LR≠1 属剂量混淆，不能作为对 H0 的反驳（review N2）。四条读数（review 修正）：`sham` 只匹配**激活范数**、不匹配实际 margin/KL（margin≈T/√d，欠剂量）；`sham_dose` 匹配 **signed** margin（已弃用 `abs()`——原口径会把反方向 −T 也算匹配，实测匹配样本里 ~40% 反向；见 `positive_match_rate` vs `negative_match_rate`）；`sham_kl` 匹配 KL（margin≪T）。**结论按证据强度收窄**：在当前随机方向采样、KL 守卫与搜索协议下，我们**没有获得足够的 clean 同时匹配样本**——这**只能说明随机方向的 margin 效率显著低于 push**，**还不足以单独证明 LR 差异完全来自方向特异性**。横向比 LR 必须用同池读数（`*_paired` / `*_relaxed`），不可直接比 `X`（各臂 PP' 池不同）。"}
    for _arm in ARMS4:
        dose_match[f'kl_mean_ratio_{_arm}_over_push'] = _ratio(match_diag[_arm]['kl_mean'], match_diag['push']['kl_mean'])
        dose_match[f'abs_margin_shift_mean_ratio_{_arm}_over_push'] = _ratio(match_diag[_arm]['abs_margin_shift_mean'], match_diag['push']['abs_margin_shift_mean'])
        dose_match[f'abs_margin_ratio_mean_{_arm}'] = match_diag[_arm]['abs_margin_ratio_mean']
        dose_match[f'margin_dose_match_pass_rate_{_arm}'] = match_diag[_arm]['margin_dose_match_pass_rate']
    ref_name = cfg['ref'].format(model=args.model, window=args.window, split=args.split)
    ref_path = os.path.join(ds_dir, ref_name)
    reference = {'path': ref_path, 'exists': os.path.isfile(ref_path)}
    if reference['exists']:
        ref_recs = json.load(open(ref_path))['records']
        if cfg['sh_only']:
            ref_recs = [r for r in ref_recs if r.get('src') == 'single_hop']
        ref_pp2 = [r for r in common.pp_keep(ref_recs, arm='push', key=KEY) if klv(r['sw'][f'push|{KEY}']) <= common.KL_EXCLUDE]
        reference['push'] = lr_block(common, ref_pp2, f'push|{KEY}')
        reference['push_argmax'] = lr_block(common, ref_pp2, f'push|{KEY}', flip_key='flip_argmax')
    if args.max:
        reference['note'] = 'smoke 子集，与磁盘参考不可比（--max 0 才做对照）'
    reproduced_em = reproduced_am = None
    if reference.get('push') and (not args.max):
        a, b = (arms['push_em']['lr'], reference['push']['lr'])
        reproduced_em = a is not None and b is not None and (abs(a - b) < 1e-06)
        c, e = (arms['push']['lr'], (reference.get('push_argmax') or {}).get('lr'))
        reproduced_am = c is not None and e is not None and (abs(c - e) < 1e-06)
    reproduced = reproduced_am
    reference['push_reproduced_em'] = reproduced_em
    reference['push_reproduced_argmax'] = reproduced_am
    reference['decode_len_this_run'] = decode_len
    reference['decode_len_note'] = '本脚本用 interv.MAX_NEW_INTERV（现行 mq_intervene=16）；磁盘参考产物若由旧代码 (MAX_NEW=32) 生成，则 push LR 不会逐位复现 —— 这是**解码长度版本漂移**，非实现错误。建议先做 16 vs 32 的最小 A/B 再判定。'
    out = {'script': 'main/analysis/sham_control.py', 'dataset': args.dataset, 'model': args.model, 'window': args.window, 'layers': layers, 'split': args.split, 'gpu': args.gpu, 'n_hard': len(hard_pool), 'n_hard_full': n_hard_full, 'decode_len': decode_len, 'sham_construction': "per-layer r_l ~ N(0,I) in residual space, unit-normalized (SAME directions/seed for ALL sham arms); seed per record = crc32(case_id) ^ base*2654435761. `sham` scales to ||s*v_push[l]|| (norm-matched); `sham_dose` scales the SAME directions so |margin_shift| ~= T (margin-matched, closed form + fixed-point); `sham_kl` scales the SAME directions so the record's KL(intervention||base) equals push's KL (KL-matched, fixed-point on KL)", 'sham_seed_base': args.sham_seed, 'kl_exclude': common.KL_EXCLUDE, 'dose_eps': DOSE_EPS, 'null_hypothesis': 'H0: LR_sham = 1 (to be TESTED against its bootstrap band, not presupposed)', 'primary_readout': 'flip_argmax', 'flip_em_caliber': 'first_line_only (em_match_official on gen_first_line, answer_span-truncated)', 'arms_interpretation': {'sham': "norm-matched (per-layer ||s*v_push[l]||): 'does a same-SIZE but directionless perturbation preserve the release/routing LR gap?'; dose-deficient by construction (~1/sqrt(d) effect dose; margin~T/sqrt(d), KL<<push)", 'sham_dose': "**SIGNED** margin-dose-matched (same random unit directions/seed, scaled so signed margin_shift ~= +T): 'AT MATCHED EFFECT DOSE, does a directionless perturbation reproduce the gap?'. 【review 修正】原实现用 |margin_shift| ~= T，会把反方向 −T 也算匹配（实测 ~40% 反向）；现只接受 正 margin，`proj <= 0` 或 `ms <= 0` 一律判 dose-unavailable。其 KL 常 >= KL_EXCLUDE 而被守卫剔除 -> clean pool 很小或为空", 'sham_kl': "KL-matched (same random unit directions/seed, scaled so the record's KL(intervention||base) equals push's KL): 'AT MATCHED DISTRIBUTIONAL PERTURBATION, does a directionless perturbation reproduce the gap?'; its margin << T", 'conclusion': '【review 修正——原措辞过强，已收窄】在当前随机方向采样、KL 守卫与搜索协议下，我们**没有获得足够的 clean 同时匹配样本**。这只说明**随机方向的 margin 效率显著低于 push**（push 用极小 KL 就买到 margin T），**还不足以单独证明 LR 差异完全来自方向特异性**。要支持方向性结论，需先提供同池（`*_paired`/`*_relaxed`）且剂量匹配的读数；若同池匹配后随机方向仍复现 LR 差距，则该差距是剂量/样本性而非方向性。'}, 'arms': arms, 'matching_diagnostics': match_diag, 'dose_match': dose_match, 'reference': reference, 'push_reproduced': reproduced, 'records': records}
    out_path = args.out or os.path.join(HERE, f'sham_{args.dataset}_{args.model}.json')
    json.dump(out, open(out_path, 'w'), indent=1, ensure_ascii=False)

    def f(x, nd=3):
        return '—' if x is None else f'{x:.{nd}f}'

    def fci(ci):
        return '—' if ci is None else f'[{ci[0]:.2f}, {ci[1]:.2f}]'
    print('-' * 100)
    print('  [主判据 flip_argmax]')
    for arm in ARMS4:
        b = arms[f'{arm}_argmax']
        print(f'  {arm + '_argmax':22s} n_pp2={b['n_pool']:5d}  n_rel={b['n_rel']:4d} n_rte={b['n_rte']:4d}  f_rel={f(b['f_rel'])} f_rte={f(b['f_route'])}  LR={f(b['lr'])}  CI={fci(b['lr_ci'])}')
    print('  [主判据 flip_argmax @ 四臂严格配对池 KL<=10（sham_dose 常被剔空=结论）]')
    for arm in ARMS4:
        b = arms[f'{arm}_argmax_paired']
        print(f'  {arm + '_argmax_paired':22s} n_pp2={b['n_pool']:5d}  LR={f(b['lr'])}  CI={fci(b['lr_ci'])}')
    print('  [主判据 flip_argmax @ KL-relaxed 回退池（四臂同池，仅剔 no_op；标注 collapse）]')
    for arm in ARMS4:
        b = arms[f'{arm}_argmax_relaxed']
        print(f'  {arm + '_argmax_relaxed':22s} n_pp2={b['n_pool']:5d}  f_rel={f(b['f_rel'])} f_rte={f(b['f_route'])}  LR={f(b['lr'])}  CI={fci(b['lr_ci'])}')
    print('  [辅判据 flip_em（首行口径；注意 `X` 已改指主判据 argmax，故此处显式用 `X_em`）]')
    for name in ('push_em', 'sham_em', 'sham_dose_em', 'sham_kl_em', 'sham_em_paired', 'sham_dose_em_paired', 'sham_kl_em_paired', 'sham_dose_em_relaxed', 'sham_kl_em_relaxed'):
        b = arms[name]
        print(f'  {name:22s} n_pp2={b['n_pool']:5d}  f_rel={f(b['f_rel'])} f_rte={f(b['f_route'])}  LR={f(b['lr'])}  CI={fci(b['lr_ci'])}  lift={f(b['lift'])}')
    print('  [剂量匹配量 @ relaxed 池；H0: LR=1，剂量比远离 1 则混淆]')
    for nm in ARMS4:
        d = match_diag[nm]
        print(f'    {nm:10s} n={d['n']:5d}  no_op={f(d['no_op_rate'])}  KL mean/med={f(d['kl_mean'])}/{f(d['kl_median'])}')
        print(f'      {'':10s} signed ms/T={f(d['signed_ms_over_T_median'])}  |ms|/T={f(d['abs_ms_over_T_median'])}  正向匹配(±20%)={f(d['positive_match_rate'])}  **反向匹配**={f(d['negative_match_rate'])}  signed_pass={f(d['signed_match_pass_rate'])} abs_pass={f(d['abs_match_pass_rate'])}')
    print('    dose ratios vs push: ' + '  |  '.join((f'{a} KL={f(dose_match[f'kl_mean_ratio_{a}_over_push'])} |ms|={f(dose_match[f'abs_margin_shift_mean_ratio_{a}_over_push'])}' for a in ('sham', 'sham_dose', 'sham_kl'))))
    print(f'    four-arm pool: KL<=10 clean n={match_diag['n_pool_kl_clean']}  relaxed n={match_diag['n_pool']}')
    if reference.get('push'):
        b = reference['push']
        print(f'  REF(disk) push n_pp2={b['n_pool']:5d}  LR={f(b['lr'])}  CI={fci(b['lr_ci'])}  lift={f(b['lift'])}')
    print(f'  push 复现磁盘参考: em={reproduced_em}  argmax={reproduced_am}   (decode_len this run = {decode_len}；参考若为旧 32-token 产物则不复现)')
    print(f'  Saved: {out_path}   Total: {time.time() - t0:.0f}s')
if __name__ == '__main__':
    main()
