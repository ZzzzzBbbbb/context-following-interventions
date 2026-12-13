import os, json, glob, ast, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ICLR = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
RUNGS = [1, 2, 4, 8, 16, 32]
RK = [str(t) for t in RUNGS]
NF_GUARD, N_REL_GUARD = (10, 30)
KL_EXCLUDE = 10.0
BOOT_B, BOOT_SEED = (2000, 0)
V3, V2 = ('targetblind-dose-v3-ladder', 'targetblind-dose-v2')
PROTO = 'targetblind-dose-v3-ladder-common'
SRC_SCRIPT = os.path.join(ICLR, 'Decouple_push', 'Outside_sup_Apart', 'CAA', 'lw_step1_targetblind.py')
OUT = os.path.join(HERE, 'targetblind_ladder_common.json')

def sha256(p):
    h = hashlib.sha256()
    if not os.path.exists(p):
        return None
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()

def _o(v):
    if isinstance(v, str):
        try:
            return ast.literal_eval(v)
        except Exception:
            return json.loads(v)
    return v

def med(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.median(v)) if v else None

def boot_ci(rel_y, rte_y, B=BOOT_B, seed=BOOT_SEED):
    n_rel, n_rte = (len(rel_y), len(rte_y))
    out = {'f_rel_ci': None, 'f_route_ci': None}
    if n_rel == 0 or n_rte == 0:
        return out
    rng = np.random.default_rng(seed)
    fr, fq = ([], [])
    for _ in range(B):
        fr.append(rng.choice(rel_y, n_rel, replace=True).mean())
        fq.append(rng.choice(rte_y, n_rte, replace=True).mean())
    out['f_rel_ci'] = [float(np.percentile(fr, 2.5)), float(np.percentile(fr, 97.5))]
    out['f_route_ci'] = [float(np.percentile(fq, 2.5)), float(np.percentile(fq, 97.5))]
    return out

def guard_of(nf_rel, nf_rte, n_rel):
    bad = []
    if nf_rel < NF_GUARD:
        bad.append(f'nf_rel={nf_rel}<{NF_GUARD}')
    if nf_rte < NF_GUARD:
        bad.append(f'nf_rte={nf_rte}<{NF_GUARD}')
    if n_rel < N_REL_GUARD:
        bad.append(f'n_rel={n_rel}<{N_REL_GUARD}')
    return (not bad, bad)

def stats(M, flip_of, dose_of, coef_of):
    rel = [c for c in M if c['is_release']]
    rte = [c for c in M if not c['is_release']]
    ry = np.array([bool(flip_of(c)) for c in rel], dtype=bool)
    qy = np.array([bool(flip_of(c)) for c in rte], dtype=bool)
    d = {'n_pool': len(M), 'n_rel': len(rel), 'n_rte': len(rte)}
    f_rel = float(ry.mean()) if len(rel) else None
    f_rte = float(qy.mean()) if len(rte) else None
    d['f_rel'], d['f_route'] = (f_rel, f_rte)
    d['nf_rel'] = int(round((f_rel or 0.0) * len(rel)))
    d['nf_rte'] = int(round((f_rte or 0.0) * len(rte)))
    ci = boot_ci(ry, qy)
    d.update(ci)
    if f_rel is not None and f_rte is not None:
        d['rd'] = f_rel - f_rte
        d['rd_ci'] = [d['f_rel_ci'][0] - d['f_route_ci'][1], d['f_rel_ci'][1] - d['f_route_ci'][0]] if d['f_rel_ci'] and d['f_route_ci'] else None
    else:
        d['rd'], d['rd_ci'] = (None, None)
    d['f_route_ub95'] = d['f_route_ci'][1] if d['f_route_ci'] else None
    d['guard_ok'], d['guard_fail_buckets'] = guard_of(d['nf_rel'], d['nf_rte'], d['n_rel'])
    d['dose_push_rel_med'] = med([dose_of(c) for c in rel])
    d['dose_push_rte_med'] = med([dose_of(c) for c in rte])
    d['coef_med'] = med([coef_of(c) for c in M])
    return d

def paired_ratio_ci(M, tb_flip, pk_flip, B=BOOT_B, seed=BOOT_SEED):
    rel = [c for c in M if c['is_release']]
    rte = [c for c in M if not c['is_release']]
    if not rel or not rte:
        return None
    tr = np.array([bool(tb_flip(c)) for c in rel], dtype=bool)
    trt = np.array([bool(tb_flip(c)) for c in rte], dtype=bool)
    pr = np.array([bool(pk_flip(c)) for c in rel], dtype=bool)
    prt = np.array([bool(pk_flip(c)) for c in rte], dtype=bool)
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(B):
        ia = rng.choice(len(rel), len(rel), replace=True)
        ib = rng.choice(len(rte), len(rte), replace=True)
        rd_tb = tr[ia].mean() - trt[ib].mean()
        rd_pk = pr[ia].mean() - prt[ib].mean()
        if rd_pk != 0:
            v.append(rd_tb / rd_pk)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None

def load_case(p):
    d = json.load(open(p))
    if d.get('protocol_version') != V3:
        return None
    c0 = d['cell']
    out, seen = ([], set())
    n_dup = 0
    for c in d['cases']:
        if c['case_id'] in seen:
            n_dup += 1
            continue
        seen.add(c['case_id'])
        ld = {k: _o(v) for k, v in _o(c['ladder']).items()}
        out.append({'case_id': c['case_id'], 'is_release': bool(_o(c['is_release'])), 'lev_ineff': bool(_o(c['lev_ineff'])), 'ladder': {k: ld.get(k) or {} for k in RK}, 'pk': _o(c['pk']), 'tb': _o(c['tb'])})
    return {'dataset': c0['dataset'], 'model': c0['model'], 'cases': out, 'n_records_raw': len(d['cases']), 'n_dup_case_id': n_dup}

def rung_active(c, k):
    a = c['ladder'].get(k) or {}
    return not a.get('no_op') and (not c['lev_ineff']) and (a.get('kl') is not None) and (float(a['kl']) <= KL_EXCLUDE)

def pk_active(c):
    a = c['pk']
    return not a.get('no_op') and (not c['lev_ineff']) and (a.get('kl') is not None) and (float(a['kl']) <= KL_EXCLUDE)

def main():
    lad_agg, v2_agg = ({}, {})
    for p in sorted(glob.glob(os.path.join(HERE, 'targetblind_ladder_*_s*_w*.json'))):
        if p.endswith('_cases.json'):
            continue
        d = json.load(open(p))
        if d.get('protocol_version') == V3 and 'ladder' in (d.get('modes') or {}):
            lad_agg[d['dataset'], d['model']] = d
    for p in sorted(glob.glob(os.path.join(HERE, 'targetblind_*.json'))):
        if '_cases.json' in p or 'ladder' in os.path.basename(p):
            continue
        d = json.load(open(p))
        if d.get('protocol_version') == V2 and 'targetblind' in (d.get('modes') or {}):
            v2_agg[d['dataset'], d['model']] = d
    pk_side = {}
    for p in sorted(glob.glob(os.path.join(HERE, 'peak_dose_*.json'))):
        d = json.load(open(p))
        pk_side[d['dataset'], d['model']] = d.get('peak') or {}
    cells, ratios, ratios_full, both_sig = ([], [], [], 0)
    rung_rd_common, rung_rd_full = ({}, {})
    mono_checked = mono_bad_dose = mono_bad_coef = script_nm_true = 0
    dup_total = 0
    for p in sorted(glob.glob(os.path.join(HERE, 'targetblind_ladder_*_s*_w*_cases.json'))):
        L = load_case(p)
        if not L:
            continue
        ds, m, cases = (L['dataset'], L['model'], L['cases'])
        dup_total += L['n_dup_case_id']
        agg = lad_agg.get((ds, m))
        if not agg:
            continue
        tag = f'{ds}/{m}'
        for c in cases:
            for k in RK:
                script_nm_true += int(bool((c['ladder'].get(k) or {}).get('nonmonotonic')))
            pts, coefs = ([], [])
            for k in RK:
                a = c['ladder'].get(k) or {}
                if a.get('no_op') or a.get('dose_push') is None:
                    break
                pts.append(float(a['dose_push']))
                coefs.append(float(a.get('coef') or 0.0))
            if len(pts) < 2:
                continue
            mono_checked += 1
            if any((pts[i] > pts[i + 1] for i in range(len(pts) - 1))):
                mono_bad_dose += 1
            if any((coefs[i] > coefs[i + 1] + 1e-12 for i in range(len(coefs) - 1))):
                mono_bad_coef += 1
        active = {k: {c['case_id'] for c in cases if rung_active(c, k)} for k in RK}
        inter = set.intersection(*[active[k] for k in RK])
        nested = all((not active[k] - active['1'] for k in RK))
        C = [c for c in cases if c['case_id'] in inter]
        rungs = {}
        for k, t in zip(RK, RUNGS):
            r = stats(C, flip_of=lambda c, k=k: (c['ladder'].get(k) or {}).get('flip'), dose_of=lambda c, k=k: (c['ladder'].get(k) or {}).get('dose_push'), coef_of=lambda c, k=k: (c['ladder'].get(k) or {}).get('coef'))
            r['rung'] = t
            r['n_active_pool'] = len(active[k])
            r['n_dropped_vs_common'] = len(active[k]) - len(inter)
            r['retention_vs_1x'] = len(active[k]) / len(active['1']) if active['1'] else None
            rungs[k] = r
            rung_rd_common.setdefault(t, []).append(r['rd'])
        for t in RUNGS:
            a = (agg['modes'].get('ladder') or {}).get(str(t)) or {}
            rung_rd_full.setdefault(t, []).append(a.get('rd'))
        M = [c for c in C if pk_active(c)]
        pkst = stats(M, flip_of=lambda c: c['pk'].get('flip_argmax'), dose_of=lambda c: c['pk'].get('dose_push'), coef_of=lambda c: c['pk'].get('coef'))
        pk_full = (v2_agg.get((ds, m)) or {}).get('modes', {}).get('peak') or {}
        avail = [k for k in RK if rungs[k]['dose_push_rel_med'] is not None and pkst['dose_push_rel_med'] is not None]
        if avail and pkst['dose_push_rel_med']:
            best = min(avail, key=lambda k: abs(rungs[k]['dose_push_rel_med'] - pkst['dose_push_rel_med']))
        else:
            best = None
        ap = {'rung': int(best) if best else None, 'tb_r': rungs[best]['rd'] if best else None, 'tb_r_ci': rungs[best]['rd_ci'] if best else None, 'tb_dose_rel_med': rungs[best]['dose_push_rel_med'] if best else None, 'tb_dose_rte_med': rungs[best]['dose_push_rte_med'] if best else None, 'peak_rd': pkst['rd'], 'peak_rd_ci': pkst['rd_ci'], 'peak_dose_rel_med': pkst['dose_push_rel_med'], 'peak_dose_rte_med': pkst['dose_push_rte_med']}
        if best and pkst['rd']:
            ap['ratio'] = rungs[best]['rd'] / pkst['rd']
            ap['ratio_ci_paired'] = paired_ratio_ci(M, lambda c: (c['ladder'].get(best) or {}).get('flip'), lambda c: c['pk'].get('flip_argmax'))
            ratios.append(ap['ratio'])
            sig_tb = rungs[best]['rd_ci'] and rungs[best]['rd_ci'][0] > 0
            sig_pk = pkst['rd_ci'] and pkst['rd_ci'][0] > 0
            ap['both_ci_exclude_0'] = bool(sig_tb and sig_pk)
            both_sig += int(bool(sig_tb and sig_pk))
        la = agg['modes']['ladder']
        pkd = (pk_side.get((ds, m)) or {}).get('dose_push_rel_med')
        if pkd:
            av2 = [k for k in RK if (la.get(k) or {}).get('dose_push_rel_med')]
            b2 = min(av2, key=lambda k: abs(la[k]['dose_push_rel_med'] - pkd))
            if la[b2].get('rd') is not None and pk_full.get('rd'):
                ratios_full.append(la[b2]['rd'] / pk_full['rd'])
        cells.append({'dataset': ds, 'model': m, 'n_records_raw': L['n_records_raw'], 'n_dup_case_id': L['n_dup_case_id'], 'n_cases': len(cases), 'n_common': len(inter), 'n_1x_pool': len(active['1']), 'common_frac_of_1x': len(inter) / len(active['1']) if active['1'] else None, 'nesting_ok': bool(nested), 'common_equals_32x_pool': bool(len(inter) == len(active['32'])), 'n_peak_active_in_common': len(M), 'rungs': rungs, 'peak_common': pkst, 'peak_full_pool': {'rd': pk_full.get('rd'), 'rd_ci': pk_full.get('rd_ci'), 'dose_push_rel_med': pkd, 'dose_push_rte_med': (pk_full or {}).get('dose_push_rte_med'), 'n_pool': pk_full.get('n_pool')}, 'approx_peak': ap})
        print(f'{tag:28s} 1x={len(active['1']):5d} common={len(inter):5d} ({(100 * ap['common_frac_of_1x'] if False else 100 * (len(inter) / max(len(active['1']), 1))):5.1f}%) peak_in_common={len(M):5d} rung={ap['rung']} ratio={ap.get('ratio')}')
    summ = {}
    for t in RUNGS:
        rc = [x for x in rung_rd_common.get(t, []) if x is not None]
        rf = [x for x in rung_rd_full.get(t, []) if x is not None]
        rcs = [c for c in cells if c['rungs'][str(t)]['rd'] is not None]
        summ[str(t)] = {'n_cells': len(rcs), 'rd_median_common': med(rc), 'rd_median_full_v3': med(rf), 'rd_pos_cells': sum((1 for x in rc if x > 0)), 'rd_ci_exclude0_cells': sum((1 for c in rcs if c['rungs'][str(t)]['rd_ci'] and c['rungs'][str(t)]['rd_ci'][0] > 0)), 'guard_ok_cells': sum((1 for c in rcs if c['rungs'][str(t)]['guard_ok'])), 'median_retention_vs_1x': med([c['rungs'][str(t)]['retention_vs_1x'] for c in cells]), 'f_rel_median_common': med([c['rungs'][str(t)]['f_rel'] for c in cells]), 'f_route_median_common': med([c['rungs'][str(t)]['f_route'] for c in cells])}
    seq = [(t, summ[str(t)]['rd_median_common']) for t in RUNGS]
    seq = [(t, v) for t, v in seq if v is not None]
    mono_up = all((seq[i][1] <= seq[i + 1][1] for i in range(len(seq) - 1)))
    mono_down = all((seq[i][1] >= seq[i + 1][1] for i in range(len(seq) - 1)))
    peak_at = max(seq, key=lambda x: x[1])[0] if seq else None
    out = {'protocol_version': PROTO, 'source_protocol': V3, 'generated_by': 'targetblind_ladder_common.py', 'producer_script_sha256': sha256(SRC_SCRIPT), 'n_cells': len(cells), 'constants': {'KL_EXCLUDE': KL_EXCLUDE, 'NF_GUARD': NF_GUARD, 'N_REL_GUARD': N_REL_GUARD, 'BOOT_B': BOOT_B, 'BOOT_SEED': BOOT_SEED, 'rungs': RUNGS}, 'grid_audit': {'script_nonmonotonic_true': script_nm_true, 'script_nonmonotonic_note': '脚本字段只比较「首个满足点的左邻」这一对（bracket 退化标志），非曲线单调性；信号极弱，只能作「二分未被单调性破坏」的旁证。', 'multipoint_checked': mono_checked, 'multipoint_dose_nonmono': mono_bad_dose, 'multipoint_coef_nonmono': mono_bad_coef, 'multipoint_note': '真正的多点检查：每 case 的 6 个 dose_push / coef 是否非降，这才是 review #2 要的「扫描曲线查拐点」。'}, 'common_set': {'n_common_total': sum((c['n_common'] for c in cells)), 'n_1x_total': sum((c['n_1x_pool'] for c in cells)), 'n_dup_case_id_dropped': dup_total, 'dup_note': 'case_id 重复来自**上游主表** interv 产物（cf/qwen2.5-instruct 3 个），v2 与 ladder 产物同样带这 3 个重复；共有集按集合语义去重（保留首现）。', 'all_nesting_ok': all((c['nesting_ok'] for c in cells)), 'all_common_eq_32x': all((c['common_equals_32x_pool'] for c in cells)), 'frac': sum((c['n_common'] for c in cells)) / sum((c['n_1x_pool'] for c in cells)) if sum((c['n_1x_pool'] for c in cells)) else None, 'per_cell_frac_min': min((c['common_frac_of_1x'] for c in cells)), 'per_cell_frac_max': max((c['common_frac_of_1x'] for c in cells))}, 'ladder_summary_common': summ, 'dose_response_shape': {'sequence': [[t, v] for t, v in seq], 'monotone_up': mono_up, 'monotone_down': mono_down, 'peak_at': peak_at}, 'verdict': {'ratio_median_common': med(ratios), 'ratio_ci_paired_cells': sum((1 for c in cells if c['approx_peak'].get('ratio_ci_paired'))), 'both_ci_exclude0': both_sig, 'n_ratio': len(ratios), 'ratio_median_v3_fullpool': med(ratios_full), 'n_ratio_v3': len(ratios_full)}, 'cells': cells}
    json.dump(out, open(OUT, 'w'), indent=1, ensure_ascii=False)
    print(f'\ncommon set: {out['common_set']['n_common_total']}/{out['common_set']['n_1x_total']} = {out['common_set']['frac']:.4f}  nesting_ok={out['common_set']['all_nesting_ok']}  common==32x: {out['common_set']['all_common_eq_32x']}')
    print(f'#2 multipoint: checked={mono_checked} dose_nonmono={mono_bad_dose} coef_nonmono={mono_bad_coef} | script field True={script_nm_true}')
    print('ladder RD median (common set): ' + ' -> '.join((f'{t}x:{summ[str(t)]['rd_median_common']:.3f}' for t in RUNGS if summ[str(t)]['rd_median_common'] is not None)))
    print('ladder RD median (v3 full pool, 对照): ' + ' -> '.join((f'{t}x:{summ[str(t)]['rd_median_full_v3']:.3f}' for t in RUNGS if summ[str(t)]['rd_median_full_v3'] is not None)))
    rm_c, rm_f = (med(ratios), med(ratios_full))
    print(f'verdict ratio median (common, paired) = {('n/a' if rm_c is None else f'{rm_c:.4f}')}  both-sig = {both_sig}/{len(ratios)}   | v3 full-pool = {('n/a' if rm_f is None else f'{rm_f:.4f}')} (n={len(ratios_full)})')
    print(f'Saved: {OUT}')
if __name__ == '__main__':
    main()
