import os, sys, glob, json, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, *['..'] * 4))
CAA = os.path.join(REPO, 'Decouple_push', 'Outside_sup_Apart', 'CAA')
TBDIR = os.path.join(REPO, 'main', 'analysis', 'push_dose', 'targetblind_dose')
if CAA not in sys.path:
    sys.path.insert(0, CAA)
_s = importlib.util.spec_from_file_location('tbmod', os.path.join(CAA, 'lw_step1_targetblind.py'))
tb = importlib.util.module_from_spec(_s)
_s.loader.exec_module(tb)
RUNGS = ('1', '2', '4', '8', '16', '32')

def main():
    rows = []
    T = dict(Ap=0, Bp=0, C_arg=0, C_flip=0, C_dct=0, Cn=0, D=0, Dn=0, A2=0, B2=0, B2n=0, n=0, maxabs_gap=0.0)
    for f in sorted(glob.glob(os.path.join(HERE, 'topk_delta_*.json'))):
        d = json.load(open(f))
        ds, m = (d['dataset'], d['model'])
        lad = {c['case_id']: c for c in json.load(open(sorted(glob.glob(os.path.join(TBDIR, f'targetblind_ladder_{ds}_{m}_s*_w5_cases.json')))[0]))['cases']}
        pool = tb.load_pool(ds, m)[1]
        sw = {r['case_id']: r['sw']['push|rel2.0'] for r in pool}
        rk = json.load(open(os.path.join(HERE, f'rk2_base_{ds}_{m}.json')))['records']
        rkb = {}
        for r in rk:
            rkb.setdefault(r['case_id'], r)
        ap = bp = a2 = b2 = c_arg = c_flip = c_dct = cn = dd = dn = 0
        n = 0
        mx = 0.0
        for c in d['cases']:
            cid = c['case_id']
            L = lad.get(cid)
            R = rkb.get(cid)
            if L is None:
                continue
            n += 1
            my_ft = c['topk_ids'][0]
            my_rk2 = c['topk_ids'][1]
            my_gap = c['lb_topk'][0] - c['lb_topk'][1]
            if my_ft == int(L['ft']):
                ap += 1
            if my_gap == float(L['gap']):
                bp += 1
            if R is not None:
                if my_ft == int(R['ft_id']):
                    a2 += 1
                if int(R['rk2_id']) == my_rk2:
                    b2 += 1
                mx = max(mx, abs(my_gap - float(R['gap2'])))
            e = c['by_coef'].get('peak')
            s = sw.get(cid)
            if e is not None and s is not None:
                cn += 1
                if e['argmax_id'] == int(s['argmax_int']):
                    c_arg += 1
                if bool(e['argmax_id'] == c['ct_first_id']) == bool(s['flip_argmax']):
                    c_flip += 1
                if e['delta_ct'] == float(s['delta_ct']):
                    c_dct += 1
            for r in RUNGS:
                a = (L.get('ladder') or {}).get(r)
                ee = c['by_coef'].get(r)
                if not a or ee is None:
                    continue
                dn += 1
                if bool(ee['argmax_id'] == c['ct_first_id']) == bool(a['flip']):
                    dd += 1
        rows.append((ds, m, n, ap, bp, cn, c_arg, c_flip, c_dct, dn, dd, a2, b2, mx))
        T['n'] += n
        T['Ap'] += ap
        T['Bp'] += bp
        T['Cn'] += cn
        T['C_arg'] += c_arg
        T['C_flip'] += c_flip
        T['C_dct'] += c_dct
        T['Dn'] += dn
        T['D'] += dd
        T['A2'] += a2
        T['B2'] += b2
        T['maxabs_gap'] = max(T['maxabs_gap'], mx)
    print(f'{'ds':6}{'model':18}{'n':>6}{'A_ft':>7}{'B_gap':>7}{'C_arg':>7}{'C_flip':>7}{'C_dct':>7}{'D_flip':>9}{'A2':>7}{'B2':>7}{'maxdgap':>9}')
    for ds, m, n, ap, bp, cn, ca, cf, cd, dn, dd, a2, b2, mx in rows:
        print(f'{ds:6}{m:18}{n:>6}{ap:>7}{bp:>7}{ca:>7}{cf:>7}{cd:>7}{dd:>4}/{dn:<4}{a2:>7}{b2:>7}{mx:>9.5f}')
    print('-' * 100)
    print(f'TOTALS n={T['n']}')
    print(f"  HARD  A' ft==ladder.ft        : {T['Ap']}/{T['n']}  (mismatch {T['n'] - T['Ap']})")
    print(f"  HARD  B' gap==ladder.gap      : {T['Bp']}/{T['n']}  (mismatch {T['n'] - T['Bp']})")
    print(f'  HARD  C  peak argmax_int      : {T['C_arg']}/{T['Cn']}  (mismatch {T['Cn'] - T['C_arg']})')
    print(f'  HARD  C  peak flip            : {T['C_flip']}/{T['Cn']}  (mismatch {T['Cn'] - T['C_flip']})')
    print(f'  HARD  C  peak delta_ct        : {T['C_dct']}/{T['Cn']}  (mismatch {T['Cn'] - T['C_dct']})')
    print(f'  D     rung flip               : {T['D']}/{T['Dn']}  (mismatch {T['Dn'] - T['D']})')
    print(f'  DIAG  A2 ft==rk2_base.ft      : {T['A2']}/{T['n']}  (batched-vs-single argmax)')
    print(f'  DIAG  B2 rk2 stable           : {T['B2']}/{T['n']}  (batched-vs-single runner-up)')
    print(f'  DIAG  max|my_gap - rk2_base.gap2| = {T['maxabs_gap']:.6g}')
    json.dump({'totals': T, 'per_cell': [dict(zip(['ds', 'model', 'n', 'A_ft', 'B_gap', 'C_n', 'C_arg', 'C_flip', 'C_dct', 'D_n', 'D_flip', 'A2_ft_batched', 'B2_rk2_stable', 'max_abs_gap_vs_batched'], r)) for r in rows]}, open(os.path.join(HERE, 'topk_verify.json'), 'w'), indent=1, ensure_ascii=False)
if __name__ == '__main__':
    main()
