import os, json, math
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ICLR = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
KEY = 'rel2.0'
MODELS = ['qwen2.5-7b', 'llama-3.1-8b', 'qwen2.5-instruct', 'mistral-7b', 'qwen3-8b-base']
DS_DIR = {'cf': 'CounterFact', 'mq': 'MQuAKE', 'tqa': 'TriviaQA', 'popqa': 'PopQA'}
INTERV = {'cf': 'interv_cf_{m}_late_dev_hard_rel2.0.json', 'mq': 'interv_mq_{m}_late_dev_hard_rel2.0.json', 'tqa': 'interv_tqa_{m}_late_hard_rel2.0.json', 'popqa': 'interv_popqa_{m}_late_hard_rel2.0.json'}

def need_lev(arm):
    return f'lev_{arm}'

def med(v):
    v = [x for x in v if x is not None and math.isfinite(x)]
    return float(np.median(v)) if v else None

def main():
    rows = []
    for ds, ddir in DS_DIR.items():
        for m in MODELS:
            caa_p = os.path.join(HERE, f'caa_{ds}_{m}_late.json')
            iv_p = os.path.join(ICLR, ddir, INTERV[ds].format(m=m))
            if not (os.path.isfile(caa_p) and os.path.isfile(iv_p)):
                continue
            caa = json.load(open(caa_p))['records']
            iv = json.load(open(iv_p))['records']
            if ds == 'mq':
                caa = [r for r in caa if '_sh' in str(r['case_id'])]
                iv = [r for r in iv if '_sh' in str(r['case_id'])]
            C = {r['case_id']: r for r in caa}
            I = {r['case_id']: r for r in iv}
            common = [k for k in C if k in I]
            eta_caa, eta_grad = ([], [])
            for k in common:
                c, i = (C[k], I[k])
                h = c.get('h_pred_norm')
                if c.get('dose_ratio') is not None and c.get('norm_ratio'):
                    eta_caa.append(c['dose_ratio'] / c['norm_ratio'])
                g = (i.get('sw') or {}).get(f'grad_ct|{KEY}')
                lev = i.get(need_lev('grad_ct'))
                if g and lev and (lev > 1e-08) and h:
                    T = float(g.get('T') or 0.0)
                    dm = float(g.get('margin_shift') or 0.0)
                    if T > 0:
                        inj = T / math.sqrt(lev)
                        eta_grad.append(dm / T / (inj / h))
            ec, eg = (med(eta_caa), med(eta_grad))
            ratio = eg / ec if ec and eg and (ec != 0) else None
            rows.append({'dataset': ds, 'model': m, 'n_match': len(common), 'eta_caa_med': ec, 'eta_grad_ct_med': eg, 'ratio_grad_over_caa': ratio})
            print(f'  {ds:6s} {m:16s} n={len(common):5d}  η_CAA={(ec if ec is None else round(ec, 5))}  η_grad_ct={(eg if eg is None else round(eg, 3))}  比值={(ratio if ratio is None else round(ratio, 1))}×')
    valid = [r for r in rows if r['ratio_grad_over_caa']]
    if valid:
        print('\n  效率比 grad_ct/CAA：中位 %.1f×，范围 %.1f–%.1f×（%d 格）' % (np.median([r['ratio_grad_over_caa'] for r in valid]), min((r['ratio_grad_over_caa'] for r in valid)), max((r['ratio_grad_over_caa'] for r in valid)), len(valid)))
    print('  ⚠ 口径：CAA 单层 vs grad_ct 整窗；h_pred 统一取 CAA 记录值作尺度基准（近似）；仅作数量级对比。')
    json.dump({'note': 'eta = (margin_shift/T) / (injection_norm/h_pred_norm); CAA single-layer vs grad_ct whole-window; h_pred from CAA records (approx)', 'rows': rows}, open(os.path.join(HERE, 'caa_eta.json'), 'w'), indent=1, ensure_ascii=False)
    print('  Saved: caa_eta.json')
if __name__ == '__main__':
    main()
