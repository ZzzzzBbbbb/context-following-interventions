import os, json
HERE = os.path.dirname(os.path.abspath(__file__))
ICLR = os.path.dirname(os.path.dirname(HERE))
OUT_SUFFIX = 'stpa'
OUT_JSON = os.path.join(HERE, f'unified_canonical_results_{OUT_SUFFIX}.json')
OUT_MD = os.path.join(HERE, f'unified_canonical_table_{OUT_SUFFIX}.md')
DS_NAME = {'cf': 'CounterFact', 'mq': 'MQuAKE', 'tqa': 'TriviaQA', 'popqa': 'PopQA'}
DS_ORDER = ['cf', 'mq', 'tqa', 'popqa']
DECODE_LEN = {'cf': 32, 'mq': 16, 'tqa': 32, 'popqa': 32}
N_REL_GUARD, NF_GUARD = (30, 10)
CRITERION, SECONDARY_CRITERION = ('flip_argmax', 'flip_em')
INTERNAL_JSON = {'cf': 'CounterFact/results/sup1_cf_boot_ci.json', 'mq': 'MQuAKE/results/sup1_mq_boot_ci.json', 'tqa': 'TriviaQA/results/sup1_tqa_boot_ci_v2.json', 'popqa': 'PopQA/results/sup1_popqa_boot_ci.json'}
DOLA_JSON = 'Decouple_push/Outside_sup_Apart/DoLA/dola_results.json'
CAA_JSON = 'Decouple_push/Outside_sup_Apart/CAA/caa_results.json'
ITI_JSON = 'Decouple_push/Outside_sup_Apart/ITI/iti_results.json'
ARM_KEYS = {'push': ('b_push',), 'grad_ct': ('b_grad', 'b_grad_ct'), 'wu': ('b_wu',)}

def _div(a, b):
    try:
        return a / b if a is not None and b else None
    except (TypeError, ZeroDivisionError):
        return None

def guard3(n_rel, nf_rel, nf_rte):
    return bool((n_rel or 0) >= N_REL_GUARD and (nf_rel or 0) >= NF_GUARD and ((nf_rte or 0) >= NF_GUARD))

def a1_verdict(lr, lr_ci, guard_ok):
    if not guard_ok:
        return 'N/A'
    if lr is None or lr_ci is None:
        return 'CI 不可算'
    if lr_ci[0] > 1.0:
        return '显著>1(大)' if lr > 1.5 else '显著>1(小)'
    if lr_ci[1] < 1.0:
        return '显著<1'
    return '跨 1(不显著)'

def _cell(ds, model, method, tag=None, mode=None, window=None):
    return {'dataset': DS_NAME[ds], 'model': model, 'method': method, 'tag': tag, 'mode': mode, 'window': window, 'criterion': CRITERION, 'secondary_criterion': SECONDARY_CRITERION, 'pool_definition': "PP'+KL" + (' +SH-only' if ds == 'mq' else ''), 'decode_len': DECODE_LEN[ds], 'n_hard': None, 'n_pp2': None, 'n_rel': None, 'n_rte': None, 'nf_rel': None, 'nf_rte': None, 'f_rel': None, 'f_route': None, 'lr': None, 'lr_ci': None, 'lift': None, 'lift_ci': None, 'verdict': None, 'guard_ok': False, 'secondary': {'lr': None, 'lr_ci': None, 'f_rel': None, 'f_route': None}, 'diagnostics': {}}

def _opt_pair(rec, keys):
    for k in keys:
        if k in rec:
            return rec[k]
    return None

def load_internal(cells):
    for ds, rel in INTERNAL_JSON.items():
        p = os.path.join(ICLR, rel)
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        judgments = d.get('judgments', {})
        for model, cell in judgments.items():
            native = {k: v for k, v in cell.items() if k not in ('b_push', 'b_grad', 'b_grad_ct', 'b_wu')}
            for method, keys in ARM_KEYS.items():
                b = _opt_pair(cell, keys)
                if not isinstance(b, dict):
                    continue
                n_rel, n_rte = (b.get('n_rel'), b.get('n_rte'))
                nf_rel, nf_rte = (b.get('nf_rel'), b.get('nf_rte'))
                g = bool(b.get('guard_ok')) and bool((n_rel or 0) >= N_REL_GUARD)
                nc = _cell(ds, model, method, window='late')
                n_pp2, n_kl_excl = (b.get('n_pp2'), b.get('n_kl_excl'))
                nc.update({'n_hard': (n_pp2 or 0) + (n_kl_excl or 0) if n_pp2 is not None else None, 'n_pp2': n_pp2, 'n_rel': n_rel, 'n_rte': n_rte, 'nf_rel': nf_rel, 'nf_rte': nf_rte, 'f_rel': _div(nf_rel, n_rel), 'f_route': _div(nf_rte, n_rte), 'lr': b.get('lr'), 'lr_ci': b.get('lr_ci'), 'lift': b.get('lift'), 'lift_ci': b.get('lift_ci'), 'verdict': a1_verdict(b.get('lr'), b.get('lr_ci'), g), 'guard_ok': g, 'secondary': {'lr': None, 'lr_ci': None, 'f_rel': None, 'f_route': None, 'note': 'internal b_* store argmax only; EM secondary lives in report §2 / *_v_em backups'}, 'diagnostics': {'actionable': b.get('actionable'), 'lr_cf': b.get('lr_cf'), 'rel_share': cell.get('rel_share'), 'diag': cell.get('diag'), 'native': native}})
                cells.append(nc)

def load_dola(cells):
    p = os.path.join(ICLR, DOLA_JSON)
    if not os.path.exists(p):
        return
    d = json.load(open(p))
    for ds in DS_ORDER:
        for mode, sub in (d.get('results', {}).get(ds, {}) or {}).items():
            if not isinstance(sub, dict):
                continue
            for key, c in sub.items():
                if not isinstance(c, dict) or '|' not in key:
                    continue
                model, tag = key.split('|', 1)
                n_rel, n_rte = (c.get('n_rel'), c.get('n_rte'))
                nf_rel, nf_rte = (c.get('nf_rel'), c.get('nf_rte'))
                mapped = {'n_rel', 'n_rte', 'nf_rel', 'nf_rte', 'f_rel', 'f_route', 'lr', 'lr_ci', 'lift', 'lift_ci', 'verdict', 'n_hard', 'n_pp', 'n_pp2', 'n_kl_excl', 'lr_em', 'lr_em_ci', 'f_em_rel', 'f_em_route', 'post'}
                nc = _cell(ds, model, 'dola', tag=tag, mode=mode)
                nc.update({'n_hard': c.get('n_hard'), 'n_pp2': c.get('n_pp2'), 'n_rel': n_rel, 'n_rte': n_rte, 'nf_rel': nf_rel, 'nf_rte': nf_rte, 'f_rel': c.get('f_rel'), 'f_route': c.get('f_route'), 'lr': c.get('lr'), 'lr_ci': c.get('lr_ci'), 'lift': c.get('lift'), 'lift_ci': c.get('lift_ci'), 'verdict': c.get('verdict'), 'guard_ok': guard3(n_rel, nf_rel, nf_rte), 'secondary': {'lr': c.get('lr_em'), 'lr_ci': c.get('lr_em_ci'), 'f_rel': c.get('f_em_rel'), 'f_route': c.get('f_em_route')}, 'diagnostics': {k: v for k, v in c.items() if k not in mapped}})
                cells.append(nc)

def load_caa(cells):
    p = os.path.join(ICLR, CAA_JSON)
    if not os.path.exists(p):
        return
    d = json.load(open(p))
    for ds in DS_ORDER:
        for key, c in (d.get('results', {}).get(ds, {}) or {}).items():
            if not isinstance(c, dict) or '|' not in key:
                continue
            model, window = key.split('|', 1)
            n_rel, n_rte = (c.get('n_rel'), c.get('n_rte'))
            nf_rel, nf_rte = (c.get('nf_rel'), c.get('nf_rte'))
            fe = c.get('flip_em') or {}
            mapped = {'n_rel', 'n_rte', 'nf_rel', 'nf_rte', 'f_rel', 'f_route', 'lr', 'lr_ci', 'lift', 'lift_ci', 'verdict', 'n_hard', 'n_pp', 'n_pp2', 'n_kl_excl', 'flip_em', 'post'}
            nc = _cell(ds, model, 'caa', window=window)
            nc.update({'n_hard': c.get('n_hard'), 'n_pp2': c.get('n_pp2'), 'n_rel': n_rel, 'n_rte': n_rte, 'nf_rel': nf_rel, 'nf_rte': nf_rte, 'f_rel': c.get('f_rel'), 'f_route': c.get('f_route'), 'lr': c.get('lr'), 'lr_ci': c.get('lr_ci'), 'lift': c.get('lift'), 'lift_ci': c.get('lift_ci'), 'verdict': c.get('verdict'), 'guard_ok': guard3(n_rel, nf_rel, nf_rte), 'secondary': {'lr': fe.get('lr'), 'lr_ci': fe.get('lr_ci'), 'f_rel': fe.get('f_rel'), 'f_route': None}, 'diagnostics': {k: v for k, v in c.items() if k not in mapped}})
            cells.append(nc)

def load_iti(cells):
    p = os.path.join(ICLR, ITI_JSON)
    if not os.path.exists(p):
        return
    d = json.load(open(p))
    for ds in DS_ORDER:
        for mode, sub in (d.get('results', {}).get(ds, {}) or {}).items():
            if not isinstance(sub, dict):
                continue
            for key, c in sub.items():
                if not isinstance(c, dict) or '|' not in key:
                    continue
                model, tag = key.split('|', 1)
                n_rel, n_rte = (c.get('n_rel'), c.get('n_rte'))
                nf_rel, nf_rte = (c.get('nf_rel'), c.get('nf_rte'))
                mapped = {'n_rel', 'n_rte', 'nf_rel', 'nf_rte', 'f_rel', 'f_route', 'lr', 'lr_ci', 'lift', 'lift_ci', 'verdict', 'n_hard', 'n_pp', 'n_pp2', 'n_kl_excl', 'lr_em', 'f_rel_em', 'post'}
                nc = _cell(ds, model, 'iti', tag=tag, mode=mode)
                nc.update({'n_hard': c.get('n_hard'), 'n_pp2': c.get('n_pp2'), 'n_rel': n_rel, 'n_rte': n_rte, 'nf_rel': nf_rel, 'nf_rte': nf_rte, 'f_rel': c.get('f_rel'), 'f_route': c.get('f_route'), 'lr': c.get('lr'), 'lr_ci': c.get('lr_ci'), 'lift': c.get('lift'), 'lift_ci': c.get('lift_ci'), 'verdict': c.get('verdict'), 'guard_ok': guard3(n_rel, nf_rel, nf_rte), 'secondary': {'lr': c.get('lr_em'), 'lr_ci': None, 'f_rel': c.get('f_rel_em'), 'f_route': None}, 'diagnostics': {k: v for k, v in c.items() if k not in mapped}})
                cells.append(nc)

def fmt(x, nd=3):
    if x is None:
        return '—'
    if isinstance(x, float):
        return f'{x:.{nd}f}'
    return str(x)

def fmt_ci(ci):
    return '—' if not ci else f'[{ci[0]:.2f}, {ci[1]:.2f}]'

def to_md(cells):
    L = ['# Canonical 汇总表（suffix=stpa）— 内部三臂 + DoLA/CAA/ITI\n', '> 只读映射层：不改各方法原始 JSON；`lr` = **LR_argmax**，`secondary.lr` = EM 辅列。', '> 守卫统一 `n_rel>=30 & nf_rel>=10 & nf_rte>=10`；内部 verdict 无原生值 → A1 CI 派生。', '> MQuAKE 主表为 SH-only（pool 追加 `+SH-only`）。\n', '| dataset | model | method | tag/mode/window | n_hard | n_pp2 | n_rel | n_rte | nf_rel | nf_rte | f_rel(argmax) | f_route(argmax) | LR_argmax | LR_argmax 95%CI | lift | f_rel(EM) | f_route(EM) | LR_EM | LR_EM 95%CI | verdict | guard_ok |', '|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|']
    for c in cells:
        vm = c.get('mode')
        vt = c.get('tag') or c.get('window')
        variant = '/'.join([str(x) for x in (vt, vm) if x]) or '—'
        sec = c.get('secondary') or {}
        L.append(f'| {c['dataset']} | {c['model']} | {c['method']} | {variant} | {fmt(c['n_hard'], 0)} | {fmt(c['n_pp2'], 0)} | {fmt(c['n_rel'], 0)} | {fmt(c['n_rte'], 0)} | {fmt(c['nf_rel'], 0)} | {fmt(c['nf_rte'], 0)} | {fmt(c['f_rel'])} | {fmt(c['f_route'])} | {fmt(c['lr'], 2)} | {fmt_ci(c['lr_ci'])} | {fmt(c['lift'])} | {fmt(sec.get('f_rel'))} | {fmt(sec.get('f_route'))} | {fmt(sec.get('lr'), 2)} | {fmt_ci(sec.get('lr_ci'))} | {c['verdict']} | {c['guard_ok']} |')
    L.append('')
    return '\n'.join(L) + '\n'

def main():
    cells = []
    load_internal(cells)
    load_dola(cells)
    load_caa(cells)
    load_iti(cells)
    payload = {'suffix': OUT_SUFFIX, 'schema': 'canonical_v1', 'criterion': CRITERION, 'secondary_criterion': SECONDARY_CRITERION, 'guards': {'n_rel': N_REL_GUARD, 'nf_rel': NF_GUARD, 'nf_rte': NF_GUARD}, 'pool_definition': "PP'+KL (MQuAKE main = +SH-only)", 'decode_len_by_dataset': DECODE_LEN, 'note_internal_secondary': 'internal b_* are argmax-only; EM secondary = null (see report §2)', 'note_internal_n_hard': 'internal JSON lacks true n_hard; set to n_pp2+n_kl_excl (excludes no_op)', 'note_internal_verdict': 'internal has no native per-cell verdict; derived via A1 CI rule', 'n_cells': len(cells), 'cells': cells}
    json.dump(payload, open(OUT_JSON, 'w'), indent=1, ensure_ascii=False)
    open(OUT_MD, 'w').write(to_md(cells))
    print(f'cells={len(cells)}')
    from collections import Counter
    print(Counter(((c['dataset'], c['method']) for c in cells)))
    print(f'Saved: {OUT_JSON}\n       {OUT_MD}')
if __name__ == '__main__':
    main()
