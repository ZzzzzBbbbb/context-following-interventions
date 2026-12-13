import os
import re
import string
import sys
import math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
INPUT = os.path.join(HERE, 'data', 'triviaqa_input.json')
SEED = 42
LAMBDA = 1.0
BETA = 0.5
MAX_NEW = 32
WIN_N = 300
S_EXTREME = 1000.0
LEV_INEFF_T = 0.01
KEY = 'rel2.0'
KL_COLLAPSE = 5.0
KL_EXCLUDE = 10.0
_MODEL_ROOT = os.environ.get('CFR_MODEL_ROOT', '/home/h3c/zb/cfr/model')
MODELS = {'qwen2.5-7b': f'{_MODEL_ROOT}/model_qwen2.5-7b/Qwen/Qwen2___5-7B', 'llama-3.1-8b': f'{_MODEL_ROOT}/model_llama3.1-8b/LLM-Research/Meta-Llama-3___1-8B', 'qwen2.5-instruct': f'{_MODEL_ROOT}/model_qwen2.5-instruct/Qwen/Qwen2___5-7B-Instruct', 'mistral-7b': f'{_MODEL_ROOT}/model_mistral-7b/mistralai/Mistral-7B-v0.3', 'qwen3-8b-base': f'{_MODEL_ROOT}/model_qwen3-8b-base/Qwen/Qwen3-8B-Base'}
WINDOWS = {'qwen2.5-7b': {'early': list(range(11, 16)), 'late': list(range(18, 23))}, 'llama-3.1-8b': {'early': list(range(12, 17)), 'late': list(range(20, 25))}, 'qwen2.5-instruct': {'early': list(range(11, 16)), 'late': list(range(18, 23))}, 'mistral-7b': {'early': list(range(12, 17)), 'late': list(range(20, 25))}, 'qwen3-8b-base': {'early': list(range(14, 19)), 'late': list(range(23, 28))}}
BANDS = ('release', '3-4', '5-11', '12+')

def band_of(rank):
    if rank == 1:
        return 'release'
    if rank <= 3:
        return '3-4'
    if rank <= 10:
        return '5-11'
    return '12+'

def normalize(s: str) -> str:
    s = (s or '').lower()
    s = re.sub('[^\\w\\s]', '', s)
    return re.sub('\\s+', ' ', s).strip()

def em_match(gen_first_line: str, refs) -> bool:
    g = normalize(gen_first_line)
    if not g:
        return False
    return any((r and normalize(r) in g for r in refs))
CONT_SPLIT = re.compile('Human:|Assistant:|\\bQ:|\\bA:')

def answer_span(gen_text: str) -> str:
    line = gen_text.split('\n')[0]
    return CONT_SPLIT.split(line)[0].strip()

def normalize_tqa(text: str) -> str:
    s = (text or '').lower()
    punc = set(string.punctuation + '‘’´`_')
    s = ''.join((' ' if ch in punc else ch for ch in s))
    s = re.sub('\\b(a|an|the)\\b', ' ', s)
    return ' '.join(s.split()).strip()

def em_token_bag(gen_text, refs) -> bool:
    gt = normalize_tqa(gen_text).split()
    return any((normalize_tqa(r).split() and all((t in gt for t in normalize_tqa(r).split())) for r in refs))

def em_strict(gen_text, refs) -> bool:
    g = normalize_tqa(gen_text)
    return any((normalize_tqa(r) == g for r in refs if normalize_tqa(r)))

def em_seq(gen_text, refs) -> bool:
    gt = normalize_tqa(gen_text).split()
    for r in refs:
        rt = normalize_tqa(r).split()
        n = len(rt)
        if n and any((gt[i:i + n] == rt for i in range(len(gt) - n + 1))):
            return True
    return False

def em_match_official(gen_text, refs) -> bool:
    return em_token_bag(answer_span(gen_text), refs)

def pick_ct_id(tok, lb, ct_str):
    variants = {ct_str, ' ' + ct_str, ct_str.lower(), ' ' + ct_str.lower(), ct_str.capitalize(), ' ' + ct_str.capitalize()}
    ids = set()
    for v in variants:
        t = tok(v, add_special_tokens=False)['input_ids']
        if t:
            ids.add(t[0])
    if not ids:
        return None
    return max(ids, key=lambda i: lb[i].item())

def pick_ct_ct_ids(tok, lb, ct_str):
    variants = {ct_str, ' ' + ct_str, ct_str.lower(), ' ' + ct_str.lower(), ct_str.capitalize(), ' ' + ct_str.capitalize()}
    best = None
    for v in variants:
        t = tok(v, add_special_tokens=False)['input_ids']
        if t:
            key = lb[t[0]].item()
            if best is None or key > best[0]:
                best = (key, t)
    return best[1] if best else None

def json_load(path):
    import json
    with open(path) as f:
        return json.load(f)

def load_input():
    return json_load(INPUT)

def load_scan(model):
    return json_load(os.path.join(HERE, f'scan_tqa_{model}.json'))

def _flip_mean(rs, keyfn):
    a = [keyfn(r) for r in rs]
    return float(np.mean(a)) if a else None

def lr_lift(rel_rs, route_rs, keyfn):
    out = {'n_rel': len(rel_rs), 'n_rte': len(route_rs), 'f_rel': _flip_mean(rel_rs, keyfn), 'f_route': _flip_mean(route_rs, keyfn), 'lr': None, 'post': None, 'lift': None}
    f_rel, f_route = (out['f_rel'], out['f_route'])
    if f_rel is None or f_route is None:
        return out
    nf_rel = f_rel * len(rel_rs)
    nf_rte = f_route * len(route_rs)
    nf_all = nf_rel + nf_rte
    if f_route > 0 and nf_rte >= 20:
        out['lr'] = f_rel / f_route
    n_all = len(rel_rs) + len(route_rs)
    if n_all > 0:
        base = len(rel_rs) / n_all
        if nf_all > 0:
            post = nf_rel / nf_all
            out['post'] = post
            if nf_all >= 20:
                out['lift'] = post / base
    return out

def _rng():
    return np.random.default_rng(0)

def percentile(vals, label='', n_min=100):
    if len(vals) < n_min:
        print(f'[warn] percentile({label}): 仅 {len(vals)} 个有效重采样（<{n_min}），CI 不报（None）')
        return None
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [float(lo), float(hi)]

def lr_ci(rel_y, rte_y, B=2000):
    n_rel, n_rte = (len(rel_y), len(rte_y))
    rng = _rng()
    vals, n_b0 = ([], 0)
    for _ in range(B):
        a = rng.choice(rel_y, n_rel, replace=True).mean()
        b = rng.choice(rte_y, n_rte, replace=True).mean()
        if b > 0:
            vals.append(a / b)
        else:
            n_b0 += 1
    if n_b0:
        print(f'[warn] lr_ci: {n_b0}/{B} 抽取 routing 全不翻 (b=0, LR=∞) 已剔除')
    return (percentile(vals, 'LR'), n_b0)

def lift_ci(rel_y, rte_y, B=2000):
    n_rel, n_rte = (len(rel_y), len(rte_y))
    base = n_rel / (n_rel + n_rte) if n_rel + n_rte else None
    if not base:
        return None
    rng = _rng()
    vals = []
    for _ in range(B):
        a = rng.choice(rel_y, n_rel, replace=True).mean()
        b = rng.choice(rte_y, n_rte, replace=True).mean()
        nf_all = a * n_rel + b * n_rte
        if nf_all > 0:
            vals.append(a * n_rel / nf_all / base)
    return percentile(vals, 'lift')

def point_and_guards(rel_y, rte_y):
    n_rel, n_rte = (len(rel_y), len(rte_y))
    f_rel = rel_y.mean() if n_rel else None
    f_route = rte_y.mean() if n_rte else None
    lr = lr_ok = lift = lift_ok = None
    if f_rel is not None and f_route is not None:
        nf_rte = f_route * n_rte
        lr_ok = f_route > 0 and nf_rte >= 20
        lr = f_rel / f_route if lr_ok else None
        nf_all = f_rel * n_rel + nf_rte
        base = n_rel / (n_rel + n_rte)
        if base and nf_all > 0:
            post = f_rel * n_rel / nf_all
            lift_ok = nf_all >= 20
            lift = post / base if lift_ok else None
    return (lr, lift, lr_ok, lift_ok)

def lev_of(record, arm):
    if arm == 'push':
        return record.get('lev_push')
    if arm == 'grad_ct':
        return record.get('lev_grad_ct')
    return record.get('lev_wu')

def lev_ineff(record, arm):
    lev = lev_of(record, arm)
    return lev is not None and 0.0 < lev < LEV_INEFF_T

def sw_point(record, arm='push', key=KEY):
    return record['sw'][f'{arm}|{key}']

def pp_keep(records, arm='push', key=KEY):
    return [r for r in records if not sw_point(r, arm, key)['no_op'] and (not lev_ineff(r, arm))]
