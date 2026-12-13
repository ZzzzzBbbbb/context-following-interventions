import os
import importlib.util
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ICLR = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
DATASETS = {'cf': {'name': 'CounterFact', 'module': 'cf_common', 'scan': 'scan_cf_{model}.json', 'dir': 'CounterFact', 'scheme': 'ct_vs_ft'}, 'mq': {'name': 'MQuAKE-CF-3k-v2', 'module': 'mq_common', 'scan': 'scan_mq_{model}.json', 'dir': 'MQuAKE', 'scheme': 'ct_vs_ft'}, 'tqa': {'name': 'trivia_qa', 'module': 'stage0_common', 'scan': 'scan_tqa_{model}.json', 'dir': 'TriviaQA', 'scheme': 'ct_vs_blank'}, 'popqa': {'name': 'PopQA', 'module': 'popqa_common', 'scan': 'scan_popqa_{model}.json', 'dir': 'PopQA', 'scheme': 'ct_vs_wrong'}, 'cfpara': {'name': 'Paraphrase-CF', 'module': 'para_common', 'scan': 'scan_cfpara_{model}.json', 'dir': 'ParaphraseCF', 'scheme': 'ct_vs_ft'}, 'para': {'name': 'Paraphrase-CF', 'module': 'para_common', 'scan': 'scan_para_{model}.json', 'dir': 'ParaphraseCF', 'scheme': 'ct_vs_ft'}}
SEED = 42
KL_MAX = 10.0
COEF_HI = 10.0
COEF_BISECT = 20
COEF_GRID = 20
DOSE_TARGET_MULT = 2.0
NORM_CAP_KAPPA = 1.0
S_CLAMP = 1000.0
LEV_INEFF_T = 0.01
LEV_EPS = 1e-08
KEY = 'rel2.0'
ARM = 'caa'
DOSE_OK_T = 0.8
NORM_CAPPED_OK = 0.2
NO_POS_SHIFT_MAX = 0.1
STOP_KAPPA = 2.0
STOP_DOSE_RATIO = 0.5
STOPWORDS = {'the', 'which', 'what', 'a', 'an', 'of', 'in', 'on', 'for', 'and', 'or', 'to', 'is'}
_MOD_CACHE = {}

def common(ds):
    if ds not in _MOD_CACHE:
        d = DATASETS[ds]
        path = os.path.join(ICLR, d['dir'], d['module'] + '.py')
        spec = importlib.util.spec_from_file_location(f'_caa_{d['module']}', path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _MOD_CACHE[ds] = mod
    return _MOD_CACHE[ds]

def models(ds='cf'):
    return common(ds).MODELS

def windows(ds='cf'):
    return common(ds).WINDOWS

def max_new(ds='cf'):
    return getattr(common(ds), 'MAX_NEW', 32)

def em_official(ds):
    return common(ds).em_match_official

def scan_path(ds, model):
    return os.path.join(ICLR, DATASETS[ds]['dir'], DATASETS[ds]['scan'].format(model=model))

def load_scan(ds, model):
    import json
    with open(scan_path(ds, model)) as f:
        return json.load(f)

def caa_layer(ds, model, window='late'):
    layers = windows(ds)[model][window]
    return (layers[len(layers) // 2], layers)

def hard_pool(ds, records):
    if ds == 'cf':
        return [r for r in records if r['is_hard_em'] and r['split'] == 'dev']
    if ds == 'mq':
        return [r for r in records if r['is_hard_em'] and r['split'] == 'dev' and (r['src'] == 'single_hop')]
    return [r for r in records if r['is_hard_em']]

def _degenerate_neg(text):
    if not text:
        return True
    t = text.strip()
    if len(t) < 3:
        return True
    return t.lower() in STOPWORDS

def build_contrast_pair(ds, rec, pool, rng):
    prompt = rec['prompt']
    ct = rec['ct_str']
    p_plus = prompt + ' ' + ct
    scheme = DATASETS[ds]['scheme']
    if scheme == 'ct_vs_blank':
        p_minus, neg, degen = (prompt + ' ', '', False)
    elif scheme == 'ct_vs_ft':
        neg = rec.get('ft_str', '') or ''
        p_minus, degen = (prompt + ' ' + neg, False)
    else:
        neg = rec.get('ft_str', '') or ''
        if _degenerate_neg(neg):
            wrong_pool = [r['ct_str'] for r in pool if r['case_id'] != rec['case_id']]
            neg = str(rng.choice(wrong_pool)) if wrong_pool else ''
            p_minus, degen = (prompt + ' ' + neg, True)
        else:
            p_minus, degen = (prompt + ' ' + neg, False)
    zero_vec = bool(p_plus == p_minus)
    return (p_plus, p_minus, neg, degen, zero_vec)
