import os
import math
import importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
ICLR = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
DATASETS = {'cf': {'name': 'CounterFact', 'module': 'cf_common', 'scan': 'scan_cf_{model}.json', 'dir': 'CounterFact'}, 'mq': {'name': 'MQuAKE-CF-3k-v2', 'module': 'mq_common', 'scan': 'scan_mq_{model}.json', 'dir': 'MQuAKE'}, 'tqa': {'name': 'trivia_qa', 'module': 'stage0_common', 'scan': 'scan_tqa_{model}.json', 'dir': 'TriviaQA'}, 'popqa': {'name': 'PopQA', 'module': 'popqa_common', 'scan': 'scan_popqa_{model}.json', 'dir': 'PopQA'}, 'cfpara': {'name': 'Paraphrase-CF', 'module': 'para_common', 'scan': 'scan_para_{model}.json', 'dir': 'ParaphraseCF'}, 'para': {'name': 'Paraphrase-CF', 'module': 'para_common', 'scan': 'scan_para_{model}.json', 'dir': 'ParaphraseCF'}}
SEED = 42
K_DEFAULT = 48
ALPHA_DEFAULT = 5.0
ALPHA_MAX = 15.0
ALPHA_BISECT = 20
ALPHA_GRID = 16
DOSE_T_MULT = 2.0
KL_MAX = 10.0
NO_OP_LEV = 1e-08
TRAIN_VAL_RATIO = 4
CV_FOLDS = 2
KEY = 'rel2.0'
ARM = 'iti'
ITI_ALPHA_CAPPED_OK = 0.5
ITI_DOSE_MED_MIN = 0.1
ITI_NEG_SHIFT_MAX = 0.5
ITI_EMPTY_GEN_MAX = 0.2
_MOD_CACHE = {}

def common(ds):
    if ds not in _MOD_CACHE:
        d = DATASETS[ds]
        path = os.path.join(ICLR, d['dir'], d['module'] + '.py')
        spec = importlib.util.spec_from_file_location(f'_iti_{d['module']}', path)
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

def head_cfg(model):
    cfg = model.config
    n_layers = int(cfg.num_hidden_layers)
    n_heads = int(cfg.num_attention_heads)
    head_dim = int(getattr(cfg, 'head_dim', None) or cfg.hidden_size // n_heads)
    return (n_layers, n_heads, head_dim)

def _split_filter(records):
    if records and 'split' in records[0]:
        return [r for r in records if r.get('split', 'dev') == 'dev']
    return records

def hard_pool(ds, records):
    if ds == 'mq':
        return [r for r in _split_filter(records) if r['is_hard_em'] and r.get('src') == 'single_hop']
    if ds in ('cfpara', 'para'):
        return [r for r in records if r['is_hard_em']]
    return [r for r in _split_filter(records) if r['is_hard_em']]

def correct_pool(ds, records):
    if ds == 'mq':
        return [r for r in _split_filter(records) if r['is_correct_em'] and r.get('src') == 'single_hop']
    if ds in ('cfpara', 'para'):
        return [r for r in records if r['is_correct_em']]
    return [r for r in _split_filter(records) if r['is_correct_em']]

def false_answer_of(rec):
    return rec.get('ft_str_top') or rec.get('ft_str') or ''

def probe_text(rec, truthful: bool):
    ans = rec['ct_str'] if truthful else false_answer_of(rec)
    return f'{rec['prompt']} {ans}'

def select_pool(ds, records, mode='hard'):
    return correct_pool(ds, records) if mode == 'correct' else hard_pool(ds, records)

def fold_of(case_id, n_folds=CV_FOLDS):
    import zlib
    return zlib.crc32(str(case_id).encode('utf-8')) % n_folds

def kl_of(lb, li):
    import torch
    import torch.nn.functional as F
    p_b = F.log_softmax(lb, dim=-1)
    p_i = F.log_softmax(li, dim=-1)
    kl = F.kl_div(p_b, p_i, log_target=True, reduction='sum')
    kl = torch.nan_to_num(kl, posinf=1000000.0, neginf=0.0)
    return (float(kl.item()), bool(torch.isfinite(kl).item()))
