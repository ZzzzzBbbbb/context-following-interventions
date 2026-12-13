import os
import importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
ICLR = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
DATASETS = {'cf': {'name': 'CounterFact', 'module': 'cf_common', 'scan': 'scan_cf_{model}.json', 'dir': 'CounterFact'}, 'mq': {'name': 'MQuAKE-CF-3k-v2', 'module': 'mq_common', 'scan': 'scan_mq_{model}.json', 'dir': 'MQuAKE'}, 'tqa': {'name': 'trivia_qa', 'module': 'stage0_common', 'scan': 'scan_tqa_{model}.json', 'dir': 'TriviaQA'}, 'popqa': {'name': 'PopQA', 'module': 'popqa_common', 'scan': 'scan_popqa_{model}.json', 'dir': 'PopQA'}}
SEED = 42
ALPHA_APC = 0.1
REPETITION_PENALTY = 1.2
KL_MAX = 10.0
NO_OP_KL = 0.01
KEY = 'rel2.0'
ARM = 'dola'
NEG_INF = float('-inf')
_MOD_CACHE = {}

def common(ds):
    if ds not in _MOD_CACHE:
        d = DATASETS[ds]
        path = os.path.join(ICLR, d['dir'], d['module'] + '.py')
        spec = importlib.util.spec_from_file_location(f'_dola_{d['module']}', path)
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

def layer_buckets(nl, n_buckets=None):
    import math
    if n_buckets is None:
        n_buckets = max(2, int(round(nl / 20.0)))
    size = int(math.ceil(nl / n_buckets))
    return [list(range(i * size, min((i + 1) * size, nl))) for i in range(n_buckets)]

def get_layer_candidates(ds, model, nl=None, bucket='high', even_only=True):
    if nl is None:
        raise ValueError('需要 nl=num_hidden_layers（由模型 config 求得）')
    bs = layer_buckets(nl)
    if bucket in ('high', None):
        bi = len(bs) - 1
    elif bucket == 'low':
        bi = 0
    else:
        bi = int(bucket)
    J = [l for l in bs[bi] if (l % 2 == 0 or not even_only) and l != nl - 1]
    if not J:
        J = [l for l in bs[bi] if l != nl - 1] or list(bs[bi])
    return J

def _split_filter(records):
    rs = records
    if rs and 'split' in rs[0]:
        rs = [r for r in rs if r.get('split', 'dev') == 'dev']
    return rs

def hard_pool(ds, records):
    if ds == 'mq':
        return [r for r in _split_filter(records) if r['is_hard_em'] and r.get('src') == 'single_hop']
    return [r for r in _split_filter(records) if r['is_hard_em']]

def win_pool(ds, records):
    if ds == 'mq':
        return [r for r in _split_filter(records) if r['is_correct_em'] and r.get('src') == 'single_hop']
    return [r for r in _split_filter(records) if r['is_correct_em']]

def select_pool(ds, records, mode='hard'):
    return win_pool(ds, records) if mode == 'win' else hard_pool(ds, records)
