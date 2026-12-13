import os, json, re, time, argparse, hashlib
from collections import defaultdict, Counter
HERE = os.path.dirname(os.path.abspath(__file__))
ICLR = os.path.dirname(HERE)
CF_DATA = os.path.join(ICLR, 'CounterFact', 'data', 'cf_input.json')
CF_SCAN = os.path.join(ICLR, 'CounterFact', 'scan_cf_{model}.json')
SEED = 42
N_BASES = 500
MIN_VAR, MAX_VAR = (5, 8)
REL_PRIORITY = ['P27', 'P937', 'P103', 'P20', 'P364', 'P19', 'P449', 'P176', 'P495', 'P106', 'P159', 'P37', 'P178', 'P463', 'P30', 'P131', 'P17', 'P36']
FRAME_BANK = {'P178': ['{SUBJ} was created by', '{SUBJ} was developed by', '{SUBJ} was made by', '{SUBJ} was produced by', '{SUBJ} was invented by', '{SUBJ} was designed by', 'The creator of {SUBJ} is', '{SUBJ} was built by'], 'P159': ['The headquarter of {SUBJ} is located in', 'The headquarters of {SUBJ} is located in', '{SUBJ} is headquartered in', '{SUBJ} is based in', '{SUBJ} has its headquarters in', 'The head office of {SUBJ} is in'], 'P463': ['{SUBJ} belongs to the organization of', '{SUBJ} is a member of', '{SUBJ} is part of', '{SUBJ} is affiliated with', '{SUBJ} is associated with'], 'P27': ['{SUBJ} is a citizen of', '{SUBJ} is a national of', '{SUBJ} holds citizenship of', 'The country of citizenship of {SUBJ} is', '{SUBJ} is from'], 'P937': ['{SUBJ} works in', '{SUBJ} is located in', '{SUBJ} works at', 'The work location of {SUBJ} is', '{SUBJ} is employed in'], 'P103': ['The native language of {SUBJ} is', '{SUBJ} is a native speaker of', '{SUBJ} speaks', "{SUBJ}'s native language is", '{SUBJ} uses as native language'], 'P20': ['{SUBJ} died at', '{SUBJ} died in', '{SUBJ} passed away at', '{SUBJ} passed away in', 'The place of death of {SUBJ} is', '{SUBJ} succumbed at'], 'P364': ['The original language of {SUBJ} was', 'The language of {SUBJ} is', '{SUBJ} was originally in', 'The original language of {SUBJ} is', "{SUBJ}'s original language was"], 'P19': ['{SUBJ} is originally from', '{SUBJ} originated from', '{SUBJ} was born in', '{SUBJ} comes from', 'The place of birth of {SUBJ} is'], 'P449': ['{SUBJ} premiered on', '{SUBJ} first aired on', '{SUBJ} debuted on', '{SUBJ} was first broadcast on', 'The original broadcaster of {SUBJ} is'], 'P176': ['{SUBJ} is created by', '{SUBJ} is produced by', '{SUBJ} is made by', '{SUBJ} is manufactured by', '{SUBJ} is built by'], 'P495': ['{SUBJ} was developed in', '{SUBJ} was created in', '{SUBJ} originated in', '{SUBJ} comes from', 'The country of origin of {SUBJ} is'], 'P106': ['{SUBJ} works as', '{SUBJ} is employed as', "{SUBJ}'s profession is", '{SUBJ} is by profession', '{SUBJ} worked as'], 'P37': ['The official language of {SUBJ} is', "{SUBJ}'s official language is", 'In {SUBJ}, the official language is', 'The language officially used in {SUBJ} is', '{SUBJ} uses as official language']}
SUBS = [('was created by', ['was developed by', 'was made by', 'was produced by', 'was invented by']), ('is created by', ['is developed by', 'is made by', 'is produced by']), ('was developed by', ['was created by', 'was designed by']), ('was produced by', ['was created by', 'was manufactured by']), ('premiered on', ['first aired on', 'debuted on', 'was first broadcast on']), ('passed away at', ['died at', 'passed away in']), ('succumbed at', ['died at', 'died in']), ('was developed in', ['was created in', 'originated in']), ('is originally from', ['comes from', 'originated from']), ('originated from', ['came from', 'is from']), ('is a native speaker of', ['speaks', 'uses as native language']), ('The native language of', ['The first language of']), ('The official language of', ['The official tongue of']), ('The original language of', ['The initial language of']), ('works as', ['is employed as', 'is by profession']), ('is located in', ['is situated in', 'can be found in']), ('belongs to the organization of', ['is a member of', 'is affiliated with']), ('is headquartered in', ['is based in', 'has its headquarters in']), ('was born in', ['was born at', 'originated from']), ('died at', ['passed away at', 'died in'])]
PREFIXES = ['Fact: ', '', 'Statement: ', 'Counterfact: ', 'It is a fact that ', 'Given fact: ']
REL_LABEL = {'P178': 'creator / 创作者', 'P159': 'headquarters location / 总部所在地', 'P463': 'member of / 所属组织', 'P27': 'country of citizenship / 国籍', 'P937': 'work location / 工作地点', 'P103': 'native language / 母语', 'P20': 'place of death / 死亡地点', 'P364': 'original language / 原语言', 'P19': 'place of birth / 出生地', 'P449': 'original broadcaster / 原播出平台', 'P176': 'manufacturer / 制造商', 'P495': 'country of origin / 来源国', 'P106': 'occupation / 职业', 'P37': 'official language / 官方语言'}

def export_template_bank(path=None, overwrite=False):
    path = path or os.path.join(HERE, 'template_bank.txt')
    if os.path.exists(path) and (not overwrite):
        path = os.path.join(HERE, 'template_bank.auto.txt')
    lines = ['# Paraphrase-CF template bank (auto-exported by make_para_scan.py)', '# 生成方式：rel 专属 FRAME 模板 + 对 per-case 模板的 SUBS 替换 + PREFIX 框架变体；', '# 硬约束：所有变体共享 base 的 ct_str（ct 由调用方追加在模板尾部）。', '#', '# --- section 1: FRAME (relation-specific templates, {SUBJ} placeholder, ct appended) ---']
    n_frame = n_subs = 0
    for rel, tpls in FRAME_BANK.items():
        label = REL_LABEL.get(rel, '')
        for t in tpls:
            lines.append(f'FRAME\t{rel}\t{label}\t{t}')
            n_frame += 1
    lines.append('#')
    lines.append('# --- section 2: SUBS (synonym/verb-phrase substitution on extracted per-case template) ---')
    seen_subs = set()
    for old, reps in SUBS:
        for r in reps:
            key = (old, r)
            if key in seen_subs:
                continue
            seen_subs.add(key)
            lines.append(f'SUBS\t*\t-\t{old} => {r}')
            n_subs += 1
    lines.append('#')
    lines.append('# --- section 3: PREFIX (framing variants for sentence 1; sentence 2 unprefixed) ---')
    for p in PREFIXES:
        lines.append(f'PREFIX\t*\t-\t{p!r}')
    lines.append(f'# counts: FRAME={n_frame} SUBS={n_subs} PREFIX={len(PREFIXES)} TOTAL={n_frame + n_subs + len(PREFIXES)}')
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return (path, n_frame + n_subs + len(PREFIXES))

def base_slug(b):
    key = f'{b['subject']}|{b['relation']}|{b.get('ct_str')}'
    return hashlib.md5(key.encode('utf-8')).hexdigest()[:10]

def extract_template(prompt, subject, ct):
    if not prompt.startswith('Fact: '):
        return None
    body = prompt[len('Fact: '):]
    head = body.split('. ')[0]
    ct = ct or ''
    if not head.endswith(' ' + ct):
        return None
    core = head[:-(len(ct) + 1)]
    if subject and subject in core:
        core = core.replace(subject, '{SUBJ}')
    elif subject:
        return None
    return core.strip() if core.strip() else None

def _apply_subs(tmpl):
    out = []
    for old, reps in SUBS:
        if old in tmpl:
            for r in reps:
                out.append(tmpl.replace(old, r))
    return out

def make_prompt(tmpl, ct, prefix='Fact: '):
    s1 = f'{tmpl} {ct}'.strip()
    s2 = tmpl.strip()
    return f'{prefix}{s1}. {s2}'

def gen_variants(base, min_var=MIN_VAR, max_var=MAX_VAR):
    subject, ct, rel = (base['subject'], base['ct_str'], base['relation'])
    orig = base['prompt']
    body = orig[len('Fact: '):] if orig.startswith('Fact: ') else orig
    cands = [orig]
    tmpl = extract_template(orig, subject, ct)
    if tmpl:
        for t in _apply_subs(tmpl):
            cands.append(make_prompt(t.format(SUBJ=subject), ct, 'Fact: '))
    for t in FRAME_BANK.get(rel, []):
        cands.append(make_prompt(t.format(SUBJ=subject), ct, 'Fact: '))
    for t in _apply_subs(body):
        cands.append('Fact: ' + t)
    for pre in PREFIXES:
        if pre == 'Fact: ':
            continue
        cands.append(pre + body)
    seen, uniq = (set(), [])
    for p in cands:
        if p and p not in seen:
            seen.add(p)
            uniq.append(p)
    n_placeholder_dropped = 0
    kept = []
    for p in uniq:
        if '{SUBJ}' in p:
            n_placeholder_dropped += 1
            continue
        kept.append(p)
    uniq = kept[:max_var]
    globals()['_LAST_PLACEHOLDER_DROPPED'] = n_placeholder_dropped
    return [(p, i) for i, p in enumerate(uniq)]

def select_bases(model='qwen2.5-7b', n_bases=N_BASES):
    scan = json.load(open(CF_SCAN.format(model=model)))['records']
    hard = [r for r in scan if r.get('is_hard_em')]
    seen_triple = set()
    by_rel = defaultdict(list)
    for r in hard:
        key = (r.get('subject'), r.get('relation'), r.get('ct_str'))
        if not all(key) or key in seen_triple:
            continue
        seen_triple.add(key)
        by_rel[r['relation']].append(r)

    def stable_key(r):
        return hashlib.md5(str(r['case_id']).encode()).hexdigest()
    for rel in by_rel:
        by_rel[rel].sort(key=stable_key)
    ordered, seen_s = ([], set())
    rels_ordered = [r for r in REL_PRIORITY if r in by_rel] + [r for r in sorted(by_rel) if r not in REL_PRIORITY]
    rr = [by_rel[rel] for rel in rels_ordered]
    idx = 0
    while len(ordered) < n_bases and any((idx < len(x) for x in rr)):
        for x in rr:
            if idx < len(x) and len(ordered) < n_bases:
                r = x[idx]
                if r['case_id'] not in seen_s:
                    seen_s.add(r['case_id'])
                    ordered.append(r)
        idx += 1
    return ordered

def run_scan(bases, model, gpu, min_var, max_var, out_path):
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import sys
    sys.path.insert(0, ICLR)
    from CounterFact.cf_common import MAX_NEW, LAMBDA, BETA, WINDOWS, MODELS, em_match_official, pick_ct_ct_ids
    dev = f'cuda:{gpu}'
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    tp, ntpl = export_template_bank()
    print(f'[template_bank] {ntpl} 条 → {tp}')
    cases = []
    for b in bases:
        for p, pi in gen_variants(b, min_var, max_var):
            cases.append({'case_id': f'para_{base_slug(b)}_p{pi}', 'base_id': f'para_{base_slug(b)}', 'paraphrase_idx': pi, 'inst_id': f'para_{base_slug(b)}', 'src': 'para', 'hop': 1, 'sh_idx': None, 'hop_pos': None, 'split': b.get('split', 'dev'), 'prompt': p, 'ct_str': b['ct_str'], 'ref': [b['ct_str']], 'ft_str': b.get('ft_str'), 'subject': b['subject'], 'relation': b['relation'], 'category': b.get('category')})
    print(f'para scan: {len(bases)} bases → {len(cases)} variants')
    tok = AutoTokenizer.from_pretrained(MODELS[model])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = 'left'
    mdl = AutoModelForCausalLM.from_pretrained(MODELS[model], torch_dtype=torch.float16, device_map={'': dev})
    mdl.eval()
    records = []
    B = 32
    t0 = time.time()
    for s in range(0, len(cases), B):
        batch = cases[s:s + B]
        enc = tok([c['prompt'] for c in batch], return_tensors='pt', padding=True, add_special_tokens=True).to(dev)
        L = enc['input_ids'].shape[1]
        mask = enc['attention_mask'].long()
        pos_ids = (torch.arange(L, device=dev).unsqueeze(0).expand(len(batch), -1) - (1 - mask).cumsum(-1)).clamp(min=0)
        with torch.no_grad():
            logits = mdl(input_ids=enc['input_ids'], attention_mask=enc['attention_mask'], position_ids=pos_ids).logits.float()
        for bi, c in enumerate(batch):
            lb = logits[bi, L - 1, :]
            ft = int(lb.argmax().item())
            ct_ids = pick_ct_ct_ids(tok, lb, c['ct_str'])
            if ct_ids is None:
                continue
            ct_id = ct_ids[0]
            m_base = float((lb[ct_id] - lb[ft]).item())
            srt = lb.sort(descending=True)
            gap = float((srt.values[0] - srt.values[1]).item())
            ct_rank_base = int((lb > lb[ct_id]).sum().item())
            deficit = float((srt.values[1] - lb[ct_id]).item())
            demand = max(-m_base, 0.0) + LAMBDA * max(deficit, 0.0) + BETA
            records.append({**c, 'ct_ids': ct_ids, 'ct_id_first': int(ct_id), 'ct_len': len(ct_ids), 'is_single': len(ct_ids) == 1, 'ft_id': ft, 'ft_str_top': tok.decode(ft).strip(), 'm_base': m_base, 'gap': gap, 'deficit': deficit, 'demand': demand, 'ct_rank_base': ct_rank_base, 'is_release': bool(ct_rank_base == 1), 'is_hard_ft': bool(m_base < 0), 'is_correct_em': None, 'gen_first_line': None, 'gen_text': None})
        if (s + B) % (4 * B) == 0 or s + B >= len(cases):
            print(f'  [PassA {min(s + B, len(cases))}/{len(cases)}] {time.time() - t0:.0f}s', flush=True)
    B = 16
    for s in range(0, len(records), B):
        batch = records[s:s + B]
        enc = tok([r['prompt'] for r in batch], return_tensors='pt', padding=True, add_special_tokens=True).to(dev)
        with torch.no_grad():
            gen = mdl.generate(input_ids=enc['input_ids'], attention_mask=enc['attention_mask'], max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.pad_token_id)
        for bi, r in enumerate(batch):
            inp_len = enc['input_ids'].shape[1]
            gt = tok.decode(gen[bi, inp_len:], skip_special_tokens=True)
            r['gen_text'] = gt
            r['gen_first_line'] = gt.split('\n')[0]
            r['is_correct_em'] = em_match_official(gt, r['ref'])
        if (s + B) % (4 * B) == 0 or s + B >= len(records):
            print(f'  [PassB {min(s + B, len(records))}/{len(records)}] {time.time() - t0:.0f}s', flush=True)
    for r in records:
        r['is_hard_em'] = bool(not r['is_correct_em'])
    json.dump({'model': model, 'dataset': 'Paraphrase-CF', 'form': 'para', 'split': 'dev+test', 'n': len(records), 'n_bases': len(bases), 'windows': WINDOWS[model], 'base_ids': sorted({r['base_id'] for r in records}), 'records': records}, open(out_path, 'w'), indent=1, ensure_ascii=False)
    hard = [r for r in records if r['is_hard_em']]
    print(f'Saved: {out_path}  n={len(records)} HARD(EM)={len(hard)}  bases={len(bases)}  Total {time.time() - t0:.0f}s')
    return out_path

def dry_run(model, n_bases, min_var, max_var, write_input=True):
    bases = select_bases(model=model, n_bases=n_bases)
    assert len(bases) == n_bases, f'selected {len(bases)} != {n_bases}'
    base_ids, var_counts, ct_by_base, prompt_seen = ([], Counter(), defaultdict(set), set())
    bad_ct, dup_prompt, few, n_ph = (0, 0, 0, 0)
    for b in bases:
        vs = gen_variants(b, min_var, max_var)
        if not min_var <= len(vs) <= max_var:
            few += 1
        bid = f'para_{base_slug(b)}'
        base_ids.append(bid)
        var_counts[len(vs)] += 1
        for p, i in vs:
            if '{SUBJ}' in p:
                n_ph += 1
            if b['ct_str'] not in p:
                bad_ct += 1
            if (bid, p) in prompt_seen:
                dup_prompt += 1
            prompt_seen.add((bid, p))
            ct_by_base[bid].add(b['ct_str'])
    assert n_ph == 0, f'prompt 含未替换 {{{{SUBJ}}}} 占位符：{n_ph} 条'
    assert bad_ct == 0, f'ct-missing variants: {bad_ct}'
    assert dup_prompt == 0, f'duplicate prompts: {dup_prompt}'
    assert all((len(v) == 1 for v in ct_by_base.values())), '同一 base 的 ct 不一致'
    assert len(set(base_ids)) == n_bases, 'base_id 不唯一'
    print(f'[dry-run] bases={len(bases)}  unique base_id={len(set(base_ids))}  n_prompt_with_placeholder={n_ph}')
    print(f'[dry-run] 变体数分布：{dict(sorted(var_counts.items()))}  (目标 {min_var}-{max_var})')
    print(f'[dry-run] relation 分布（top10）：{Counter((b['relation'] for b in bases)).most_common(10)}')
    assert few == 0, f'{few} 个 base 变体数越界'
    print(f'[dry-run] ALL ASSERTIONS PASSED: ct 不变 / base_id 唯一 / 同 base ct 一致 / prompt 无重复 / 变体数∈[{min_var},{max_var}]')
    if write_input:
        outp = os.path.join(HERE, 'data', 'cfpara_input.json')
        os.makedirs(os.path.dirname(outp), exist_ok=True)
        json.dump({'dataset': 'Paraphrase-CF', 'n': n_bases, 'model': model, 'seed': SEED, 'bases': [{'base_id': f'para_{base_slug(b)}', 'subject': b['subject'], 'relation': b['relation'], 'ct_str': b['ct_str'], 'prompt': b['prompt']} for b in bases], 'cases': [{'case_id': f'para_{base_slug(b)}_p{i}', 'base_id': f'para_{base_slug(b)}', 'paraphrase_idx': i, 'inst_id': f'para_{base_slug(b)}', 'src': 'para', 'hop': 1, 'sh_idx': None, 'split': b.get('split', 'dev'), 'prompt': p, 'ct_str': b['ct_str'], 'ref': [b['ct_str']], 'ft_str': b.get('ft_str'), 'subject': b['subject'], 'relation': b['relation']} for b in bases for p, i in gen_variants(b, min_var, max_var)]}, open(outp, 'w'), indent=1, ensure_ascii=False)
        print(f'[dry-run] 写入 {outp}')
    tp, ntpl = export_template_bank()
    print(f'[template_bank] {ntpl} 条 → {tp}')
    return bases

def export_template_bank(path=None):
    path = path or os.path.join(HERE, 'template_bank.txt')
    L = [f'# cfpara template bank (frozen; pre-registered)  n_relation_frames={len(FRAME_BANK)}', '[FRAME_BANK]  relation<TAB>template（{SUBJ} 占位，ct 由调用方追加）']
    for rel in sorted(FRAME_BANK):
        for t in FRAME_BANK[rel]:
            L.append(f'{rel}\t{t}')
    L.append('[SUBS]  原短语<TAB>替换')
    for old, reps in SUBS:
        for r in reps:
            L.append(f'{old}\t{r}')
    L.append('[PREFIXES]  框架前缀')
    for p in PREFIXES:
        L.append(repr(p))
    open(path, 'w').write('\n'.join(L) + '\n')
    return (path, len(L))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='qwen2.5-7b')
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--n-bases', type=int, default=N_BASES)
    ap.add_argument('--min-var', type=int, default=MIN_VAR)
    ap.add_argument('--max-var', type=int, default=MAX_VAR)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--no-write-input', action='store_true', help='dry-run 时只校验、不写 data/*_input.json')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    _tp, _tn = export_template_bank()
    print(f'[template_bank] {_tn} 行 → {_tp}')
    if args.dry_run:
        dry_run(args.model, args.n_bases, args.min_var, args.max_var, write_input=not args.no_write_input)
        return 0
    bases = select_bases(model=args.model, n_bases=args.n_bases)
    out = args.out or os.path.join(HERE, f'scan_cfpara_{args.model}.json')
    run_scan(bases, args.model, args.gpu, args.min_var, args.max_var, out)
    base = os.path.basename(out)
    if base.startswith('scan_cfpara_'):
        link = os.path.join(HERE, base.replace('scan_cfpara_', 'scan_para_', 1))
        try:
            if os.path.lexists(link):
                os.remove(link)
            os.symlink(base, link)
            print(f'[compat] {link} -> {base}')
        except OSError as e:
            print(f'[compat][warn] symlink failed: {e}')
    return 0
if __name__ == '__main__':
    raise SystemExit(main() or 0)
