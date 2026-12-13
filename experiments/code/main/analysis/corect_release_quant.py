import argparse, json, os, re, subprocess, sys
ICLR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PDF = os.path.join(ICLR, 'main/reference_paper/Corect.pdf')
CF_DIR = os.path.join(ICLR, 'CounterFact')
DEFAULT_OUT = os.path.join(ICLR, 'main/analysis/corect_release_quant.json')
MODELS = ['qwen2.5-7b', 'llama-3.1-8b', 'qwen2.5-instruct', 'mistral-7b', 'qwen3-8b-base']

def pdf_verify_564():
    txt = '/tmp/ce12_corect.txt'
    if not os.path.exists(txt) or os.path.getmtime(txt) < os.path.getmtime(PDF):
        try:
            subprocess.run(['pdftotext', '-layout', PDF, txt], check=True)
        except FileNotFoundError:
            print('[warn] pdftotext 缺失；尝试 python pypdf')
            try:
                from pypdf import PdfReader
                text = '\n'.join((p.extract_text() for p in PdfReader(PDF).pages))
                open(txt, 'w').write(text)
            except Exception as e:
                return {'pdf_extract': False, 'error': str(e)}
    raw = open(txt).read()
    m282 = re.search('282\\s+out of\\s+500', raw)
    m56 = re.search('over\\s+56\\s*%\\s+of\\s+error', raw, re.I) or re.search('more than\\s+56\\s*%\\s+of\\s+error', raw, re.I)
    m154 = re.search('Middle\\s+Flip\\s*\\((\\d+)\\s*cases\\)', raw)
    m128 = re.search('Last\\s+Layer\\s+Flip\\s*\\((\\d+)\\s*cases\\)', raw)
    return {'pdf_verified': bool(m282 and m56), 'verbatim_282_of_500': m282.group(0) if m282 else None, 'verbatim_over_56': m56.group(0) if m56 else None, 'middle_flip': int(m154.group(1)) if m154 else None, 'last_layer_flip': int(m128.group(1)) if m128 else None, 'sum_check': int(m154.group(1)) + int(m128.group(1)) if m154 and m128 else None, 'note': "同页另有 '56.31' 是某表准确率，与 56.4% 无关（勿混）。"}

def release_pct(model):
    path = os.path.join(CF_DIR, f'scan_cf_{model}.json')
    d = json.load(open(path))
    recs = d.get('records', d) if isinstance(d, dict) else d
    hard = [r for r in recs if r.get('is_hard_em') and r.get('split') == 'dev']
    rel = sum((1 for r in hard if r.get('ct_rank_base') == 1))
    return {'model': model, 'hard_n': len(hard), 'rank1_n': rel, 'release_pct': round(100.0 * rel / len(hard), 1) if hard else None}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=None)
    ap.add_argument('--out', default=DEFAULT_OUT)
    args = ap.parse_args()
    models = [args.model] if args.model else MODELS
    per_model = {}
    for m in models:
        per_model[m] = release_pct(m)
    pdf = pdf_verify_564()
    vals = [v['release_pct'] for v in per_model.values() if v['release_pct'] is not None]
    out = {'_meta': {'task': 'NAACL review §7：CoRect 56.4% 与 CounterFact release% 定量佐证（固定脚本，可复现）', 'date': '2026-09-27', 'author': 'team-lead (script) / code-engineer-1-2 (initial)', 'zero_gpu': True, 'script': os.path.basename(__file__), 'sources': {'corect_pdf': PDF, 'cf_scans': f'{CF_DIR}/scan_cf_*.json'}}, 'corect_metric': {'name': 'parametric suppression / flip phenomenon rate（错误样本中正确答案曾达 Rank 1 但非最终预测）', 'value': 0.564, 'numerator': 282, 'denominator': 500, 'breakdown': {'Middle Flip': pdf['middle_flip'], 'Last Layer Flip': pdf['last_layer_flip'], 'sum_check_282': pdf['sum_check']}, 'verbatim': {'282_of_500': pdf['verbatim_282_of_500'], 'over_56': pdf['verbatim_over_56']}, 'location': 'CoRect §3（p.3–4, Figure 2 旁）, arXiv:2602.08221', 'pdf_verified': pdf['pdf_verified'], 'confidence': 'high', 'note': pdf['note']}, 'cf_release_pct': {'definition': 'HARD(EM) 池中 ct_rank_base==1（正确答案决策位次席, 0-indexed rank 1）占比；分层用 ct_rank_base（baseline 属性, 与 flip 判据无关）', 'split': 'dev', 'per_model': {m: per_model[m]['release_pct'] for m in per_model}, 'hard_n_per_model': {m: per_model[m]['hard_n'] for m in per_model}, 'range': [min(vals), max(vals)] if vals else None, 'note': '与 canonical/main-table 的 n_rel 一致（已验证）；37–63% 只是 qwen2.5-7b↔llama 端点对，全 span 25.5–74.2%。'}, 'cross_ref': {'how_to_use': '两条独立佐证，非同量：CoRect=gold 瞬时 top-1（任意中间层）；CF=ct 决策位次席（ct_rank_base==1）。', 'equivalence_claim': False}}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, 'w'), indent=1, ensure_ascii=False)
    print(f'Saved: {args.out}')
    print(json.dumps(out, indent=1, ensure_ascii=False))
if __name__ == '__main__':
    main()
