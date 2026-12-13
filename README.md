# context-following-interventions

Intervention code for the context-following / knowledge-conflict experiments.

Pools: CounterFact, MQuAKE, TriviaQA, PopQA, cfpara. Models: qwen2.5-7b,
llama-3.1-8b, qwen2.5-instruct, mistral-7b, qwen3-8b-base. Two layer windows
(early / late) per model.

## Contents

~~~
experiments/code/
  CounterFact/  MQuAKE/  TriviaQA/  PopQA/  ParaphraseCF/
      data/                 sampled input JSON (see Data availability)
      <ds>_common.py        constants, EM, ct selection, lift ratio + CI
      <ds>_prep.py          build <ds>_input.json
      <ds>_scan.py          baseline forward pass + greedy decode
      <ds>_intervene.py     push / grad_ct / wu arms
      <ds>_analysis.py      pool filtering, lift ratio, bootstrap CI
  Decouple_push/
      Outside_sup_Apart/CAA/    activation addition
      Outside_sup_Apart/DoLA/   contrastive decoding
      Outside_sup_Apart/ITI/    probe steering
      APC/                      rescue probe
      abcd_collect.py           per-arm diagnostics
  main/
      analysis/
          sham_control.py        norm / dose / KL matched null directions
          unified_canonical.py   cross-dataset table
          re1_analysis.py        permutation test, coupling, flip identity
          f1_f4_analysis.py      z-test, BH-FDR, rank bands
          push_dose/             dose metric + dose ladder
          push_route/            spec audit + top-k / runner-up extraction
          step1_results/         dose_ok on the main pool
      fig_depth_ladder.py
~~~

## Data availability

To ensure exact reproducibility of the results reported in the manuscript, the
pre-processed and stratified sampled datasets (seed=42, n=2000 per dataset) used
in our experiments are provided directly in this repository, under
`experiments/code/<dataset>/data/`, so the scan stage runs without any download.
The analysis layer (`main/analysis/`) reads the per-case scan/intervene JSON that
the scan and intervene stages produce; those artifacts are archived separately.
If you wish to re-generate or expand the datasets
from the original HuggingFace sources, please run `popqa_prep.py` (and the equivalent
scripts for the other datasets). Note that re-generation may yield slight
variations due to upstream dataset updates.

| file | records | note |
|---|---|---|
| `CounterFact/data/cf_input.json` | 14653 | HARD_LOSE + WIN, md5 subject split 60/40 |
| `MQuAKE/data/mquake_input.json` | 11594 | single-hop + multi-hop, cloze form |
| `MQuAKE/data/mquake_input_q.json` | 11594 | question form |
| `MQuAKE/data/mquake_input_qa.json` | 11594 | Q:/A: form |
| `TriviaQA/data/triviaqa_input.json` | 2000 | rc.wikipedia dev, closed-book, seed 42 |
| `PopQA/data/popqa_input.json` | 2000 | test split, stratified by popularity, seed 42 |
| `ParaphraseCF/data/cfpara_input.json` | 3468 | 500 bases x 5-8 paraphrases, same ct |

Not included: `popqa_input_full.json` (4.3 MB, 14267 records), the raw TriviaQA
parquet, and all per-case scan/intervene JSON (several GB). The full variants can be
rebuilt with `--full` on the corresponding prep script.

## Release artifacts

The per-case scan / intervene JSON and the derived analysis tables are published as
release assets:

https://github.com/ZzzzzBbbbb/context-following-interventions/releases/tag/v1.0

| asset | contents | size |
|---|---|---|
| cf_artifacts.tar.gz | CounterFact scan_*, interv_*, results/ | 13 MB |
| mq_artifacts.tar.gz | MQuAKE scan_*, interv_* (3 forms), results/ | 27 MB |
| tqa_artifacts.tar.gz | TriviaQA scan_*, interv_*, results/ | 15 MB |
| popqa_artifacts.tar.gz | PopQA scan_*, interv_*, results/ | 25 MB |
| cfpara_artifacts.tar.gz | cfpara scan_* | 6 MB |
| external_methods.tar.gz | CAA, DoLA, ITI results | 60 MB |
| analysis_outputs.tar.gz | main/analysis JSON and reports | 58 MB |
| SHA256SUMS | checksums for the seven archives | |

Each archive is rooted at the directory it restores into, so unpacking into
`experiments/code/` puts every file back where the code expects it:

~~~
tar -xzf mq_artifacts.tar.gz -C experiments/code/
tar -xzf analysis_outputs.tar.gz -C experiments/code/
sha256sum -c SHA256SUMS
~~~

## Install

~~~
pip install -r requirements.txt
~~~

Python 3.10, fp16, single GPU per run.

## Paths

Three environment variables replace machine-specific paths. Defaults are the
paths the results were produced with.

~~~
CFR_MODEL_ROOT   directory holding model_qwen2.5-7b/, model_llama3.1-8b/,
                 model_qwen2.5-instruct/, model_mistral-7b/, model_qwen3-8b-base/
CFR_POOL_JSON    pool dump used by cf_prep.py
MQUAKE_JSON      MQuAKE-CF-3k-v2.json
~~~

Everything else is resolved relative to the script. The prep scripts are only
needed if you want to rebuild the input JSON; the provided `data/*.json` files are
already in the form the scan scripts read.

## Run order

~~~
cd experiments/code/<ds>
python <ds>_prep.py                       # optional, data/ is already provided
python <ds>_scan.py       --model <model> --gpu 0
python <ds>_intervene.py  --model <model> --gpu 0 --window {early,late}
python <ds>_analysis.py
~~~

TriviaQA uses stage1_prep / stage2_scan / stage3_intervene / stage4_analysis.
MQuAKE and PopQA scan/intervene take the same flags plus --form, --src, --rel.

Stages write, in order:

~~~
<ds>/data/<ds>_input.json
<ds>/scan_<ds>_<model>.json
<ds>/interv_<ds>_<model>_<window>_<split>_<arm>_rel2.0.json
<ds>/results/sup1_<ds>_boot_ci.json
~~~

The analysis layer under main/analysis/ runs on those JSON files without a GPU.

## Methods

push        delta = s * (-grad logit(ft))
grad_ct     delta = s * grad (logit(ct) - logit(ft))
wu          delta = s * W_U[ct] / ||W_U[ct]||
s           = min(T / lev, 1e3),  T = 2 * demand
no_op       |lev| <= 1e-8 or lev < -1e-8

CAA, DoLA and ITI follow the respective papers; the layer buckets, coefficient
grids and probe folds are set as module-level constants in each `*_common.py`.

## License

Apache-2.0, see LICENSE.
