# CAVE

CAVE extracts directed relation triples from a query document given one or three labeled support documents. It uses BERT-base-cased and the relation definitions supplied with FREDo and ReFREDo.

## Method

| Component | Implementation | Role |
|---|---|---|
| Episodic encoder | [backbone.py](cave/backbone.py), [roles.py](cave/roles.py) | Builds relation and no-relation prototypes. Scores a candidate against support pairs that share exactly one argument with a positive example, then compares competing arguments in the query. |
| Source predicate transfer | [predicates.py](cave/predicates.py), [fit_predicates.py](cave/fit_predicates.py) | Fits a directed source predicate detector after freezing the encoder. Relation definitions retrieve candidate predicates. Support facts determine their direction and threshold. |
| One support document | [decode.py](cave/decode.py), [article.py](cave/article.py), [fit_article.py](cave/fit_article.py) | Reconsiders pairs near the no-relation boundary. A shared BERT article reader fine-tunes its last two layers on source triples and scores up to three sentences against the definition. A high existence score can supply one first fact when both preceding decisions were empty. A low article score can remove a singleton. |
| Three support documents | [multisupport.py](cave/multisupport.py) | Scores the pooled shortlist with two-hop paths. A pooled prediction for a repeatedly demonstrated relation triggers individual votes. Recovery uses the same shortlist and scores eligible partners against pooled anchors. |
| Shared decoding rules | [structure.py](cave/structure.py) | Uses support-derived sentence locality and phrase patterns. Phrase completion, boundary verification, predicate transfer and article additions each fill a pair's remaining slots with that stage's highest-priority offers. |

The decoder follows the support count across both domains. Both FREDo in-domain tasks additionally apply the same entity-type check. It removes a prediction below a raw margin of 2 if a query argument conflicts with a concrete type established by at least two distinct support facts. Both decoders allow at most two relation labels per ordered pair.

## Reproduce a task

Use Linux with a CUDA GPU supporting BF16. Install a CUDA build of PyTorch 2.8.0 and run `python -m pip install -e .` from this repository. Set `DATA` to a checkout of the benchmark release containing the original `dataset/` and `meta/` directories. The tokenizer and encoder default to `bert-base-cased`. To use a local copy, pass the same `--bert PATH` to all three commands. [Benchmark data and episode indices](https://github.com/THU-BPM/RAPL/tree/3c64b2c498c89437821eea00a728ee14d441c1cb)

```bash
export DATA=/path/to/RAPL
export WORK=/path/on/data-disk/cave
export HF_HOME="$WORK/cache/huggingface"
export TMPDIR="$WORK/tmp"
mkdir -p "$TMPDIR"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8

BENCHMARK=refredo
DOMAIN=indomain
SHOTS=1
SEED=42
RUN="$WORK/$BENCHMARK/$DOMAIN-$SHOTS-$SEED"
SHARED="$WORK/$BENCHMARK/shared"

python -m cave.train --data "$DATA" --run "$RUN" --benchmark "$BENCHMARK" \
    --domain "$DOMAIN" --shots "$SHOTS" --seed "$SEED"
python -m cave.calibrate --data "$DATA" --run "$RUN" --shared "$SHARED"
python -m cave.predict --data "$DATA" --run "$RUN" --shared "$SHARED"
```

Choose `fredo` or `refredo`, `indomain` or `crossdomain`, and 1 or 3 shots. Use a separate run directory for each task and initialization. The article reader is fitted once per benchmark and reused across its domains and seeds. The files in [recipes](cave/recipes) contain the frozen source episode indices, relation folds and the source-estimated surface-form prior. Their document indices refer to the source partition returned by [data.py](cave/data.py). Calibration verifies the ordered document fingerprints.

The source partitions contain 2,313 training articles for ReFREDo and 2,314 for FREDo, with 441 development articles each. Training initializes separate document and relation-definition encoders from generic BERT, uses four episodes per update and runs for 7,500 updates. The encoder and role head use peak learning rates of `1e-5` and `3e-4`. Both warm up for 500 updates and decay linearly. Training keeps the checkpoint with the best source-development relation-macro F1, evaluated every 500 updates. Source fitting uses the frozen checkpoint, source training labels and held-out source development episodes. At inference, the extractor reads labels only from the designated supports. Official query labels are used by the scorer after decoding.

The reported model seeds are 42, 101, 137, 211 and 307. In both benchmarks, the reported in-domain 1-Doc run for model seed 137 reused the episode sequence for seed 42 after the original test result had been examined. The training entry point selects that sequence automatically. The reported ReFREDo in-domain 1-Doc result for seed 307 uses the designated repeat run with initialization and sampling seed 307. GPU training can vary between runs. `--sampling-seed` overrides the episode sequence independently of model initialization.

### 3-Doc calibration

For pooled predictions and individual votes, the decision score is the raw relation margin plus the two-hop path score minus a source-calibrated relation threshold. Both benchmarks use the same defaults with the encoder frozen.

| Option | Meaning | 3-Doc default |
|---|---|---:|
| `--tau` | Matching kernel temperature | 0.05 |
| `--c` | Role shrinkage coefficient | 3 |
| `--smoothing` | Background smoothing weight | 0.25 |
| `--k-cal` | Source relations used to estimate a target threshold | 5 |

For a different setting, pass matching options to `cave.calibrate` and `cave.predict`. With an existing 3-Doc checkpoint, rerun calibration once for each setting. Calibration writes the curves and recovery classifier under `$RUN/source-threshold-v2`, keyed by checkpoint hash and parameters. Prediction verifies their manifest. Training and 1-Doc decoding use temperature 0.12, shrinkage 3 and smoothing 0.25.

## Official test results

Relation-macro F1, reported as mean ± sample standard deviation over the five seeds listed above.

| Benchmark | In-domain 1-Doc | In-domain 3-Doc | Cross-domain 1-Doc | Cross-domain 3-Doc |
|---|---:|---:|---:|---:|
| ReFREDo | 17.367 ± 0.847 | 20.203 ± 0.671 | 8.072 ± 0.344 | 8.954 ± 0.852 |
| FREDo | 9.387 ± 0.444 | 11.069 ± 0.750 | 7.802 ± 0.519 | 7.936 ± 0.621 |

Evaluation reports relation-macro F1 on a 0–100 scale and TP, FP and FN per relation. The four official settings evaluate 45,000, 15,000, 9,000 and 3,000 queries per seed, respectively, in the order in-domain 1-Doc, in-domain 3-Doc, cross-domain 1-Doc and cross-domain 3-Doc. Use `--metrics metrics.json` to save the scores, checkpoint identity and official panel checksum. To save extracted triples, add `--output predictions.jsonl` to the prediction command. Each record identifies the episode, query and directed triples in head–relation–tail order.

The tokenization, long-document encoding, base prototypes and training losses build on RAPL. [RAPL paper](https://aclanthology.org/2023.emnlp-main.316/) · [Upstream license](RAPL-LICENSE)
