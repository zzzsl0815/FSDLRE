# Exemplar Matching with Structure-Guided Decoding for Few-Shot Document-Level Relation Extraction

Given one or three annotated support documents, the extractor finds directed entity pairs that express a demonstrated relation in a new document. It scores each pair against a relation prototype and individual support pairs. A decoder uses source-calibrated thresholds, two-hop paths, local text patterns and source predicate detectors to select the final triples. Each benchmark uses one checkpoint per seed across both domains and both support sizes.

![Model overview showing how prototype and exemplar scores feed the structure-guided decoder](docs/figures/model-overview.png)

## Results

Relation macro-F1 (%) on the official test episodes, reported as mean ± standard deviation across five training seeds. Both benchmarks use SciERC for cross-domain evaluation.

| Benchmark | In-domain 1-Doc | In-domain 3-Doc | Cross-domain 1-Doc | Cross-domain 3-Doc |
| --- | ---: | ---: | ---: | ---: |
| FREDo | 10.23 ± 0.69 | 11.86 ± 0.44 | 6.72 ± 0.54 | 8.39 ± 0.63 |
| ReFREDo | 18.26 ± 0.36 | 20.02 ± 0.60 | 7.59 ± 0.45 | 9.32 ± 0.48 |

On ReFREDo in-domain 3-Doc, complete matching raises relation-macro AP from **41.72 to 53.90** on query–relation lists containing a gold pair. When both scorers return the same number of pairs for each query and relation, using the full scorer's threshold-derived budget, matching gains **3.76 macro-F1 points** over prototype scoring.

<p><img src="docs/figures/decoding-by-count.png" width="480" alt="Change in false-alarm rate and recall after enabling structural decoding, grouped by number of gold pairs"></p>

On ReFREDo cross-domain 3-Doc, enabling structural decoding lowers the share of absent relations receiving a prediction by **17.14 percentage points** and raises end-to-end macro-F1 from **6.45 to 9.32**. In-domain, false alarms and recall both fall, while macro-F1 rises from **18.76 to 20.02**. Error bars are paired 95% t intervals across five seeds on the fixed official episodes.

## Evaluate the released weights

The repository includes the full **seed 366** checkpoint for each benchmark through Git LFS. Run the commands below from the repository root on a Linux machine with Python 3.11 or 3.12, Git LFS and a CUDA-capable GPU. Install a CUDA build of PyTorch 2.8.0 compatible with your driver.

```bash
git lfs install --local
git lfs pull
python -m pip install -e .
git clone https://github.com/THU-BPM/RAPL.git ../RAPL
git -C ../RAPL checkout 3c64b2c498c89437821eea00a728ee14d441c1cb
python evaluate_checkpoints.py --data ../RAPL
```

The script reads the official documents, relation descriptions and episode indices from the RAPL checkout. On the first run it fits the source-side decoder assets for each frozen checkpoint. Later runs reuse the calibration. It prints each score and writes per-relation TP, FP and FN to `work/released/<benchmark>/s366/full/metrics/full-<domain>-<shots>.json`. Use `--bert /path/to/bert-base-cased` for a local copy of the pretrained model and tokenizer.

To evaluate only ReFREDo in-domain 3-Doc, run

```bash
python evaluate_checkpoints.py --data ../RAPL --benchmark refredo --domain indomain --shots 3
```

The archived **seed 366** ReFREDo scores are **17.97 / 20.82** in-domain and **7.96 / 9.50** cross-domain (1-Doc / 3-Doc). Compare a checkpoint run with these single-seed scores. The table above aggregates seeds 42, 101, 137, 681 and 366.

## Train and evaluate all five seeds

```bash
python reproduce.py --data ../RAPL --output work/five-seed --variants full
```

This trains BERT-base-cased for 7,500 updates per seed and benchmark, selects the checkpoint by source development macro-F1, fits its source calibration and evaluates the four official settings. Training and development use separate article-hash pools within the official relation split. The ReFREDo training pool also excludes the article *Lark Force*, which occurs in the in-domain test data.

The following command reproduces the ReFREDo cumulative ablation in Table 2.

```bash
python reproduce.py --data ../RAPL --benchmark refredo --output work/ablation \
  --variants matching_only threshold_only threshold_A without_B full
```

The configurations add source thresholds, auxiliary supervision, document structure and predicate transfer in order. For the end-to-end structural comparison in Figure 6, the two configurations are `without_PS` and `full`.

The document encoder and prototype implementation build on [RAPL](https://github.com/THU-BPM/RAPL). The upstream license is included in [RAPL-LICENSE](RAPL-LICENSE).
