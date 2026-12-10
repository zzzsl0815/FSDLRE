"""Reproduce the five-seed main experiments and the paired ReFREDo ablations."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from cave.configuration import DEFAULT_ABLATIONS, Ablation


def run(module, *arguments):
    subprocess.run(
        [sys.executable, "-m", "cave." + module, *map(str, arguments)],
        check=True, cwd=Path(__file__).resolve().parent,
    )


def reproduce(args, benchmark, seed):
    seed_dir = args.output / benchmark / f"s{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    common = ("--data", args.data, "--bert", args.bert)
    configured = Ablation.load_variants(args.config)
    selected = (args.variants or configured) if benchmark == "refredo" else ("full",)
    conditions = {}
    for name in selected:
        if name not in configured or Path(name).name != name or name in ("", ".", ".."):
            raise ValueError(f"Invalid variant {name!r} in {args.config}")
        training_variant = "full" if configured[name].source_supervision else "without_A"
        conditions.setdefault(training_variant, []).append(name)
    for training_variant, variants in conditions.items():
        checkpoint = seed_dir / training_variant
        if args.stage in ("all", "train"):
            if checkpoint.exists():
                raise FileExistsError(f"{checkpoint} exists; select the calibrate or evaluate stage to reuse it")
            with TemporaryDirectory(dir=seed_dir) as tmp:
                fitted = Path(tmp) / "fit"
                run("train", *common, "--run", fitted, "--benchmark", benchmark,
                    "--seed", seed, "--config", args.config, "--variant", variants[0])
                fitted.rename(checkpoint)
        if args.stage in ("all", "calibrate") and any(configured[v].uses_source_assets for v in variants):
            run("calibrate", *common, "--run", checkpoint)
        if args.stage in ("all", "evaluate"):
            for variant in variants:
                evaluate(common, checkpoint, checkpoint, args.config, variant)


def evaluate(common, checkpoint, assets_dir, config, variant,
             domains=("indomain", "crossdomain"), shots=(1, 3)):
    metrics = assets_dir / "metrics"
    metrics.mkdir(parents=True, exist_ok=True)
    for domain in domains:
        for count in shots:
            filename = f"{variant}-{domain}-{count}.json"
            with TemporaryDirectory(dir=metrics) as tmp:
                result = Path(tmp) / filename
                run("predict", *common, "--run", checkpoint, "--assets-dir", assets_dir,
                    "--domain", domain, "--shots", count, "--config", config,
                    "--variant", variant, "--metrics", result)
                result.replace(metrics / filename)


def prepare_environment(output):
    cache = output / "cache"
    temp = output / "tmp"
    temp.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        PYTHONHASHSEED="0", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2",
        CUBLAS_WORKSPACE_CONFIG=":4096:8", TOKENIZERS_PARALLELISM="false", TMPDIR=str(temp),
    )
    os.environ.setdefault("HF_HOME", str(cache / "huggingface"))
    os.environ.setdefault("CUDA_CACHE_PATH", str(cache / "cuda"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="RAPL checkout with dataset/ and meta/")
    parser.add_argument("--output", type=Path, required=True, help="Experiment directory on the data disk")
    parser.add_argument("--bert", default="bert-base-cased", help="Pretrained BERT path or model identifier")
    parser.add_argument("--benchmark", choices=("refredo", "fredo"), help="Default: both benchmarks")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 137, 681, 366])
    parser.add_argument("--stage", choices=("all", "train", "calibrate", "evaluate"), default="all")
    parser.add_argument("--config", type=Path, default=DEFAULT_ABLATIONS, help="Named ablation settings")
    parser.add_argument("--variants", nargs="+", help="ReFREDo variants (default: all configured variants)")
    args = parser.parse_args()
    args.data = args.data.resolve()
    args.output = args.output.resolve()
    args.config = args.config.resolve()
    if Path(args.bert).exists():
        args.bert = str(Path(args.bert).resolve())
    os.chdir(Path(__file__).resolve().parent)
    prepare_environment(args.output)
    for benchmark in ((args.benchmark,) if args.benchmark else ("refredo", "fredo")):
        for seed in args.seeds:
            reproduce(args, benchmark, seed)


if __name__ == "__main__":
    main()
