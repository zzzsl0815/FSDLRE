"""Evaluate the released seed-366 weights on the official FREDo and ReFREDo episodes."""

import argparse
import json
from pathlib import Path

from reproduce import DEFAULT_ABLATIONS, evaluate, prepare_environment, run

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="RAPL checkout containing dataset/ and meta/")
    parser.add_argument("--output", type=Path, default=Path("work/released"), help="Calibration and metrics directory")
    parser.add_argument("--benchmark", choices=("fredo", "refredo"), help="Default: both benchmarks")
    parser.add_argument("--domain", choices=("indomain", "crossdomain"), help="Default: both domains")
    parser.add_argument("--shots", type=int, choices=(1, 3), help="Default: both support sizes")
    parser.add_argument("--bert", default="bert-base-cased", help="Pretrained model ID or local model directory")
    args = parser.parse_args()
    data = args.data.resolve()
    output = args.output.resolve()
    benchmarks = (args.benchmark,) if args.benchmark else ("fredo", "refredo")
    domains = (args.domain,) if args.domain else ("indomain", "crossdomain")
    shots = (args.shots,) if args.shots else (1, 3)
    bert = str(Path(args.bert).resolve()) if Path(args.bert).is_dir() else args.bert

    for benchmark in benchmarks:
        model = ROOT / "checkpoints" / benchmark / "s366/full/model.pt"
        if not model.is_file():
            parser.error(f"Missing {model}. Run git lfs pull from the repository root.")
        with model.open("rb") as file:
            if file.read(42).startswith(b"version https://git-lfs.github.com"):
                parser.error(f"{model} is a Git LFS pointer. Run git lfs pull from the repository root.")
    if not (data / "dataset").is_dir() or not (data / "meta").is_dir():
        parser.error(f"--data must point to the RAPL checkout with dataset/ and meta/: {data}")

    import torch

    if not torch.cuda.is_available():
        parser.error("Source calibration requires a CUDA-capable GPU and a CUDA build of PyTorch.")

    prepare_environment(output)
    common = ("--data", data, "--bert", bert)
    for benchmark in benchmarks:
        checkpoint = ROOT / "checkpoints" / benchmark / "s366/full"
        assets = output / benchmark / "s366/full"
        print(f"Preparing source calibration for {benchmark} (seed 366)", flush=True)
        run("calibrate", *common, "--run", checkpoint, "--assets-dir", assets)
        evaluate(common, checkpoint, assets, DEFAULT_ABLATIONS, "full", domains, shots)
        for domain in domains:
            for count in shots:
                path = assets / "metrics" / f"full-{domain}-{count}.json"
                result = json.loads(path.read_text())
                print(f"{benchmark}  {domain}  {count}-Doc  macro-F1 {result['macro_f1']:.2f}  {path}")


if __name__ == "__main__":
    main()
