"""Model options and checkpoint-bound source calibration."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

DEFAULT_ABLATIONS = Path(__file__).with_name("ablations.json")


@dataclass(frozen=True)
class Matching:
    tau: float = 0.04
    c: float = 3.0
    smoothing: float = 0.25
    k_cal: int = 5

    def __post_init__(self):
        if not all(math.isfinite(x) for x in (self.tau, self.c, self.smoothing)):
            raise ValueError("Calibration parameters must be finite")
        if self.tau < 0.025 or self.c <= 0 or self.smoothing <= 0:
            raise ValueError("Expected tau >= 0.025, c > 0 and smoothing > 0")
        if not isinstance(self.k_cal, int) or self.k_cal < 1:
            raise ValueError("Expected a positive integer calibration neighbor count")

    @staticmethod
    def arguments(parser):
        group = parser.add_argument_group("Source calibration and prediction")
        group.add_argument("--tau", type=float, help="Matching kernel temperature")
        group.add_argument("--c", type=float, help="Role shrinkage coefficient")
        group.add_argument("--smoothing", "--lambda", type=float, help="Background smoothing weight")
        group.add_argument("--k-cal", type=int, help="Source neighbors for relation thresholds")

    @classmethod
    def from_args(cls, args):
        supplied = {
            field.name: getattr(args, field.name)
            for field in fields(cls)
            if getattr(args, field.name) is not None
        }
        return cls(**supplied)

    def apply(self, model):
        head = model.background_contrast
        head.kernel.temperature = self.tau
        head.shrinkage = self.c
        head.smoothing = self.smoothing


@dataclass(frozen=True)
class Ablation:
    source_threshold: bool = True
    source_supervision: bool = True
    document_structure: bool = True
    predicate: bool = True

    def __post_init__(self):
        if any(type(value) is not bool for value in asdict(self).values()):
            raise ValueError("Ablation switches must be JSON booleans")

    @property
    def uses_source_assets(self):
        return self.source_threshold or self.document_structure or self.predicate

    @staticmethod
    def arguments(parser):
        parser.add_argument("--config", type=Path, default=DEFAULT_ABLATIONS)
        parser.add_argument("--variant", default="full", help="Named ablation in --config")

    @classmethod
    def load_variants(cls, path):
        return {name: cls(**options) for name, options in json.loads(path.read_bytes()).items()}

    @classmethod
    def from_args(cls, args):
        variants = cls.load_variants(args.config)
        if args.variant not in variants:
            raise ValueError(f"Unknown ablation {args.variant!r} in {args.config}")
        return variants[args.variant]


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def calibration_location(run, task, checkpoint, config):
    identity = {
        **task, "checkpoint": checkpoint, "decoder": "source-threshold-v2", **asdict(config)
    }
    setting = f"t{config.tau}-c{float(config.c)}-l{config.smoothing}-k{config.k_cal}"
    return identity, run / identity["decoder"] / checkpoint / setting


def receipt(folder, identity, assets, ablation=Ablation()):
    files = {"calibration.npz": checksum(folder / "calibration.npz")} if ablation.source_threshold else {}
    names = []
    if ablation.document_structure or ablation.predicate:
        names.append("source-edge.npz")
    if ablation.predicate:
        names.extend(("predicate-best.json", "predicate-best.npz"))
    return {
        "identity": identity,
        "files": files,
        "assets": {name: checksum(assets / name) for name in names},
    }


def verify(folder, identity, assets, ablation=Ablation()):
    if not ablation.uses_source_assets:
        return
    path = folder / "manifest.json"
    stored = json.loads(path.read_bytes())
    expected = receipt(folder, identity, assets, ablation)
    if stored["identity"] != identity or any(
        stored[group].get(name) != value
        for group in ("files", "assets") for name, value in expected[group].items()
    ):
        raise ValueError(f"Mismatched source calibration in {folder}")
