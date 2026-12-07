"""Model options and checkpoint-bound source calibration."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path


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
    path: bool = True
    structure: bool = True
    predicate: bool = True
    source_supervision: bool = True

    def __post_init__(self):
        if any(type(value) is not bool for value in asdict(self).values()):
            raise ValueError("Ablation switches must be JSON booleans")

    @staticmethod
    def arguments(parser):
        parser.add_argument("--config", type=Path, default=Path(__file__).with_name("ablations.json"))
        parser.add_argument("--variant", default="full", help="Named ablation in --config")

    @classmethod
    def from_args(cls, args):
        variants = json.loads(args.config.read_bytes())
        if args.variant not in variants:
            raise ValueError(f"Unknown ablation {args.variant!r} in {args.config}")
        return cls(**variants[args.variant])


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


def receipt(folder, identity, assets):
    files = {"calibration.npz": checksum(folder / "calibration.npz")}
    predicates = {
        name: checksum(assets / name)
        for name in ("predicate-best.json", "predicate-best.npz", "source-edge.npz")
    }
    return {"identity": identity, "files": files, "assets": predicates}


def verify(folder, identity, assets):
    path = folder / "manifest.json"
    stored = json.loads(path.read_bytes())
    expected = receipt(folder, identity, assets)
    if (stored["identity"] != identity or stored["assets"] != expected["assets"]
            or stored["files"]["calibration.npz"] != expected["files"]["calibration.npz"]):
        raise ValueError(f"Mismatched source calibration in {folder}")
