"""Source-fitted calibration identity for three-document extraction."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True)
class ThreeDoc:
    tau: float = 0.05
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
        group = parser.add_argument_group("3-Doc calibration and prediction")
        group.add_argument("--tau", type=float, help="Matching kernel temperature")
        group.add_argument("--c", type=float, help="Role shrinkage coefficient")
        group.add_argument("--smoothing", "--lambda", type=float, help="Background smoothing weight")
        group.add_argument("--k-cal", type=int, help="Source neighbors for relation thresholds")

    @classmethod
    def from_args(cls, args, shots):
        supplied = {
            field.name: getattr(args, field.name)
            for field in fields(cls)
            if getattr(args, field.name) is not None
        }
        if shots == 1 and supplied:
            raise ValueError("These calibration options apply to 3-Doc tasks")
        return cls(**supplied) if shots == 3 else None

    def apply(self, model):
        head = model.background_contrast
        head.kernel.temperature = self.tau
        head.shrinkage = self.c
        head.smoothing = self.smoothing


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
    files = {name: checksum(folder / name) for name in ("calibration.npz", "continuation-head.json")}
    predicates = {
        name: checksum(assets / name)
        for name in ("predicate-best.json", "predicate-best.npz", "source-edge.npz")
    }
    return {"identity": identity, "files": files, "assets": predicates}


def verify(folder, identity, assets):
    path = folder / "manifest.json"
    if not path.is_file() or json.loads(path.read_bytes()) != receipt(folder, identity, assets):
        raise ValueError(f"Missing or mismatched source calibration in {folder}")
