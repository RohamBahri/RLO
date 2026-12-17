"""Reproducible sampling and split manifests; references are separate files."""
from pathlib import Path
import hashlib
import json
import numpy as np
from .model import Model
from .problems import Instance, knapsack, gap, cvrp


FAMILIES = ("knapsack", "gap", "cvrp")
SIZES = {
    "knapsack": {"train": (9, 11, 13, 15, 17), "interpolation": (10, 12, 14, 16),
                 "extrapolation": (20, 24)},
    "gap": {"train": (5, 7, 9, 11), "interpolation": (6, 8, 10), "extrapolation": (14, 16)},
    "cvrp": {"train": (5, 7, 9, 11), "interpolation": (6, 8, 10), "extrapolation": (14, 16)},
}


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).digest()[:8], "little")


def generate(family, n, seed, *, regime="ordinary"):
    rng = np.random.default_rng(seed)
    extra = regime == "added_constraint"
    shift = regime == "parameter_shift"
    if family == "knapsack":
        return knapsack(n, seed, correlation=rng.choice(["uncorrelated", "weak", "strong"]),
                        ratio=float(rng.choice([.15, .65]) if shift else rng.uniform(.25, .50)),
                        extra=extra)
    if family == "gap":
        return gap(n, seed, resources=int(rng.integers(2, 4)),
                   slack=float(rng.choice([0., .5]) if shift else rng.uniform(.05, .25)),
                   correlation=rng.choice(["uncorrelated", "inverse"]), extra=extra,
                   formulation="negated" if regime == "alternative" else "default")
    if family == "cvrp":
        return cvrp(n, seed, vehicles=int(rng.integers(2, 4)),
                    slack=float(rng.choice([0., .5]) if shift else rng.uniform(.05, .25)),
                    clustered=bool(rng.integers(2)), extra=extra,
                    formulation="flow" if regime == "alternative" else "default")
    raise ValueError(family)


def train_stream(seed=0, families=FAMILIES):
    """Only native generators and models; never opens evaluation files."""
    rng = np.random.default_rng(seed)
    for i in range(2**63):
        family = str(rng.choice(families))
        n = int(rng.choice(SIZES[family]["train"]))
        yield generate(family, n, stable_seed("train", seed, family, n, i))


def cells(extended=False):
    for family in FAMILIES:
        for axis in ("train", "interpolation", "extrapolation"):
            for n in SIZES[family][axis]:
                yield family, "seen_size" if axis == "train" else axis, n, "ordinary"
        n = SIZES[family]["train"][-1]
        if extended:
            for factor in (2, 3):
                yield family, "extrapolation", factor * n, "ordinary"
        for regime in ("added_constraint", "parameter_shift"):
            yield family, "structural" if regime == "added_constraint" else "parameter_shift", n, regime
        if family != "knapsack":
            yield family, "alternative_formulation", n, "alternative"


def save_instance(instance, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    instance.model.save(directory / "model.npz")
    (directory / "native.json").write_text(json.dumps({
        "family": instance.family, "data": instance.data, "seed": instance.seed,
        "formulation": instance.formulation,
    }, indent=2) + "\n")


def load_instance(directory):
    directory = Path(directory)
    d = json.loads((directory / "native.json").read_text())
    return Instance(d["family"], d["data"], Model.load(directory / "model.npz"),
                    d["seed"], d["formulation"])


def build_set(root, split, count=128, seed=0, *, extended=False):
    if split not in {"validation", "test"} or count < 1:
        raise ValueError("Use validation or test and a positive count")
    root = Path(root) / split
    root.mkdir(parents=True, exist_ok=False)
    manifest = []
    for family, axis, n, regime in cells(extended):
        for i in range(count):
            # Alternative formulations use the SAME native data as an ordinary seen-size cell.
            key_axis = "seen_size" if regime == "alternative" else axis
            key_regime = "ordinary" if regime == "alternative" else regime
            s = stable_seed(split, seed, family, key_axis, n, key_regime, i)
            instance = generate(family, n, s, regime=regime)
            path = f"{family}/{axis}/{regime}/{n}/{i:04d}"
            save_instance(instance, root / path)
            manifest.append(dict(path=path, family=family, axis=axis, size=n, regime=regime, seed=s))
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return len(manifest)
