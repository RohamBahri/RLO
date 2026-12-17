"""Small command line tools for reference generation and pre-learning verification."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np
from .data import FAMILIES, SIZES, generate, build_set, stable_seed
from .environment import Environment
from .evaluation import compute_reference, metrics
from .rollout import diagnostic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build-set")
    build.add_argument("--root", required=True, type=Path)
    build.add_argument("--split", required=True, choices=["validation", "test"])
    build.add_argument("--count", type=int, default=128)
    build.add_argument("--extended", action="store_true", help="Add 2x and 3x sizes")
    build.add_argument("--seed", type=int, default=0)
    refs = sub.add_parser("references")
    refs.add_argument("--split-dir", required=True, type=Path)
    refs.add_argument("--index", type=int, default=0)
    refs.add_argument("--limit", type=int, default=1)
    refs.add_argument("--time-limit", type=float, default=60.)
    bench = sub.add_parser("bench")
    bench.add_argument("--device", choices=["cpu", "cuda", "env-only"], default="cpu")
    bench.add_argument("--batch", type=int, default=8)
    bench.add_argument("--repeats", type=int, default=3)
    bench.add_argument("--family", choices=list(FAMILIES) + ["mixed"], default="mixed")
    bench.add_argument("--axis", choices=["train", "extrapolation"], default="train")
    smoke = sub.add_parser("smoke")
    smoke.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.command == "build-set":
        print(json.dumps({"count": build_set(args.root, args.split, args.count, args.seed, extended=args.extended)}))
    elif args.command == "references":
        manifest = json.loads((args.split_dir / "manifest.json").read_text())
        if args.index < 0 or args.limit < 1:
            raise ValueError("index must be nonnegative and limit positive")
        for entry in manifest[args.index:args.index + args.limit]:
            target = args.split_dir / entry["path"] / "reference.json"
            if target.exists():
                print(json.dumps({"path": entry["path"], "status": "already_present"}), flush=True)
                continue
            ref = compute_reference(args.split_dir, entry, args.time_limit)
            print(json.dumps({"path": entry["path"], "status": ref.status,
                              "objective": ref.objective, "bound": ref.lower_bound}), flush=True)
    elif args.command == "smoke":
        for family in FAMILIES:
            inst = generate(family, SIZES[family]["train"][0], stable_seed("smoke", family, args.seed))
            for method in ("random", "myopic"):
                state, stats = diagnostic(inst, method, seed=args.seed)
                checked = metrics(inst, state.candidate)
                print(json.dumps({"family": family, "method": method, **stats, **checked}))
    else:
        benchmark(args)


def benchmark(args):
    families = FAMILIES if args.family == "mixed" else (args.family,)
    if args.batch < 1 or args.repeats < 1:
        raise ValueError("Positive batch and repeats required")
    instances = [generate(families[i % len(families)], max(SIZES[families[i % len(families)]][args.axis]),
                          stable_seed("bench", i)) for i in range(args.batch)]
    envs = [Environment(i.model) for i in instances]
    start = time.perf_counter()
    for _ in range(args.repeats):
        states = [e.reset(seed=k) for k, e in enumerate(envs)]
        candidates = [e.candidates(s) for e, s in zip(envs, states)]
        # Measure one chosen transition, not a whole solve.
        from .environment import Action
        for e, s, c in zip(envs, states, candidates):
            choices = np.flatnonzero(c.not_proven_infeasible)
            if len(choices):
                i = choices[0]
                e.step(s, Action.fix(int(c.variables[i]), float(c.values[i])))
    env_ms = (time.perf_counter() - start) * 1e3 / args.repeats
    result = {"batch": args.batch, "nodes": int(sum(i.model.n + i.model.m for i in instances)),
              "nonzeros": int(sum(i.model.A.nnz for i in instances)), "environment_batch_ms": env_ms}
    if args.device != "env-only":
        import torch
        from .encoding import GraphBuilder
        from .encoder import Encoder
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        builder = GraphBuilder()
        models = [i.model for i in instances]
        graph = builder.build(models, states).to(args.device)
        net = Encoder.for_graph(graph).to(args.device).eval()
        synchronize = torch.cuda.synchronize if args.device == "cuda" else lambda: None
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            net(graph)
            synchronize()
            start = time.perf_counter()
            for _ in range(args.repeats):
                graph = builder.build(models, states).to(args.device)
                net(graph)
            synchronize()
        result["graph_and_encoder_batch_ms"] = (time.perf_counter() - start) * 1e3 / args.repeats
        result["device"] = args.device
        if args.device == "cuda":
            result["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
