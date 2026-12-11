"""Sweep the number of rewiring iterations over several seeds.

Usage:
  python sweep.py --dataset PROTEINS --model gcn --seeds 10 --iterations 5 10 20 50 --epochs 100
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from main import MODELS, run_experiment
from preprocessing.gtr import gtr_dataset
from preprocessing.load_datasets import load_dataset
from preprocessing.random_edges import random_edges_dataset
from preprocessing.sdrf import sdrf_dataset

METHODS = ("Random edges", "SDRF", "GTR")
METRICS = ("test_acc", "test_loss", "val_acc", "val_loss")


def cached(path, build):
    """Load a preprocessed dataset from disk, or build and save it.
    Delete the cache folder if you change the preprocessing code."""
    path = Path(path)
    if path.exists():
        return torch.load(path, weights_only=False)
    data = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, path)
    return data


def summarize(res):
    """Reduce a run_experiment result to scalars at the best-val-loss epoch."""
    best = int(np.argmin(res["val_loss"]))
    return {
        "test_acc": float(res["test_acc"]),
        "test_loss": float(res["test_loss"]),
        "val_loss": float(res["val_loss"][best]),
        "val_acc": float(res["val_acc"][best]),
        "best_epoch": best + 1,
        "avg_edges": float(res["avg_edges"]),
    }


def sweep(dataset, seeds, iteration_values, epochs, model_name, cache_dir, out_json):
    baseline = []  # list of summary dicts, one per seed
    results = {m: {it: [] for it in iteration_values} for m in METHODS}

    for seed in range(seeds):
        splits = load_dataset(name=dataset, seed=seed)

        def run(name, data):
            res = run_experiment(
                name, *data, epochs=epochs, seed=seed, verbose=False, model_name=model_name
            )
            return summarize(res)

        baseline.append(run("Baseline", splits))
        print(f"seed {seed} Baseline: acc={baseline[-1]['test_acc']:.4f} "
              f"test_loss={baseline[-1]['test_loss']:.4f} val_loss={baseline[-1]['val_loss']:.4f}")

        for it in iteration_values:
            tag = f"{dataset}_seed{seed}_it{it}"
            cdir = Path(cache_dir)

            sdrf_splits = cached(
                cdir / f"sdrf_{tag}.pt",
                lambda: [sdrf_dataset(s, iterations=it, tau=5.0, seed=seed) for s in splits],
            )
            random_splits = cached(
                cdir / f"random_{tag}.pt",
                lambda: [random_edges_dataset(s, r, seed=seed) for s, r in zip(splits, sdrf_splits)],
            )
            gtr_splits = cached(
                cdir / f"gtr_{tag}.pt",
                lambda: [gtr_dataset(s, iterations=it) for s in splits],
            )

            for name, data in (("Random edges", random_splits),
                               ("SDRF", sdrf_splits),
                               ("GTR", gtr_splits)):
                summary = run(name, data)
                results[name][it].append(summary)
                print(f"seed {seed} {name} @ {it}: acc={summary['test_acc']:.4f} "
                      f"test_loss={summary['test_loss']:.4f} val_loss={summary['val_loss']:.4f} "
                      f"edges={summary['avg_edges']:.0f}")

        # Save after every seed so a crash doesn't lose finished work
        with open(out_json, "w") as f:
            json.dump({"baseline": baseline,
                       "results": {m: {str(k): v for k, v in d.items()} for m, d in results.items()}},
                      f, indent=2)

    return baseline, results


def ms(values):
    a = np.asarray(values, dtype=float)
    sd = a.std(ddof=1) if len(a) > 1 else 0.0
    return a.mean(), sd


def report(baseline, results):
    print("\n=== Mean ± std over seeds ===")
    for metric in METRICS:
        m, s = ms([b[metric] for b in baseline])
        print(f"\n{metric}\n  Baseline: {m:.4f} ± {s:.4f}")
        for name, by_it in results.items():
            for it in sorted(by_it):
                m, s = ms([r[metric] for r in by_it[it]])
                print(f"  {name} @ {it}: {m:.4f} ± {s:.4f}")

    print("\n=== Paired difference vs Baseline (same seeds) ===")
    print("Positive = better for accuracy; negative = better for loss.")
    for name, by_it in results.items():
        for it in sorted(by_it):
            d_acc = [r["test_acc"] - b["test_acc"] for r, b in zip(by_it[it], baseline)]
            d_loss = [r["test_loss"] - b["test_loss"] for r, b in zip(by_it[it], baseline)]
            ma, sa = ms(d_acc)
            ml, sl = ms(d_loss)
            wins = sum(d > 0 for d in d_acc)
            print(f"  {name} @ {it}: Δacc {ma:+.4f} ± {sa:.4f} (better on {wins}/{len(d_acc)} seeds), "
                  f"Δtest_loss {ml:+.4f} ± {sl:.4f}")




def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="PROTEINS")
    parser.add_argument("--model", type=str.lower, choices=MODELS, default="gcn")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--iterations", type=int, nargs="+", default=[5, 10, 20, 50])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--cache-dir", type=str, default="cache")
    parser.add_argument("--out-dir", type=str, default="plots/output")
    args = parser.parse_args()

    out_json = Path(args.out_dir) / f"sweep_{args.dataset}_{args.model}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)

    baseline, results = sweep(
        args.dataset, args.seeds, args.iterations, args.epochs,
        args.model, args.cache_dir, out_json,
    )
    report(baseline, results)
    print(f"\nSaved plot: {plot_sweep(baseline, results, args.out_dir, args.dataset, args.model)}")
    print(f"Saved raw results: {out_json}")


if __name__ == "__main__":
    main()