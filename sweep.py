"""Sweep the number of rewiring iterations over several seeds.

Usage: uv run python sweep.py [--model gcn|gin] [--seeds 5] [--iterations 5 10 20 50] [--epochs 100]
"""
import argparse

import numpy as np

from main import MODELS, run_experiment
from plots.plots import plot_iteration_sweep
from preprocessing.gtr import gtr_dataset
from preprocessing.load_datasets import load_dataset
from preprocessing.random_edges import random_edges_dataset
from preprocessing.sdrf import sdrf_dataset


def sweep(seeds, iteration_values, epochs, model_name="gcn"):
    baseline = []
    results = {"Random edges": {}, "SDRF": {}, "GTR": {}}

    for seed in range(seeds):
        splits = load_dataset(name="ENZYMES", seed=seed)

        def run(name, data, seed=seed):
            return run_experiment(
                name, *data, epochs=epochs, seed=seed, verbose=False, model_name=model_name
            )["test_acc"]

        baseline.append(run("Baseline", splits))
        print(f"seed {seed} Baseline: {baseline[-1]:.4f}")

        for iterations in iteration_values:
            sdrf_splits = [sdrf_dataset(s, iterations=iterations, tau=5.0, seed=seed) for s in splits]
            random_splits = [random_edges_dataset(s, r, seed=seed) for s, r in zip(splits, sdrf_splits)]
            gtr_splits = [gtr_dataset(s, iterations=iterations) for s in splits]

            for name, data in (("Random edges", random_splits), ("SDRF", sdrf_splits), ("GTR", gtr_splits)):
                acc = run(name, data)
                results[name].setdefault(iterations, []).append(acc)
                print(f"seed {seed} {name} @ {iterations}: {acc:.4f}")

    return baseline, results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str.lower, choices=MODELS, default="gcn")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--iterations", type=int, nargs="+", default=[5, 10, 20, 50])
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()

    baseline, results = sweep(args.seeds, args.iterations, args.epochs, model_name=args.model)

    print(f"Baseline: {np.mean(baseline):.4f} ± {np.std(baseline):.4f}")
    for name, by_iterations in results.items():
        for iterations in sorted(by_iterations):
            accs = by_iterations[iterations]
            print(f"{name} @ {iterations}: {np.mean(accs):.4f} ± {np.std(accs):.4f}")

    print(f"Saved plot: {plot_iteration_sweep(results, baseline)}")


if __name__ == "__main__":
    main()
