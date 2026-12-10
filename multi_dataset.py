"""Compare the preprocessing methods across several TU datasets.

Usage: uv run python multi_dataset.py [--datasets ...] [--seeds 1] [--iterations 20]
                                      [--epochs 100] [--max-graphs 500] [--max-nodes 100]

SDRF and GTR get very expensive on large or dense graphs (COLLAB, REDDIT-BINARY): graphs with
more than --max-nodes nodes are dropped, and each dataset is stratified-subsampled to
--max-graphs graphs. Use 0 for either flag to disable it. All methods see the same graphs.
"""
import argparse

from main import run_experiment
from plots.multi_dataset_plots import generate_multi_dataset_plots
from preprocessing.gtr import gtr_dataset
from preprocessing.load_datasets import load_dataset
from preprocessing.random_edges import random_edges_dataset
from preprocessing.sdrf import sdrf_dataset

DATASETS = ["ENZYMES", "PROTEINS", "REDDIT-BINARY", "IMDB-BINARY", "COLLAB", "MUTAG"]
METHODS = ["Baseline", "Random edges", "SDRF", "GTR"]


def build_variants(splits, iterations, seed):
    sdrf_splits = [sdrf_dataset(s, iterations=iterations, tau=5.0, seed=seed) for s in splits]
    random_splits = [random_edges_dataset(s, r, seed=seed) for s, r in zip(splits, sdrf_splits)]
    gtr_splits = [gtr_dataset(s, iterations=iterations) for s in splits]

    return {
        "Baseline": splits,
        "Random edges": random_splits,
        "SDRF": sdrf_splits,
        "GTR": gtr_splits,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--max-graphs", type=int, default=500)
    parser.add_argument("--max-nodes", type=int, default=150)
    args = parser.parse_args()

    max_graphs = args.max_graphs or None
    max_nodes = args.max_nodes or None
    results = {}

    for dataset in args.datasets:
        results[dataset] = {method: [] for method in METHODS}

        for seed in range(args.seeds):
            print(f"=== {dataset} (seed {seed}) ===")
            splits = load_dataset(
                name=dataset, seed=seed, max_graphs=max_graphs, max_nodes=max_nodes
            )
            variants = build_variants(splits, args.iterations, seed)

            for method in METHODS:
                result = run_experiment(
                    f"{dataset}/{method}", *variants[method],
                    epochs=args.epochs, seed=seed, verbose=False
                )
                results[dataset][method].append(result)
                print(f"{dataset} {method}: test acc {result['test_acc']:.4f}")

    for path in generate_multi_dataset_plots(results, METHODS, args.datasets):
        print(f"Saved plot: {path}")


if __name__ == "__main__":
    main()
