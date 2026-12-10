from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUT_DIR = Path(__file__).parent / "output"
COLORS = {"Baseline": "tab:blue", "SDRF": "tab:orange", "Random edges": "tab:green", "GTR": "tab:red"}


def _color(name):
    return COLORS.get(name)


def _save(fig, output_dir, filename):
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_training_curves(results, output_dir=OUTPUT_DIR):
    """Training loss and validation accuracy per epoch for each run."""
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4))

    for name, result in results.items():
        epochs = range(1, len(result["train_loss"]) + 1)
        ax_loss.plot(epochs, result["train_loss"], label=name, color=_color(name))
        ax_acc.plot(epochs, result["val_acc"], label=name, color=_color(name))

    ax_loss.set(title="Training loss", xlabel="Epoch", ylabel="Loss")
    ax_acc.set(title="Validation accuracy", xlabel="Epoch", ylabel="Accuracy")
    ax_loss.legend()
    ax_acc.legend()

    return _save(fig, output_dir, "training_curves.png")


def plot_accuracy_comparison(results, output_dir=OUTPUT_DIR):
    """Best validation accuracy and final test accuracy per run."""
    names = list(results)
    best_val = [max(r["val_acc"]) for r in results.values()]
    test = [r["test_acc"] for r in results.values()]
    positions = range(len(names))
    width = 0.38

    fig, ax = plt.subplots(figsize=(6, 4))
    val_bars = ax.bar([p - width / 2 for p in positions], best_val, width, label="Best val")
    test_bars = ax.bar([p + width / 2 for p in positions], test, width, label="Test")
    ax.bar_label(val_bars, fmt="%.3f")
    ax.bar_label(test_bars, fmt="%.3f")
    ax.set_xticks(list(positions), names)
    ax.set(title="Accuracy comparison", ylabel="Accuracy", ylim=(0, 1))
    ax.legend()

    return _save(fig, output_dir, "accuracy_comparison.png")


def plot_edge_counts(results, output_dir=OUTPUT_DIR):
    """Average number of (directed) edges per graph in the training set."""
    names = list(results)
    edges = [r["avg_edges"] for r in results.values()]

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(names, edges, color=[_color(n) for n in names])
    ax.bar_label(bars, fmt="%.1f")
    ax.set(title="Average edges per training graph", ylabel="Edges")

    return _save(fig, output_dir, "edge_counts.png")


def plot_iteration_sweep(sweep, baseline, output_dir=OUTPUT_DIR):
    """Mean test accuracy (with std over seeds) against the number of added edges.

    `sweep` maps method name -> {iterations: [test accuracies per seed]};
    `baseline` is a list of test accuracies per seed without preprocessing.
    """
    fig, ax = plt.subplots(figsize=(7, 4.5))

    base_mean, base_std = np.mean(baseline), np.std(baseline)
    ax.axhline(base_mean, color=_color("Baseline"), linestyle="--", label="Baseline")
    ax.axhspan(base_mean - base_std, base_mean + base_std, color=_color("Baseline"), alpha=0.15)

    for name, by_iterations in sweep.items():
        iterations = sorted(by_iterations)
        means = [np.mean(by_iterations[i]) for i in iterations]
        stds = [np.std(by_iterations[i]) for i in iterations]
        ax.errorbar(iterations, means, yerr=stds, marker="o", capsize=3,
                    label=name, color=_color(name))

    ax.set(title=f"Test accuracy vs. added edges ({len(baseline)} seeds)",
           xlabel="Iterations (edges added per graph)", ylabel="Test accuracy")
    ax.legend()

    return _save(fig, Path(output_dir), "iteration_sweep.png")


def generate_all(results, output_dir=OUTPUT_DIR):
    output_dir = Path(output_dir)
    return [
        plot_training_curves(results, output_dir),
        plot_accuracy_comparison(results, output_dir),
        plot_edge_counts(results, output_dir),
    ]
