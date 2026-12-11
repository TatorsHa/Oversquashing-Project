from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUT_DIR = Path(__file__).parent / "output"
COLORS = {
    "Baseline": "tab:blue",
    "SDRF": "tab:orange",
    "Random edges": "tab:green",
    "GTR": "tab:red",
}


def _color(name):
    return COLORS.get(name)


def _save(fig, output_dir, filename):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _mean_std(items, metric=None):
    """Return (mean, sample std) for a list of scalars or metric dicts."""
    values = [x[metric] if isinstance(x, dict) else x for x in items]
    arr = np.asarray(values, dtype=float)
    std = arr.std(ddof=1) if len(arr) > 1 else 0.0
    return float(arr.mean()), float(std)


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


def plot_iteration_sweep(
    results,
    baseline,
    output_dir=OUTPUT_DIR,
    dataset=None,
    model_name=None,
):
    """Mean ± std over seeds across rewiring iterations for test acc, test loss, and val loss.

    `results` maps method name -> {iterations: [summary dicts (or test_acc floats) per seed]};
    `baseline` is a list of summary dicts (or test_acc floats) per seed without preprocessing.
    """
    is_dict_format = bool(baseline) and isinstance(baseline[0], dict)
    panels = (
        (("test_acc", "Test accuracy"), ("test_loss", "Test loss"), ("val_loss", "Best validation loss"))
        if is_dict_format
        else (("test_acc", "Test accuracy"),)
    )

    fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 4.5), squeeze=False)
    axes = axes[0]

    for ax, (metric, title) in zip(axes, panels):
        bm, bs = _mean_std(baseline, metric)
        ax.axhline(bm, color=_color("Baseline"), linestyle="--", label="Baseline")
        ax.axhspan(bm - bs, bm + bs, color=_color("Baseline"), alpha=0.15)

        for name, by_it in results.items():
            its = sorted(int(k) for k in by_it)
            # Support both int keys (in-memory) and str keys (loaded from JSON)
            stats = [_mean_std(by_it[it] if it in by_it else by_it[str(it)], metric) for it in its]
            ax.errorbar(
                its,
                [m for m, _ in stats],
                yerr=[s for _, s in stats],
                marker="o",
                capsize=3,
                label=name,
                color=_color(name),
            )

        ax.set_xlabel("Rewiring iterations")
        ax.set_title(title)
        ax.grid(alpha=0.3)

    axes[0].legend()

    prefix = f"{model_name.upper()} on {dataset}: " if dataset and model_name else ""
    fig.suptitle(f"{prefix}mean ± std over {len(baseline)} seeds")

    filename = f"sweep_{dataset}_{model_name}.png" if dataset and model_name else "iteration_sweep.png"
    return _save(fig, output_dir, filename)


def generate_all(results, output_dir=OUTPUT_DIR):
    output_dir = Path(output_dir)
    return [
        plot_training_curves(results, output_dir),
        plot_accuracy_comparison(results, output_dir),
        plot_edge_counts(results, output_dir),
    ]
