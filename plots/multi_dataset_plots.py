from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plots.plots import COLORS, OUTPUT_DIR, _save


def plot_dataset_grid(results, methods, datasets, output_dir=OUTPUT_DIR):
    """Grid of training curves: one row per preprocessing method, one column per dataset.

    `results[dataset][method]` is a list (one entry per seed) of run_experiment results.
    Each cell shows training loss (left axis) and validation accuracy (right axis).
    """
    fig, axes = plt.subplots(
        len(methods), len(datasets),
        figsize=(3.6 * len(datasets), 2.6 * len(methods)),
        squeeze=False, sharex=True
    )

    for row, method in enumerate(methods):
        for col, dataset in enumerate(datasets):
            ax = axes[row][col]
            runs = results[dataset][method]
            loss = np.mean([r["train_loss"] for r in runs], axis=0)
            val = np.mean([r["val_acc"] for r in runs], axis=0)
            test = [r["test_acc"] for r in runs]
            epochs = np.arange(1, len(loss) + 1)

            ax.plot(epochs, loss, color="tab:gray", label="Train loss")
            ax_acc = ax.twinx()
            ax_acc.plot(epochs, val, color=COLORS.get(method), label="Val acc")
            ax_acc.set_ylim(0, 1)

            ax.set_title(f"test acc {np.mean(test):.3f}", fontsize=9)
            if row == 0:
                ax.annotate(dataset, (0.5, 1.28), xycoords="axes fraction",
                            ha="center", fontsize=12, fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"{method}\nloss", fontsize=10)
            if col == len(datasets) - 1:
                ax_acc.set_ylabel("Val accuracy")
            if row == len(methods) - 1:
                ax.set_xlabel("Epoch")

    return _save(fig, Path(output_dir), "multi_dataset_curves.png")


def plot_accuracy_heatmap(results, methods, datasets, output_dir=OUTPUT_DIR):
    """Mean test accuracy: rows are preprocessing methods, columns are datasets."""
    means = np.array([
        [np.mean([r["test_acc"] for r in results[d][m]]) for d in datasets]
        for m in methods
    ])
    stds = np.array([
        [np.std([r["test_acc"] for r in results[d][m]]) for d in datasets]
        for m in methods
    ])

    fig, ax = plt.subplots(figsize=(1.8 * len(datasets) + 2, 0.9 * len(methods) + 1.5))
    image = ax.imshow(means, cmap="viridis", vmin=0, vmax=1, aspect="auto")

    for i in range(len(methods)):
        for j in range(len(datasets)):
            label = f"{means[i, j]:.3f}"
            if len(results[datasets[j]][methods[i]]) > 1:
                label += f"\n±{stds[i, j]:.3f}"
            ax.text(j, i, label, ha="center", va="center",
                    color="white" if means[i, j] < 0.6 else "black")

    ax.set_xticks(range(len(datasets)), datasets, rotation=30, ha="right")
    ax.set_yticks(range(len(methods)), methods)
    ax.set_title("Test accuracy")
    fig.colorbar(image, ax=ax)

    return _save(fig, Path(output_dir), "multi_dataset_accuracy.png")


def generate_multi_dataset_plots(results, methods, datasets, output_dir=OUTPUT_DIR):
    return [
        plot_dataset_grid(results, methods, datasets, output_dir),
        plot_accuracy_heatmap(results, methods, datasets, output_dir),
    ]
