# Oversquashing Project

A Graph Neural Network (GNN) project for studying graph rewiring methods as a way
to address oversquashing. It compares graph convolutional networks (GCN) or
graph isomorphism networks (GIN) across SDRF rewiring, greedy total resistance
(GTR) rewiring, and a random edge-addition control.

## Setup

### Prerequisites

- Python 3.9+
- [UV](https://docs.astral.sh/uv/)

### Installation

```bash
git clone https://github.com/TatorsHa/Oversquashing-Project.git
cd Oversquashing-Project
uv sync
```

Install the optional development tools for tests, formatting, linting, and type
checking:

```bash
uv sync --extra dev
```

## Experiments

Run the default GCN experiment on ENZYMES, or select GIN:

```bash
uv run python main.py
uv run python main.py --model gin
```

The script makes stratified train/validation/test splits, trains the selected model
for each graph variant, reports test accuracy, and saves training curves,
accuracy comparisons, and edge-count plots. The GCN has three graph
convolution layers followed by global mean pooling and a graph classifier. The
GIN has three graph isomorphism layers followed by global add pooling and a
graph classifier.

The default experiment compares:

- **Baseline:** original dataset graphs.
- **Random edges:** adds the same number of edges per graph as SDRF, chosen
  uniformly from available non-edges.
- **SDRF:** iteratively rewires graphs using balanced Forman curvature.
- **GTR:** greedily adds edges chosen using effective resistance and squared
  biharmonic distance.

Both rewiring methods preserve the original node features and graph labels.
When a dataset has no node features, the loader creates capped one-hot degree
features from the original graph.

### Iteration sweep

Compare the effect of different rewiring iteration counts over multiple seeds
on ENZYMES:

```bash
uv run python sweep.py
```

Defaults are five seeds, iteration counts `5 10 20 50`, and 100 training
epochs. For example:

```bash
uv run python sweep.py --seeds 3 --iterations 5 10 20 --epochs 50
uv run python sweep.py --model gin --seeds 3 --iterations 5 10 20 --epochs 50
```

The sweep uses GCN by default, reports mean and standard deviation of test
accuracy, and saves an iteration-sweep plot.

### Multiple datasets

Compare all four methods across the supported TU graph-classification datasets:

```bash
uv run python multi_dataset.py
```

The default datasets are `ENZYMES`, `PROTEINS`, `REDDIT-BINARY`,
`IMDB-BINARY`, `COLLAB`, and `MUTAG`. Customize the datasets and run settings
with:

```bash
uv run python multi_dataset.py \
  --datasets ENZYMES PROTEINS MUTAG \
  --seeds 2 \
  --iterations 20 \
  --epochs 50 \
  --max-graphs 300 \
  --max-nodes 100
```

By default, this run subsamples each dataset to at most 500 graphs and excludes
graphs with more than 150 nodes. This keeps the computationally expensive SDRF
and GTR preprocessing manageable, especially on large or dense datasets. The
same selected graphs are used to compare all methods. Set either limit to `0`
to disable it; disabling limits can make runs substantially slower.

### Data and generated plots

Datasets are loaded through PyTorch Geometric's TU dataset loader. If a dataset
isn't available locally, it is downloaded to `data/` and requires internet
access. Dataset files are ignored by Git and can be downloaded again.

All experiment figures are written to `plots/output/`, which is also ignored
by Git. Running another model overwrites plots with the same names:

- `main.py`: `training_curves.png`, `accuracy_comparison.png`, and
  `edge_counts.png`
- `sweep.py`: `iteration_sweep.png`
- `multi_dataset.py`: `multi_dataset_curves.png` and
  `multi_dataset_accuracy.png`

## Tests and code quality

```bash
# Run tests
uv run --extra dev pytest

# Run tests with coverage
uv run --extra dev pytest --cov=main --cov=preprocessing

# Format code
uv run --extra dev black .
uv run --extra dev isort .

# Lint
uv run --extra dev ruff check .

# Type check
uv run --extra dev mypy main.py preprocessing
```

## Project structure

```text
Oversquashing-Project/
├── main.py                       # ENZYMES comparison experiment
├── sweep.py                      # Rewiring-iteration sweep
├── multi_dataset.py              # Multi-dataset comparison
├── train_models.py               # GCN training and evaluation
├── models/
│   ├── gcn.py                    # Graph convolutional network
│   └── gin.py                    # Graph isomorphism network
├── preprocessing/
│   ├── load_datasets.py          # TU dataset loading, features, and splits
│   ├── sdrf.py                   # SDRF rewiring
│   ├── gtr.py                    # GTR rewiring
│   └── random_edges.py           # Random edge-addition control
├── plots/
│   ├── plots.py                  # Single-dataset and sweep plots
│   ├── multi_dataset_plots.py    # Multi-dataset plots
│   └── output/                   # Generated figures (git-ignored)
├── tests/                        # Project tests
├── pyproject.toml                # Project configuration and dependencies
├── uv.lock                       # Locked dependency versions
├── README.md                     # This file
├── .gitignore                    # Ignore rules for local/generated files
└── LICENSE                       # MIT License
```

## License

MIT
