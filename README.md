# Oversquashing Project

A Graph Neural Network (GNN) project exploring the oversquashing problem.

## Setup

### Prerequisites
- Python 3.9+
- [UV package manager](https://docs.astral.sh/uv/)

### Installation

1. Clone the repository and enter it:
```bash
git clone https://github.com/TatorsHa/Oversquashing-Project.git
cd Oversquashing-Project
```

2. Create the local `.venv` and install the locked dependencies:
```bash
uv sync
```

3. To also install the development tools:
```bash
uv sync --extra dev
```

The checked-in `uv.lock` keeps dependency resolution consistent across machines.
Use `uv run` to run commands in the project environment without activating it.

### Running the Project

```bash
# Load ENZYMES and report the dataset split sizes
uv run python main.py

# Run tests
uv run --extra dev pytest

# Run tests with coverage
uv run --extra dev pytest --cov=main --cov=preprocessing
```

When ENZYMES is not available locally, the dataset loader downloads it into
`data/` and needs internet access. Later runs reuse the local files. The
`data/` directory is ignored by Git, so each collaborator keeps their own copy.

### Code Quality

```bash
# Format code
uv run --extra dev black .
uv run --extra dev isort .

# Lint
uv run --extra dev ruff check .

# Type checking
uv run --extra dev mypy main.py preprocessing
```

## Project Structure

```
Oversquashing-Project/
├── main.py                    # Dataset-loading entry point
├── preprocessing/
│   └── load_datasets.py       # Dataset loading and splitting
├── tests/                     # Test files
│   ├── __init__.py
│   └── test_main.py
├── pyproject.toml             # Project configuration and dependencies
├── uv.lock                    # Locked dependency versions
├── README.md                  # This file
├── .gitignore                 # Git ignore rules
└── LICENSE                    # MIT License
```

## License

MIT
