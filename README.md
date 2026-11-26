# Oversquashing Project

A Graph Neural Network (GNN) project exploring the oversquashing problem.

## Setup

### Prerequisites
- Python 3.9+
- [UV package manager](https://docs.astral.sh/uv/)

### Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd oversquashing-project
```

2. Install dependencies with UV:
```bash
uv sync
```

3. Install development dependencies:
```bash
uv sync --group dev
```

### Running the Project

```bash
# Run your main script
python -m oversquashing_project.main

# Run tests
pytest

# Run tests with coverage
pytest --cov=oversquashing_project
```

### Code Quality

```bash
# Format code
black .
isort .

# Lint
ruff check .

# Type checking
mypy oversquashing_project
```

## Project Structure

```
oversquashing-project/
├── oversquashing_project/     # Main package
│   ├── __init__.py
│   └── main.py
├── tests/                     # Test files
│   ├── __init__.py
│   └── test_main.py
├── pyproject.toml             # Project configuration and dependencies
├── README.md                  # This file
├── .gitignore                 # Git ignore rules
└── LICENSE                    # MIT License
```

## License

MIT
