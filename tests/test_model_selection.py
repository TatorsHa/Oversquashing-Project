import runpy
import subprocess
import sys

import pytest
import torch
from torch_geometric.data import Data

import main
import sweep
from models.gcn import GCN
from models.gin import GIN


@pytest.mark.parametrize(
    ("model_kwargs", "expected_type"),
    [({}, GCN), ({"model_name": "gcn"}, GCN), ({"model_name": "GIN"}, GIN)],
)
def test_run_experiment_trains_selected_model(monkeypatch, model_kwargs, expected_type):
    graph = Data(
        x=torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        edge_index=torch.tensor([[0, 1], [1, 0]]),
        y=torch.tensor([0]),
    )
    train = main.train
    seen_models = []

    def record_train(model, loader, optimizer):
        seen_models.append(model)
        return train(model, loader, optimizer)

    monkeypatch.setattr(main, "train", record_train)
    result = main.run_experiment(
        "test", [graph], [graph], [graph], epochs=1, verbose=False, **model_kwargs
    )

    assert len(seen_models) == 1
    assert isinstance(seen_models[0], expected_type)
    assert len(result["train_loss"]) == len(result["val_acc"]) == 1
    assert 0 <= result["test_acc"] <= 1


def test_run_experiment_rejects_unknown_model():
    with pytest.raises(ValueError, match="Unknown model"):
        main.run_experiment("test", [], [], [], model_name="unknown")


def test_main_passes_selected_model_to_all_variants(monkeypatch):
    split = [object()]
    monkeypatch.setattr(main, "load_dataset", lambda **kwargs: (split, split, split))
    monkeypatch.setattr(main, "sdrf_dataset", lambda data, **kwargs: data)
    monkeypatch.setattr(main, "random_edges_dataset", lambda data, rewired: data)
    monkeypatch.setattr(main, "gtr_dataset", lambda data, **kwargs: data)
    monkeypatch.setattr(main, "generate_all", lambda results: [])
    calls = []

    def run(name, *data, model_name):
        calls.append((name, model_name))
        return {}

    monkeypatch.setattr(main, "run_experiment", run)
    main.main(model_name="gin")

    assert calls == [(name, "gin") for name in ("Baseline", "Random edges", "SDRF", "GTR")]


def test_main_cli_selects_gin(monkeypatch):
    graph = Data(
        x=torch.tensor([[1.0], [1.0]]),
        edge_index=torch.tensor([[0, 1], [1, 0]]),
        y=torch.tensor([0]),
    )
    split = [graph]
    monkeypatch.setattr(sys, "argv", ["main.py", "--model", "GIN"])
    monkeypatch.setattr("preprocessing.load_datasets.load_dataset", lambda **kwargs: (split,) * 3)
    monkeypatch.setattr("preprocessing.sdrf.sdrf_dataset", lambda data, **kwargs: data)
    monkeypatch.setattr("preprocessing.random_edges.random_edges_dataset", lambda data, rewired: data)
    monkeypatch.setattr("preprocessing.gtr.gtr_dataset", lambda data, **kwargs: data)
    monkeypatch.setattr("plots.plots.generate_all", lambda results: [])
    monkeypatch.setattr("train_models.train", lambda model, loader, optimizer: 0.0)
    monkeypatch.setattr("train_models.evaluate", lambda model, loader: 1.0)
    created_models = []

    def create_gin(**kwargs):
        model = GIN(**kwargs)
        created_models.append(model)
        return model

    monkeypatch.setattr("models.gin.GIN", create_gin)
    runpy.run_module("main", run_name="__main__")

    assert len(created_models) == 4


def test_sweep_passes_selected_model_to_all_variants(monkeypatch):
    split = [object()]
    monkeypatch.setattr(sweep, "load_dataset", lambda **kwargs: (split, split, split))
    monkeypatch.setattr(sweep, "sdrf_dataset", lambda data, **kwargs: data)
    monkeypatch.setattr(sweep, "random_edges_dataset", lambda data, rewired, **kwargs: data)
    monkeypatch.setattr(sweep, "gtr_dataset", lambda data, **kwargs: data)
    calls = []

    def run(name, *data, **kwargs):
        calls.append((name, kwargs["model_name"]))
        return {"test_acc": 0.5}

    monkeypatch.setattr(sweep, "run_experiment", run)
    baseline, results = sweep.sweep(1, [1, 2], 1, model_name="gin")

    assert baseline == [0.5]
    assert len(calls) == 7
    assert all(model_name == "gin" for _, model_name in calls)
    assert all(values == {1: [0.5], 2: [0.5]} for values in results.values())


@pytest.mark.parametrize("script", ["main.py", "sweep.py"])
def test_cli_exposes_model_and_rejects_invalid_choice(script):
    help_result = subprocess.run(
        [sys.executable, script, "--help"], capture_output=True, text=True, check=True
    )
    assert "--model" in help_result.stdout
    assert "gcn" in help_result.stdout and "gin" in help_result.stdout

    invalid_result = subprocess.run(
        [sys.executable, script, "--model", "unknown"], capture_output=True, text=True, check=False
    )
    assert invalid_result.returncode != 0
    assert "invalid choice" in invalid_result.stderr


def test_sweep_cli_forwards_model(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["sweep.py", "--model", "GIN"])
    calls = []

    def fake_sweep(seeds, iteration_values, epochs, model_name):
        calls.append(model_name)
        return [0.5], {}

    monkeypatch.setattr(sweep, "sweep", fake_sweep)
    monkeypatch.setattr(sweep, "plot_iteration_sweep", lambda results, baseline: "plot.png")
    sweep.main()

    assert calls == ["gin"]
