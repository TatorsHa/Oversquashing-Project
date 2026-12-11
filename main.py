import argparse

import torch
import copy

from models.gcn import GCN
from models.gin import GIN
from plots.plots import generate_all
from preprocessing.gtr import gtr_dataset
from preprocessing.load_datasets import create_loaders, load_dataset
from preprocessing.random_edges import random_edges_dataset
from preprocessing.sdrf import sdrf_dataset
from train_models import evaluate, train

MODELS = {"gcn": GCN, "gin": GIN}


def run_experiment(
    name, train_data, val_data, test_data, epochs=100, seed=42, verbose=True, model_name="gcn"
):
    model_name = model_name.lower()
    if model_name not in MODELS:
        raise ValueError(f"Unknown model {model_name!r}; choose from {', '.join(MODELS)}")

    torch.manual_seed(seed)

    train_loader, val_loader, test_loader = create_loaders(
        train_data,
        val_data,
        test_data,
        batch_size=32
    )

    num_classes = 1 + max(
        int(g.y.item()) for split in (train_data, val_data, test_data) for g in split
    )

    model = MODELS[model_name](
        input_dim=train_data[0].num_node_features,
        hidden_dim=64,
        output_dim=num_classes
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-2,
        weight_decay=0
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',     # because lower val_loss is better
    factor=0.5,     # reduce LR by 50%
    patience=10    # wait 10 epochs before reducing LR
    )

    best_val_loss = float("inf")
    best_model_state = None
    best_epoch = 0
    train_loss, val_acc, val_loss  = [], [], []

    for epoch in range(1, epochs + 1):
        loss = train(model, train_loader, optimizer)
        val_loss_ep, acc = evaluate(model, val_loader)
        train_loss.append(loss)
        val_acc.append(acc)
        val_loss.append(val_loss_ep)
        scheduler.step(val_loss_ep)

        if val_loss_ep < best_val_loss:
          best_val_loss = val_loss_ep
          best_epoch = epoch
          best_model_state = copy.deepcopy(model.state_dict())

        if verbose:
            print(
                f"[{name}] Epoch: {epoch:03d}, "
                f"Loss: {loss:.4f}, "
                f"Val Accuracy: {acc:.4f}, "
                f"Val Loss: {val_loss_ep:.4f}"
            )

    #load best model before testing
    if best_model_state is not None:
      model.load_state_dict(best_model_state)

    test_loss, test_acc = evaluate(model, test_loader)
    if verbose:
        print(
            f"[{name}] Best Val Loss: {best_val_loss:.4f} (Epoch {best_epoch:03d}) -> "
            f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.4f}"
        )

    return {
        "train_loss": train_loss,
        "val_acc": val_acc,
        "test_acc": test_acc,
        "avg_edges": sum(g.edge_index.size(1) for g in train_data) / len(train_data),
        "test_loss": test_loss, 
        "val_loss": val_loss,
        "best_val_loss": best_val_loss
    }


def main(model_name="gcn"):
    # 1. Load and split dataset
    train_data, val_data, test_data = load_dataset(
        name="PROTEINS",
        seed=42
    )

    results = {}

    # 2. Baseline without graph preprocessing
    results["Baseline"] = run_experiment(
        "Baseline", train_data, val_data, test_data, model_name=model_name
    )

    # 3. Control: same number of added edges per graph as SDRF, but random
    sdrf_splits = [
        sdrf_dataset(split, iterations=20, tau=5.0)
        for split in (train_data, val_data, test_data)
    ]
    random_splits = [
        random_edges_dataset(split, sdrf_split)
        for split, sdrf_split in zip((train_data, val_data, test_data), sdrf_splits)
    ]
    results["Random edges"] = run_experiment("Random edges", *random_splits, model_name=model_name)

    # 4. SDRF-rewired graphs
    results["SDRF"] = run_experiment("SDRF", *sdrf_splits, model_name=model_name)

    # 5. GTR (greedy total resistance) rewiring
    gtr_splits = [
        gtr_dataset(split, iterations=20)
        for split in (train_data, val_data, test_data)
    ]
    results["GTR"] = run_experiment("GTR", *gtr_splits, model_name=model_name)

    # 6. Plots
    for path in generate_all(results):
        print(f"Saved plot: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str.lower, choices=MODELS, default="gcn")
    args = parser.parse_args()
    main(model_name=args.model)
