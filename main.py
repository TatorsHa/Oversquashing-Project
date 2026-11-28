import torch
from preprocessing.load_datasets import load_dataset, create_loaders
from train_models import train, evaluate
from models import gcn

def main():
    torch.manual_seed(42)

    # 1. Load and split dataset
    train_data, val_data, test_data = load_dataset(
        name="ENZYMES",
        seed=42
    )

    # 2. Graph preprocessing
    # TODO: Implement preprocessing methods

    # 3. Create DataLoaders
    train_loader, val_loader, test_loader = create_loaders(
        train_data,
        val_data,
        test_data,
        batch_size=32
    )

    # 4. Initialize GCN
    model = gcn.GCN(
        input_dim=train_data[0].num_node_features,
        hidden_dim=64,
        output_dim=6
    )

    # 5. Initialize optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.01,
        weight_decay=5e-4
    )

    # 6. Training loop
    for epoch in range(1, 101):
        loss = train(model, train_loader, optimizer)
        val_acc = evaluate(model, val_loader)

        print(
            f"Epoch: {epoch:03d}, "
            f"Loss: {loss:.4f}, "
            f"Val Accuracy: {val_acc:.4f}"
        )

    # 7. Final evaluation
    test_acc = evaluate(model, test_loader)

    print(f"Test Accuracy: {test_acc:.4f}")

if __name__ == "__main__":
    main()
