import numpy as np
from sklearn.model_selection import train_test_split
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader


def load_dataset(name="ENZYMES", seed=42):
    dataset = TUDataset(
        root="data",
        name=name,
        use_node_attr=True
    )

    indices = np.arange(len(dataset))
    labels = np.array([graph.y.item() for graph in dataset])

    train_idx, temp_idx = train_test_split(
        indices,
        test_size=0.2,
        stratify=labels,
        random_state=seed
    )

    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.5,
        stratify=labels[temp_idx],
        random_state=seed
    )

    train_data = [dataset[int(i)] for i in train_idx]
    val_data = [dataset[int(i)] for i in val_idx]
    test_data = [dataset[int(i)] for i in test_idx]

    return train_data, val_data, test_data

def create_loaders(train_data, val_data, test_data, batch_size=32):
    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True
    )

    val_loader = DataLoader(
        val_data, batch_size=batch_size, shuffle=False
    )

    test_loader = DataLoader(
        test_data, batch_size=batch_size, shuffle=False
    )

    return train_loader, val_loader, test_loader