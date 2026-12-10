import numpy as np
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.utils import degree


MAX_DEGREE = 50


def _with_features(graph):
    # Datasets such as REDDIT-BINARY, IMDB-BINARY and COLLAB have no node features, and
    # constant features give a GCN nothing to separate classes with. Use the (capped)
    # one-hot degree of the original graph; rewiring later keeps these features fixed.
    if graph.x is None:
        degrees = degree(graph.edge_index[0], num_nodes=graph.num_nodes).long()
        graph.x = F.one_hot(degrees.clamp(max=MAX_DEGREE), MAX_DEGREE + 1).float()
    return graph


def load_dataset(name="ENZYMES", seed=42, max_graphs=None, max_nodes=None):
    dataset = TUDataset(
        root="data",
        name=name,
        use_node_attr=True
    )

    indices = np.arange(len(dataset))

    if max_nodes is not None:
        indices = np.array([i for i in indices if dataset[int(i)].num_nodes <= max_nodes])

    labels = np.zeros(len(dataset), dtype=int)
    labels[indices] = [dataset[int(i)].y.item() for i in indices]

    if max_graphs is not None and max_graphs < len(indices):
        indices, _ = train_test_split(
            indices,
            train_size=max_graphs,
            stratify=labels[indices],
            random_state=seed
        )

    train_idx, temp_idx = train_test_split(
        indices,
        test_size=0.2,
        stratify=labels[indices],
        random_state=seed
    )

    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.5,
        stratify=labels[temp_idx],
        random_state=seed
    )

    train_data = [_with_features(dataset[int(i)]) for i in train_idx]
    val_data = [_with_features(dataset[int(i)]) for i in val_idx]
    test_data = [_with_features(dataset[int(i)]) for i in test_idx]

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