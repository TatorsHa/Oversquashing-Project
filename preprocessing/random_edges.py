import networkx as nx
import numpy as np
import torch


def _to_networkx(data):
    G = nx.Graph()
    G.add_nodes_from(range(data.num_nodes))
    G.add_edges_from(data.edge_index.t().cpu().tolist())
    G.remove_edges_from(nx.selfloop_edges(G))
    return G


def random_edges_preprocess(data, num_edges, seed=42):
    """Add up to `num_edges` random new undirected edges to a graph."""
    G = _to_networkx(data)
    rng = np.random.default_rng(seed)
    n = data.num_nodes

    max_new = n * (n - 1) // 2 - G.number_of_edges()
    target = min(num_edges, max_new)
    added = 0

    while added < target:
        i, j = rng.choice(n, size=2, replace=False)
        if not G.has_edge(int(i), int(j)):
            G.add_edge(int(i), int(j))
            added += 1

    edges = []
    for i, j in G.edges():
        edges.append([i, j])
        edges.append([j, i])

    edge_index = (
        torch.tensor(edges, dtype=torch.long)
        .reshape(-1, 2)
        .t()
        .contiguous()
    )

    result = data.clone()
    result.edge_index = edge_index.to(data.edge_index.device)
    return result


def random_edges_dataset(dataset, reference_dataset, seed=42):
    """Add, per graph, as many random edges as SDRF added in `reference_dataset`."""
    processed = []

    for index, (graph, reference) in enumerate(zip(dataset, reference_dataset)):
        num_edges = (
            _to_networkx(reference).number_of_edges()
            - _to_networkx(graph).number_of_edges()
        )
        processed.append(
            random_edges_preprocess(graph, num_edges, seed=seed + index)
        )

    return processed
