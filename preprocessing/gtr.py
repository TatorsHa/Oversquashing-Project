import networkx as nx
import numpy as np
import torch

from torch_geometric.data import Data

def gtr_dataset(
    dataset,
    iterations: int = 10
):

    return [
        gtr_preprocess(
            graph,
            iterations=iterations
        )
        for graph in dataset
    ]

def effective_resistance_matrix(L_plus):

    diagonal = np.diag(L_plus)

    R = (
        diagonal[:, None]
        + diagonal[None, :]
        - 2 * L_plus
    )

    return np.maximum(R, 0.0)

def biharmonic_distance_squared(L_plus):

    M = L_plus @ L_plus

    diagonal = np.diag(M)

    B_squared = (
        diagonal[:, None]
        + diagonal[None, :]
        - 2 * M
    )

    return np.maximum(B_squared, 0.0)

def find_best_edge(G: nx.Graph):

    nodes = sorted(G.nodes())
    n = len(nodes)

    if n < 2:
        return None, -np.inf

    # Adjacency matrix
    A = nx.to_numpy_array(
        G,
        nodelist=nodes,
        weight=None,
        dtype=float
    )

    # Degree matrix
    D = np.diag(A.sum(axis=1))

    # Unnormalized graph Laplacian
    L = D - A

    # Moore-Penrose pseudoinverse
    L_plus = np.linalg.pinv(L, hermitian=True)

    # Effective resistance
    R = effective_resistance_matrix(L_plus)

    # Squared biharmonic distance
    B_squared = biharmonic_distance_squared(L_plus)

    # Expected reduction in total resistance
    scores = n * B_squared / (1 + R)

    # Only consider non-existing undirected edges
    valid = np.triu(A == 0, k=1)

    scores[~valid] = -np.inf

    # No possible new edges
    if not np.any(valid):
        return None, -np.inf

    # Find highest scoring edge
    u, v = np.unravel_index(
        np.argmax(scores),
        scores.shape
    )

    return (nodes[u], nodes[v]), scores[u, v]

def gtr(
    G: nx.Graph,
    iterations: int = 10
) -> nx.Graph:

    G = G.copy()

    components = [
        sorted(component)
        for component in nx.connected_components(G)
    ]

    for _ in range(iterations):

        best_edge = None
        best_score = -np.inf

        # Evaluate each connected component
        for component in components:

            subgraph = G.subgraph(component)

            edge, score = find_best_edge(subgraph)

            if edge is not None and score > best_score:

                best_edge = edge
                best_score = score

        # Stop if no new edges can be added
        if best_edge is None:
            break

        # Add the best edge
        G.add_edge(*best_edge)

    return G

def gtr_preprocess(
    data: Data,
    iterations: int = 10
) -> Data:

    # Convert PyG graph to NetworkX
    G = nx.Graph()

    G.add_nodes_from(range(data.num_nodes))

    G.add_edges_from(
        data.edge_index.t().cpu().tolist()
    )

    G.remove_edges_from(nx.selfloop_edges(G))

    # Apply GTR
    G = gtr(
        G,
        iterations=iterations
    )

    # Convert back to PyTorch Geometric
    edges = []

    for u, v in G.edges():
        edges.append([u, v])
        edges.append([v, u])

    edge_index = (
        torch.tensor(edges, dtype=torch.long)
        .reshape(-1, 2)
        .t()
        .contiguous()
    )

    # Preserve node features and graph labels
    result = data.clone()

    result.edge_index = edge_index.to(
        data.edge_index.device
    )

    return result