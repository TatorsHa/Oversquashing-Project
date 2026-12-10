import networkx as nx
import numpy as np
import torch

from torch_geometric.data import Data

def sdrf(
    G: nx.Graph,
    iterations: int = 10,
    tau: float = 5.0,
    C_plus: float = float("inf"),
    seed: int = 42
) -> nx.Graph:

    G = G.copy()
    rng = np.random.default_rng(seed)

    for _ in range(iterations):

        # Calculate curvature of every edge
        curvatures = {
            (i, j): balanced_forman_curvature(G, i, j)
            for i, j in G.edges()
        }

        if not curvatures:
            break

        # Find edge with minimum curvature
        i, j = min(curvatures, key=curvatures.get)

        # Find potential new edges
        candidates = get_candidate_edges(G, i, j)

        if not candidates:
            break

        # Calculate curvature improvements
        improvements = curvature_improvements(
            G, i, j, candidates
        )

        # Sample a candidate using softmax
        k, l = select_edge(
            candidates, improvements, tau, rng
        )

        # Permanently add selected edge
        G.add_edge(k, l)

        # Optional edge removal
        if not np.isinf(C_plus):

            # Recalculate curvature after adding edge
            curvatures = {
                (u, v): balanced_forman_curvature(G, u, v)
                for u, v in G.edges()
            }

            u, v = max(curvatures, key=curvatures.get)

            if curvatures[(u, v)] > C_plus:
                G.remove_edge(u, v)

    return G



def balanced_forman_curvature(
    G: nx.Graph, i: int, j: int
) -> float:

    Ni = set(G.neighbors(i))
    Nj = set(G.neighbors(j))

    di = len(Ni)
    dj = len(Nj)

    if min(di, dj) == 1:
        return 0.0

    # Common neighbors (triangles)
    triangles = Ni & Nj
    num_triangles = len(triangles)

    # Neighbors exclusive to either endpoint
    Si = Ni - Nj - {j}
    Sj = Nj - Ni - {i}

    # Count chordless 4-cycles
    squares_i = {}
    squares_j = {}

    for k in Si:
        for l in Sj:
            if G.has_edge(k, l):
                squares_i[k] = squares_i.get(k, 0) + 1
                squares_j[l] = squares_j.get(l, 0) + 1

    # Maximum 4-cycle degeneracy
    gamma_max = max(
        list(squares_i.values())
        + list(squares_j.values()),
        default=0
    )

    dmax = max(di, dj)
    dmin = min(di, dj)

    # Degree contribution
    ric = 2 / di + 2 / dj - 2

    # Triangle contribution
    ric += 2 * num_triangles / dmax
    ric += num_triangles / dmin

    # Chordless 4-cycle contribution
    if gamma_max > 0:
        ric += (
            len(squares_i) + len(squares_j)
        ) / (gamma_max * dmax)

    return ric


def get_candidate_edges(G: nx.Graph, i: int, j: int):

    # Closed neighborhoods B1(i) and B1(j)
    Bi = set(G.neighbors(i)) | {i}
    Bj = set(G.neighbors(j)) | {j}

    candidates = set()

    for k in Bi:
        for l in Bj:

            # No self-loops
            if k == l:
                continue

            # Only consider new edges
            if G.has_edge(k, l):
                continue

            # Avoid duplicate undirected edges
            candidates.add((min(k, l), max(k, l)))

    return sorted(candidates)

def curvature_improvements(
    G: nx.Graph,
    i: int,
    j: int,
    candidates
):

    original_ric = balanced_forman_curvature(G, i, j)

    improvements = []

    for k, l in candidates:

        # Temporarily add candidate edge
        G.add_edge(k, l)

        new_ric = balanced_forman_curvature(G, i, j)

        improvements.append(new_ric - original_ric)

        # Restore original graph
        G.remove_edge(k, l)

    return np.array(improvements, dtype=float)

def select_edge(candidates, improvements, tau, rng):

    if np.isinf(tau):
        index = np.argmax(improvements)
        return candidates[index]

    # Numerically stable softmax
    scores = tau * (improvements - improvements.max())

    probabilities = np.exp(scores)
    probabilities /= probabilities.sum()

    index = rng.choice(
        len(candidates),
        p=probabilities
    )

    return candidates[index]


def sdrf_preprocess(
    data: Data,
    iterations: int = 10,
    tau: float = 5.0,
    C_plus: float = float("inf"),
    seed: int = 42
) -> Data:

    # Convert PyG graph to NetworkX
    G = nx.Graph()

    G.add_nodes_from(range(data.num_nodes))

    G.add_edges_from(
        data.edge_index.t().cpu().tolist()
    )

    G.remove_edges_from(nx.selfloop_edges(G))

    # Apply SDRF
    G = sdrf(
        G,
        iterations=iterations,
        tau=tau,
        C_plus=C_plus,
        seed=seed
    )

    # Convert undirected edges back to PyG format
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

    # Preserve original graph data
    result = data.clone()
    result.edge_index = edge_index.to(data.edge_index.device)

    return result


def sdrf_dataset(
    dataset,
    iterations=10,
    tau=5.0,
    C_plus=float("inf"),
    seed=42
):

    processed = []

    for index, graph in enumerate(dataset):

        new_graph = sdrf_preprocess(
            graph,
            iterations=iterations,
            tau=tau,
            C_plus=C_plus,
            seed=seed + index
        )

        processed.append(new_graph)

    return processed