import numpy as np
from topology.node import Node
from scipy.sparse.csgraph import connected_components

def get_mixing_matrix(nodes: list[Node]) -> np.ndarray:
    node_to_ind = {}
    for i, node in enumerate(nodes):
        node_to_ind[node.address_] = i

    mixing_mat = np.array([[0]*len(nodes) for _ in range(len(nodes))])
    for i, node in enumerate(nodes):
        avg_weight = 1/(len(node.neighbors) + 1)
        mixing_mat[i][i] = avg_weight
        for neighbor in node.neighbors:
            neighbor_ind = node_to_ind[neighbor.address_]
            mixing_mat[i][neighbor_ind] = avg_weight
    
    return mixing_mat

def is_irreducible(W: np.ndarray) -> bool:
    n_components, labels = connected_components(
        W,
        directed=True,
        connection="strong"
    )

    if n_components == 1:
        print("W is irreducible")
        return True
    else:
        print("W is reducible")
        return False

def get_equilibrium_vector(W: np.ndarray) -> np.ndarray:
    eigenvalues, eigenvectors = np.linalg.eig(W)

    i = np.asarray(np.isclose(eigenvalues, 1)).nonzero()[0][0]
    pi = eigenvectors[:, i]

    if np.max(np.abs(pi.imag)) > 1e-10:
        raise ValueError("Significant imaginary component in equilibrium vector")

    pi = pi.real

    # Choose the positive orientation
    if pi.sum() < 0:
        pi = -pi

    # Normalize to sum to 1
    pi /= pi.sum()

    return pi

def get_general_spectral_gap(W: np.ndarray, pi: np.ndarray) -> float:
    one_vec = np.ones(W.shape[0])
    A = W - np.outer(pi, one_vec)

    Pi = np.diag(np.sqrt(pi))
    spec_gap = np.linalg.inv(Pi) @ A @ Pi

    return np.linalg.norm(spec_gap, 2)

def get_equilibrium_skewness(pi: np.ndarray) -> float:
    return max(pi)/min(pi)