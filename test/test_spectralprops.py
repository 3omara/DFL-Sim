import numpy as np
from topology.spectralprops import *

W_sparse = np.array([
    [0.5, 0.0, 0.0, 0.0, 0.5],
    [0.5, 0.5, 0.0, 0.0, 0.0],
    [0.0, 0.5, 0.5, 0.0, 0.0],
    [0.0, 0.0, 0.5, 0.5, 0.0],
    [0.0, 0.0, 0.0, 0.5, 0.5],
])
W_full = np.array([[1/10] * 10 for _ in range(10)])

def test_get_equilibrium_vector_fully_connected():
    pi = get_equilibrium_vector(W_full) 
    assert np.all(pi > 0)
    assert np.isclose(pi.sum(), 1)
    assert np.allclose(W_full @ pi, pi)

def test_get_equilibrium_vector_sparse():
    pi = get_equilibrium_vector(W_sparse) 
    assert np.all(pi > 0)
    assert np.isclose(pi.sum(), 1)
    assert np.allclose(W_sparse @ pi, pi)

def test_get_general_spectral_gap_fully_connected():
    pi = get_equilibrium_vector(W_full)
    lamda = get_general_spectral_gap(W_full, pi)
    n = W_full.shape[0]
    one_vec = np.ones(n)
    spec_gap = np.linalg.norm(W_full - np.outer(one_vec, one_vec)/n, 2)
    assert np.isclose(lamda, 0.0)
    assert np.isclose(lamda, spec_gap)

def test_get_general_spectral_gap_sparse():
    pi = get_equilibrium_vector(W_sparse)
    lamda = get_general_spectral_gap(W_sparse, pi)
    assert 1.0 > lamda
    assert lamda > 0.5