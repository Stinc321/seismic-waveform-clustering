import numpy as np

from seismic_cluster.clusterers import cluster, som_grid_shape


def test_som_grid_shape():
    assert [som_grid_shape(k) for k in (3, 4, 7, 8, 9, 12, 18)] == [(1, 3), (2, 2), (1, 7), (2, 4), (3, 3), (3, 4), (3, 6)]


def _blobs(seed=0):
    rng = np.random.default_rng(seed)
    centers = np.array([[0, 0], [8, 0], [0, 8], [8, 8]], dtype=float)
    y = np.repeat(np.arange(4), 150)
    return (centers[y] + rng.normal(0, 0.5, (len(y), 2))).astype(np.float32), y


def test_som_proto_recovers_blobs_and_reuses_training():
    from sklearn.metrics import adjusted_rand_score

    Z, y = _blobs()
    params = {"grid": [6, 6], "n_iterations": 3000, "proto_n_init": 5}
    cache = {}
    lab4, info4 = cluster("som_proto", Z, 4, seed=0, params=params, cache=cache)
    assert adjusted_rand_score(y, lab4) > 0.95
    assert len(cache) == 1
    lab6, info6 = cluster("som_proto", Z, 6, seed=0, params=params, cache=cache)
    assert len(cache) == 1                                   # SOM treinado uma única vez para todos os k
    assert info6["time_som_train_s"] == info4["time_som_train_s"]
    assert len(np.unique(lab6)) == 6
    assert info4["grid"] == "6x6"


def test_som_proto_k_larger_than_used_prototypes():
    Z, _ = _blobs()
    lab, info = cluster("som_proto", Z, 30, seed=0, params={"grid": [3, 3], "n_iterations": 500, "proto_n_init": 1})
    assert info["k_effective"] <= 9 and len(np.unique(lab)) <= 9
