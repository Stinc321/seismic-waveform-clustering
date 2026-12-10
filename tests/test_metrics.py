import numpy as np

from seismic_cluster.metrics import best_f1_per_class, class_diagnostics, external_metrics


def _labels():
    # fundo grande (classe 1) e duas estruturas pequenas
    return np.array([1] * 80 + [2] * 10 + [3] * 10)


def test_perfect_clustering():
    y = _labels()
    m = external_metrics(y, y.copy(), background=1)
    for key in ("ari", "ami", "f1_macro", "ari_struct", "ami_struct", "homogeneity", "completeness"):
        assert np.isclose(m[key], 1.0), key


def test_lost_small_class():
    y = _labels()
    pred = y.copy()
    pred[y == 3] = 1                       # a classe 3 (10%) é engolida pelo fundo
    m = external_metrics(y, pred, background=1)
    d = class_diagnostics(y, pred, np.unique(y))
    assert np.isclose(d["f1_c1"], 2 * 80 / (80 + 90))
    assert np.isclose(d["f1_c2"], 1.0)
    assert np.isclose(d["f1_c3"], 2 * 10 / (10 + 90))        # a perda fica concentrada na classe engolida
    assert np.isclose(m["f1_macro"], np.mean([d["f1_c1"], d["f1_c2"], d["f1_c3"]]))
    assert d["dom_c3"] == 1 and d["n_recovered"] == 2


def test_splitting_background_is_not_penalized_like_losing_a_structure():
    y = _labels()
    split_bg = y.copy()
    split_bg[np.flatnonzero(y == 1)[:40]] = 7                 # fundo dividido ao meio; estruturas intactas
    m = external_metrics(y, split_bg, background=1)
    assert m["ari_struct"] == 1.0 and m["ami_struct"] == 1.0  # as estruturas continuam perfeitas
    assert m["ari"] < 0.6                                     # o ARI global cai muito só por causa do fundo


def test_split_lowers_best_f1():
    y = _labels()
    pred = y.copy()
    pred[np.flatnonzero(y == 2)[:5]] = 9    # classe 2 dividida ao meio
    f1 = best_f1_per_class(y, pred, np.unique(y))
    assert np.isclose(f1[1], 2 * 5 / (10 + 5))
    d = class_diagnostics(y, pred, np.unique(y))
    assert np.isclose(d["spl_c2"], 2.0)


def test_struct_metrics_nan_without_background():
    y = _labels()
    m = external_metrics(y, y.copy())
    assert np.isnan(m["ari_struct"]) and np.isnan(m["ami_struct"])
