import numpy as np
import pandas as pd

from seismic_cluster.analysis import critical_difference, k_selection, nemenyi_cd


def test_nemenyi_cd_matches_demsar_table():
    # Demšar (2006), tabela 5a: q_0.05 = 2.728 para 5 classificadores
    assert np.isclose(nemenyi_cd(5, 1) / np.sqrt(5 * 6 / 6.0), 2.728, atol=1e-3)


def _fake(n_seeds=10):
    rows = []
    rng = np.random.default_rng(0)
    for seed in range(n_seeds):
        for red, base in (("none", 0.9), ("pca", 0.85), ("umap", 0.5)):
            for k in (3, 6, 9, 12):
                ari = base - 0.05 * abs(k - 9) / 3 + rng.normal(0, 0.01)
                rows.append({"condition": "10 dB", "snr_db": 10.0, "seed": seed, "k": k, "k_true": 9, "reducer": red,
                             "reducer_params": "{}" if red == "none" else '{"n_components": 2}' if red == "pca" else
                             '{"n_neighbors": 15, "n_components": 2}', "reducer_label": red,
                             "clusterer": "kmeans", "clusterer_params": "{}", "clusterer_label": "kmeans",
                             "ari": ari, "ami": ari, "f1_macro": ari - 0.1, "silhouette_internal": -abs(k - 6),
                             "calinski_harabasz": -abs(k - 9), "davies_bouldin": abs(k - 12), "bic": np.nan, "aic": np.nan})
    return pd.DataFrame(rows)


def test_critical_difference_orders_methods():
    res = critical_difference(_fake(), "ari", 9, "10 dB")
    assert res["ranks"].index[0].startswith("Sem redução")
    assert res["ranks"].index[-1].startswith("UMAP")


def test_k_selection_new_criteria_and_metric():
    sel = k_selection(_fake(), criteria=("silhouette_internal", "calinski_harabasz", "davies_bouldin", "bic"), metric="f1_macro")
    picked = sel.groupby("criterion")["k_selected"].agg(lambda s: s.mode()[0]).to_dict()
    assert picked == {"Silhouette": 6, "Calinski-Harabasz": 9, "Davies-Bouldin": 12}   # BIC ausente => ignorado
    assert "f1_macro_best" in sel.columns and (sel["regret"] >= 0).all()
