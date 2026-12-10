"""Algoritmos de agrupamento. Nenhuma função aqui recebe rótulos verdadeiros."""
from __future__ import annotations

import warnings

import numpy as np


def som_grid_shape(k: int, layout: str = "auto") -> tuple[int, int]:
    """Forma (linhas, colunas) da grade do SOM com exatamente k neurônios.

    auto : k primo ou k < 4 -> 1 x k (não há retângulo possível); caso contrário, o retângulo mais próximo de um
           quadrado (k=4: 2x2, k=6: 2x3, k=9: 3x3, k=12: 3x4, k=16: 4x4, k=18: 3x6).
    line : sempre 1 x k.
    """
    if layout == "line" or k < 4:
        return 1, k
    if layout != "auto":
        raise ValueError(f"layout desconhecido: {layout!r} (use 'auto' ou 'line')")
    for r in range(int(np.sqrt(k)), 1, -1):
        if k % r == 0:
            return r, k // r
    return 1, k  # primo


def cluster(name: str, Z: np.ndarray, k: int, seed: int = 0, params: dict | None = None):
    """Agrupa Z (N, d) em k clusters. Retorna (labels (N,), info dict)."""
    params = params or {}
    Z = np.asarray(Z, dtype=np.float64) if name == "gmm" else np.asarray(Z, dtype=np.float32)

    if name == "kmeans":
        from sklearn.cluster import KMeans

        model = KMeans(
            n_clusters=k,
            n_init=params.get("n_init", 10),
            max_iter=params.get("max_iter", 300),
            random_state=seed,
        )
        labels = model.fit_predict(Z)
        return labels, {"inertia": float(model.inertia_)}

    if name == "gmm":
        from sklearn.mixture import GaussianMixture

        # Regularização relativa: mesmo significado em espaços de escalas distintas (PCA, t-SNE, UMAP)
        reg = float(params.get("reg_covar_rel", 1e-6)) * float(Z.var(axis=0).mean())
        model = GaussianMixture(
            n_components=k,
            covariance_type=params.get("covariance_type", "full"),
            n_init=params.get("n_init", 3),
            max_iter=params.get("max_iter", 300),
            reg_covar=reg,
            random_state=seed,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(Z)
        labels = model.predict(Z)
        return labels, {"bic": float(model.bic(Z)), "aic": float(model.aic(Z)), "converged": bool(model.converged_)}

    if name == "som":
        from minisom import MiniSom
        from scipy.spatial.distance import cdist

        rows, ncols = som_grid_shape(k, params.get("layout", "auto"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # sigma >= largura da grade 1 x k gera apenas um aviso
            som = MiniSom(
                rows,
                ncols,
                Z.shape[1],
                sigma=params.get("sigma", 1.0),
                learning_rate=params.get("learning_rate", 0.5),
                neighborhood_function=params.get("neighborhood_function", "gaussian"),
                random_seed=seed,
            )
            som.random_weights_init(Z)
            som.train(Z, int(params.get("n_iterations", 100_000)), random_order=True)
        codebook = som.get_weights().reshape(rows * ncols, -1)
        d = cdist(Z, codebook)
        labels = d.argmin(axis=1)
        return labels, {"quantization_error": float(d.min(axis=1).mean()), "grid": f"{rows}x{ncols}"}

    raise ValueError(f"agrupador desconhecido: {name!r}")
