"""Algoritmos de agrupamento. Nenhuma função aqui recebe rótulos verdadeiros."""
from __future__ import annotations

import json
import time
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


def _train_som_grid(Z: np.ndarray, seed: int, params: dict) -> dict:
    """Treina UM SOM grande (independe de k) e devolve codebook, BMU de cada traço e nº de traços por protótipo."""
    from minisom import MiniSom
    from scipy.spatial.distance import cdist

    rows, ncols = (int(v) for v in params.get("grid", (10, 10)))
    sigma = params.get("sigma")
    sigma = float(max(rows, ncols) / 2.0) if sigma is None else float(sigma)   # vizinhança inicial ~ metade da grade
    kw = dict(sigma=sigma, learning_rate=params.get("learning_rate", 0.5),
              neighborhood_function=params.get("neighborhood_function", "gaussian"), random_seed=seed)
    decay = params.get("sigma_decay_function", "linear_decay_to_one")   # termina com vizinhança ~1 (refino local)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            som = MiniSom(rows, ncols, Z.shape[1], sigma_decay_function=decay, **kw)
        except TypeError:   # MiniSom antigo (< 2.3.2) não tem sigma_decay_function
            som = MiniSom(rows, ncols, Z.shape[1], **kw)
            decay = "asymptotic_decay (padrão do MiniSom instalado)"
        som.random_weights_init(Z)
        som.train(Z, int(params.get("n_iterations", 100_000)), random_order=True)
    codebook = som.get_weights().reshape(rows * ncols, -1).astype(np.float64)
    d = cdist(Z, codebook)
    bmu = d.argmin(axis=1)
    return {"codebook": codebook, "bmu": bmu, "hits": np.bincount(bmu, minlength=rows * ncols),
            "qe": float(d[np.arange(len(bmu)), bmu].mean()), "grid": f"{rows}x{ncols}", "sigma": sigma, "decay": decay}


def cluster(name: str, Z: np.ndarray, k: int, seed: int = 0, params: dict | None = None, cache: dict | None = None):
    """Agrupa Z (N, d) em k clusters. Retorna (labels (N,), info dict).

    cache: dicionário opcional, válido para UM Z e UMA semente (um job); usado pelo som_proto para treinar o SOM
    uma única vez e reaproveitá-lo em todos os valores de k.
    """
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

    if name == "som_proto":
        # SOM em duas etapas (v4): SOM grande (ex.: 10x10), independente de k, e depois k-Means PONDERADO pelo nº de
        # traços de cada protótipo, só sobre os protótipos não vazios. Cada traço herda o cluster do seu BMU.
        # A topologia deixa de mudar com k (na v3, k=7 -> 1x7, k=8 -> 2x4, k=9 -> 3x3).
        from sklearn.cluster import KMeans

        key = ("som_proto", json.dumps({k_: v for k_, v in params.items() if k_ not in ("proto_n_init",)}, sort_keys=True,
                                       default=str), int(seed))
        som = cache.get(key) if cache is not None else None
        if som is None:
            t0 = time.perf_counter()
            som = _train_som_grid(np.asarray(Z, dtype=np.float32), seed, params)
            som["t_train"] = time.perf_counter() - t0
            if cache is not None:
                cache[key] = som
        used = np.flatnonzero(som["hits"] > 0)
        k_eff = int(min(k, len(used)))
        km = KMeans(n_clusters=k_eff, n_init=int(params.get("proto_n_init", 10)), random_state=seed)
        proto_lab = np.full(len(som["hits"]), -1)
        proto_lab[used] = km.fit_predict(som["codebook"][used], sample_weight=som["hits"][used].astype(np.float64))
        labels = proto_lab[som["bmu"]]
        return labels, {"quantization_error": som["qe"], "grid": som["grid"], "sigma0": som["sigma"],
                        "sigma_decay": som["decay"], "n_prototypes_used": int(len(used)), "k_effective": k_eff,
                        "time_som_train_s": float(som["t_train"])}

    raise ValueError(f"agrupador desconhecido: {name!r}")
