"""Redutores de dimensionalidade. Nenhuma função aqui recebe rótulos (evita vazamento por construção)."""
from __future__ import annotations

import warnings

import numpy as np

STOCHASTIC = {"none": False, "pca": False, "opentsne": True, "umap": True}


def is_stochastic(name: str) -> bool:
    return STOCHASTIC[name]


def reduce(name: str, X: np.ndarray, params: dict, seed: int = 0, n_jobs: int = 1):
    """Ajusta o redutor sobre X e devolve (Z, info).

    Observação metodológica: PCA é determinístico e linear; openTSNE e UMAP são não lineares e dependem de
    semente. Todos são ajustados sobre o MESMO conjunto X que será agrupado (abordagem transdutiva, usual em
    agrupamento não supervisionado), sem acesso aos rótulos.
    """
    X = np.asarray(X, dtype=np.float32)

    if name == "none":
        return X, {}

    if name == "pca":
        from sklearn.decomposition import PCA

        model = PCA(n_components=params["n_components"], svd_solver="full")
        Z = model.fit_transform(X)
        evr = model.explained_variance_ratio_
        return Z.astype(np.float32), {
            "n_components_": int(model.n_components_),
            "explained_variance_ratio": [float(v) for v in evr[:20]],
            "explained_variance_total": float(evr.sum()),
        }

    if name == "opentsne":
        from openTSNE import TSNE as OpenTSNE

        model = OpenTSNE(
            n_components=params.get("n_components", 2),
            perplexity=params["perplexity"],
            initialization=params.get("initialization", "pca"),
            metric=params.get("metric", "euclidean"),
            n_iter=params.get("n_iter", 500),
            early_exaggeration_iter=params.get("early_exaggeration_iter", 250),
            n_jobs=n_jobs,
            random_state=seed,
            verbose=False,
        )
        emb = model.fit(X)  # TSNEEmbedding: guarda o modelo e permite emb.transform(X_novo)
        return np.asarray(emb, dtype=np.float32), {"kl_divergence": float(emb.kl_divergence)}

    if name == "umap":
        import umap

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = umap.UMAP(
                n_neighbors=params["n_neighbors"],
                n_components=params["n_components"],
                min_dist=params.get("min_dist", 0.0),
                metric=params.get("metric", "euclidean"),
                random_state=seed,  # fixa a semente (execução de thread única; reprodutível)
                n_jobs=1,
            )
            Z = model.fit_transform(X)
        return Z.astype(np.float32), {}

    raise ValueError(f"redutor desconhecido: {name!r}")
