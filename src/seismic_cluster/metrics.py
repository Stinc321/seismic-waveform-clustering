"""Métricas de validação EXTERNA. É o único ponto do pipeline que recebe os rótulos verdadeiros."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, homogeneity_completeness_v_measure

MAIN = ["ari", "ami"]                       # métricas principais (ajustadas ao acaso)
AUX = ["homogeneity", "completeness"]       # diagnóstico: homogeneity cai no under, completeness cai no over


def external_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """ARI e AMI (principais); homogeneity e completeness (auxiliares, diagnóstico de under/overclustering).

      ari / ami    -> ajustadas ao acaso (≈ 0 para agrupamento aleatório); ARI conta pares (dominado pela classe grande),
                      AMI usa informação mútua.
      homogeneity  -> cada cluster contém (quase) só uma classe. Cai no UNDERclustering (classes fundidas).
      completeness -> cada classe cai (quase) toda num único cluster. Cai no OVERclustering (classes partidas).
    """
    h, c, _ = homogeneity_completeness_v_measure(y_true, y_pred)
    return {
        "ari": float(adjusted_rand_score(y_true, y_pred)),
        "ami": float(adjusted_mutual_info_score(y_true, y_pred)),
        "homogeneity": float(h),
        "completeness": float(c),
        "n_nonempty": int(len(np.unique(y_pred))),
    }


def contingency(y_true: np.ndarray, y_pred: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Matriz de contingência (classes x clusters); clusters renumerados 0..K-1 (vazios são descartados)."""
    ci = np.searchsorted(classes, y_true)
    _, pi = np.unique(y_pred, return_inverse=True)
    n_cl = int(pi.max()) + 1
    return np.bincount(ci * n_cl + pi, minlength=len(classes) * n_cl).reshape(len(classes), n_cl)


def class_diagnostics(y_true: np.ndarray, y_pred: np.ndarray, classes: np.ndarray) -> dict:
    """Destino de cada classe verdadeira no agrupamento (fusão = under, divisão = over).

    Para cada classe c:
      cluster modal   u*(c) = cluster que mais contém traços de c
      dom_c           = classe dominante de u*(c).  dom_c == c  -> c é RECUPERADA;  dom_c != c -> c foi ABSORVIDA
                        (fundida) por uma classe maior que domina seu cluster modal.
      rec_c           = fração de c que está em u*(c) (1 = classe inteira num só cluster).
      spl_c           = nº EFETIVO de clusters que dividem c, exp(entropia) (1 = não dividida; 2 = dividida ao meio).
    n_recovered = nº de classes recuperadas.
    """
    cm = contingency(y_true, y_pred, classes)
    n_c = cm.sum(axis=1)
    modal = cm.argmax(axis=1)                          # cluster modal de cada classe
    dominant = cm.argmax(axis=0)                       # classe dominante de cada cluster
    out = {}
    rec = cm[np.arange(len(classes)), modal] / np.maximum(n_c, 1)
    p = cm / np.maximum(n_c[:, None], 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.nansum(np.where(p > 0, p * np.log(p), 0.0), axis=1)
    spl = np.exp(ent)
    n_rec = 0
    for i, c in enumerate(classes):
        d = int(classes[dominant[modal[i]]])
        out[f"dom_c{int(c)}"] = d
        out[f"rec_c{int(c)}"] = float(rec[i])
        out[f"spl_c{int(c)}"] = float(spl[i])
        n_rec += int(d == int(c))
    out["n_recovered"] = n_rec
    return out


def scenario(k: int, k_true: int) -> str:
    """under (k < k_true), exact (k == k_true) ou over (k > k_true)."""
    if k < k_true:
        return "under"
    if k > k_true:
        return "over"
    return "exact"
