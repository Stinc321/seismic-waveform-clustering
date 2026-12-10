"""Painéis de mapas e inlines a partir dos rótulos previstos (uma execução representativa por método)."""
from __future__ import annotations

import numpy as np

from .analysis import add_method
from .experiment import load_predictions
from .plotting import render_clusters


def representative_run(d: np.ndarray | object, reducer_short: str, clusterer_short: str, k: int):
    """Linha (execução) com a ARI MEDIANA entre as sementes, para o método e k dados (evita escolher a melhor/pior).

    A mediana usa o ARI (rótulos) apenas para ESCOLHER qual semente exibir; a semente escolhida é devolvida e deve
    ser citada na legenda da figura.
    """
    sub = d[(d["reducer_short"] == reducer_short) & (d["clusterer_short"] == clusterer_short) & (d["k"] == k)]
    sub = sub.sort_values(["ari", "seed"])
    return sub.iloc[(len(sub) - 1) // 2]


def build_panels(cfg_c: dict, df, arrays: dict, ref: dict, clusterers: list[str], k: int):
    """Imagens RGB dos agrupamentos de cada (família de redutor, agrupador), na condição de cfg_c.

    Retorna (panels, seeds): panels[(família, agrupador)] = RGB (ny, nx, 3); seeds[(família, agrupador)] = semente usada.
    """
    d = add_method(df[df["condition"] == cfg_c["_condition"]["label"]])
    y, idx, shape = arrays["y"], arrays["idx"], tuple(int(v) for v in arrays["shape"])
    panels, seeds = {}, {}
    cache: dict[str, dict] = {}
    for fam, short in ref.items():
        for cl in clusterers:
            row = representative_run(d, short, cl, k)
            preds = cache.setdefault(row["job_id"], load_predictions(cfg_c, row["job_id"]))
            lab = preds[f"{row['clusterer_label']}|k{k}"]
            panels[(fam, cl)] = render_clusters(lab, y, idx, shape)
            seeds[(fam, cl)] = int(row["seed"])
    return panels, seeds
