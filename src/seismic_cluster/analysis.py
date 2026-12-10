"""Tabelas, escolha de k, destino das classes (fusão/divisão) e testes estatísticos sobre os resultados.

Métricas principais: ARI e AMI. Auxiliares (diagnóstico de under/overclustering): homogeneity e completeness.
Todas as funções recebem o DataFrame consolidado (run_conditions / load_all_results), com a coluna `condition`.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

MAIN = ["ari", "ami"]
AUX = ["homogeneity", "completeness"]
METRICS_ALL = MAIN + AUX
METRIC_NAMES = {"ari": "ARI", "ami": "AMI", "homogeneity": "Homogeneidade", "completeness": "Completude"}

REDUCER_NAMES = {"none": "Sem redução", "pca": "PCA", "opentsne": "openTSNE", "umap": "UMAP"}
CLUSTERER_NAMES = {"kmeans": "k-Means", "gmm": "GMM", "som": "SOM"}


# ----------------------------------------------------------------------------- nomes curtos
def _short_reducer(name: str, params: dict) -> str:
    if name == "none":
        return "Sem redução"
    if name == "pca":
        n = params["n_components"]
        return f"PCA ({n} comp.)" if float(n) >= 1 else f"PCA ({float(n) * 100:.0f}% var.)"
    if name == "opentsne":
        return f"openTSNE (perp. {params['perplexity']})"
    if name == "umap":
        return f"UMAP (viz. {params['n_neighbors']}, d={params['n_components']})"
    return name


def _short_clusterer(name: str, params: dict) -> str:
    if name == "gmm":
        return f"GMM ({params.get('covariance_type', 'full')})"
    return CLUSTERER_NAMES.get(name, name)


def add_method(df: pd.DataFrame) -> pd.DataFrame:
    """Acrescenta: method (nome longo), reducer_short, clusterer_short, method_short."""
    df = df.copy()
    df["method"] = df["reducer_label"] + " + " + df["clusterer_label"]
    if "reducer_short" not in df.columns:
        rs = {(r, p): _short_reducer(r, json.loads(p)) for r, p in df[["reducer", "reducer_params"]].drop_duplicates().itertuples(index=False)}
        cs = {(c, p): _short_clusterer(c, json.loads(p)) for c, p in df[["clusterer", "clusterer_params"]].drop_duplicates().itertuples(index=False)}
        df["reducer_short"] = [rs[x] for x in zip(df["reducer"], df["reducer_params"])]
        df["clusterer_short"] = [cs[x] for x in zip(df["clusterer"], df["clusterer_params"])]
        df["method_short"] = df["reducer_short"] + " + " + df["clusterer_short"]
    return df


def condition_order(df: pd.DataFrame) -> list[str]:
    """Condições da menos para a mais ruidosa (sem ruído primeiro, depois SNR decrescente)."""
    c = df[["condition", "snr_db"]].drop_duplicates()
    c = c.assign(_s=c["snr_db"].fillna(np.inf)).sort_values("_s", ascending=False)
    return c["condition"].tolist()


# ----------------------------------------------------------------------------- resumos
def summarize(df: pd.DataFrame, metrics=METRICS_ALL, by=("condition", "reducer_short", "clusterer_short", "k")) -> pd.DataFrame:
    """Média, desvio-padrão (ddof=1) e nº de sementes, por configuração."""
    by = list(by)
    g = df.groupby(by)[list(metrics)]
    mean, std = g.mean().add_suffix("_mean"), g.std(ddof=1).add_suffix("_std")
    n = g.size().rename("n_seeds")
    return pd.concat([mean, std, n], axis=1).reset_index()


def pick_reference_configs(df: pd.DataFrame, metric: str = "ari", at_k: int | None = None) -> dict:
    """Melhor configuração de cada FAMÍLIA de redutor (família -> reducer_short).

    Critério: maior média da métrica em k = k_true, sobre agrupadores, sementes e condições.
    ATENÇÃO: usa os rótulos para escolher hiperparâmetros => seleção "oracle", otimista. Serve para tornar as figuras
    legíveis (uma configuração por família); a tabela completa de sensibilidade deve ser reportada junto.
    """
    d = add_method(df)
    k = int(at_k if at_k is not None else d["k_true"].iloc[0])
    s = d[d["k"] == k].groupby(["reducer", "reducer_short"])[metric].mean().reset_index()
    idx = s.groupby("reducer")[metric].idxmax()
    best = s.loc[idx].set_index("reducer")["reducer_short"].to_dict()
    return {REDUCER_NAMES[r]: best[r] for r in REDUCER_NAMES if r in best}


# ----------------------------------------------------------------------------- escolha de k sem rótulos
def k_selection(df: pd.DataFrame, criteria=("silhouette_internal", "bic", "aic")) -> pd.DataFrame:
    """k escolhido por critérios INTERNOS (sem rótulos), por condição, método e semente, comparado ao k de melhor ARI.

      silhouette_internal : maior valor (todos os métodos)       bic / aic : menor valor (só GMM)
    Critérios são comparados apenas ENTRE valores de k dentro do mesmo espaço (mesmo redutor e agrupador).
    Colunas: k_selected, k_best (argmax do ARI na grade), ari_selected, ari_best, regret (= ari_best - ari_selected),
    direction (under/exact/over em relação a k_true).
    """
    d = add_method(df)
    keys = ["condition", "reducer_short", "clusterer_short", "seed"]
    out = []
    for crit in criteria:
        sub = d.dropna(subset=[crit])
        if sub.empty:
            continue
        sub = sub.sort_values("k")
        pick = (sub.groupby(keys)[crit].idxmax() if crit == "silhouette_internal" else sub.groupby(keys)[crit].idxmin())
        sel = sub.loc[pick, keys + ["k", "ari", "ami", "k_true"]].rename(columns={"k": "k_selected", "ari": "ari_selected", "ami": "ami_selected"})
        best = d.sort_values("k").loc[d.sort_values("k").groupby(keys)["ari"].idxmax(), keys + ["k", "ari"]]
        best = best.rename(columns={"k": "k_best", "ari": "ari_best"})
        t = sel.merge(best, on=keys)
        t["criterion"] = {"silhouette_internal": "Silhouette", "bic": "BIC", "aic": "AIC"}[crit]
        t["regret"] = t["ari_best"] - t["ari_selected"]
        t["direction"] = np.sign(t["k_selected"] - t["k_true"]).map({-1.0: "under", 0.0: "exact", 1.0: "over"})
        out.append(t)
    res = pd.concat(out, ignore_index=True)
    res["snr_db"] = res["condition"].map(dict(df[["condition", "snr_db"]].drop_duplicates().itertuples(index=False)))
    return res


def k_selection_summary(sel: pd.DataFrame) -> pd.DataFrame:
    """Resumo por condição, método e critério: k médio escolhido, % de sementes under/exato/over, regret médio do ARI."""
    g = sel.groupby(["condition", "reducer_short", "clusterer_short", "criterion"])
    res = g.agg(k_selected_mean=("k_selected", "mean"), k_selected_median=("k_selected", "median"),
                k_best_mean=("k_best", "mean"), regret_mean=("regret", "mean"),
                ari_selected_mean=("ari_selected", "mean"), ari_best_mean=("ari_best", "mean"),
                n_seeds=("seed", "nunique"))
    for cat in ("under", "exact", "over"):
        res[f"pct_{cat}"] = g["direction"].apply(lambda s, c=cat: 100.0 * (s == c).mean())
    return res.reset_index()


# ----------------------------------------------------------------------------- destino das classes (fusão / divisão)
def class_ids(df: pd.DataFrame) -> list[int]:
    return sorted(int(c[5:]) for c in df.columns if c.startswith("dom_c"))


def class_fate_vs_k(df: pd.DataFrame) -> pd.DataFrame:
    """Para cada k e classe: fração de execuções em que a classe é RECUPERADA, recall do cluster modal e nº efetivo de
    clusters que a dividem. `df` deve ser o recorte de UM método (e uma condição)."""
    rows = []
    for k, sub in df.groupby("k"):
        for c in class_ids(df):
            rows.append({"k": k, "class": c, "recovered": float((sub[f"dom_c{c}"] == c).mean()),
                         "recall_modal": float(sub[f"rec_c{c}"].mean()), "split_eff": float(sub[f"spl_c{c}"].mean())})
    return pd.DataFrame(rows)


def merge_matrix(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Matriz de fusão (linhas = classe, colunas = classe que domina o cluster modal dela), em fração de execuções.

    Diagonal = classe recuperada. Fora da diagonal = classe ABSORVIDA (fundida) pela classe da coluna.
    `df`: recorte de um método/condição (ou várias execuções agregadas)."""
    d = df[df["k"] == k]
    ids = class_ids(df)
    m = np.zeros((len(ids), len(ids)))
    for i, c in enumerate(ids):
        counts = d[f"dom_c{c}"].value_counts(normalize=True)
        for j, c2 in enumerate(ids):
            m[i, j] = float(counts.get(c2, 0.0))
    return pd.DataFrame(m, index=ids, columns=ids)


def merge_summary(df: pd.DataFrame, ks, by=("condition",)) -> pd.DataFrame:
    """Para cada k e classe: taxa de recuperação e absorvedor mais frequente (agregando todas as execuções do recorte)."""
    rows = []
    ids = class_ids(df)
    for keys, sub in df[df["k"].isin(list(ks))].groupby(list(by) + ["k"]):
        keys = keys if isinstance(keys, tuple) else (keys,)
        for c in ids:
            vc = sub[f"dom_c{c}"].value_counts(normalize=True)
            others = vc.drop(index=c, errors="ignore")
            rows.append({**dict(zip(list(by) + ["k"], keys)), "class": c, "recovered": float(vc.get(c, 0.0)),
                         "main_absorber": int(others.idxmax()) if len(others) else None,
                         "absorbed_pct": float(others.max()) if len(others) else 0.0,
                         "split_eff": float(sub[f"spl_c{c}"].mean()), "recall_modal": float(sub[f"rec_c{c}"].mean())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- estatística
def oracle_best(df: pd.DataFrame, metric: str = "ari") -> pd.DataFrame:
    """MELHOR configuração por (redutor, agrupador, k, condição), escolhida pela própria métrica externa (limite superior)."""
    d = add_method(df)
    s = summarize(d, metrics=[metric], by=["condition", "reducer", "reducer_short", "clusterer_short", "k"])
    idx = s.groupby(["condition", "reducer", "clusterer_short", "k"])[f"{metric}_mean"].idxmax()
    return s.loc[idx].reset_index(drop=True)


def friedman_by_k(df: pd.DataFrame, metric: str = "ari") -> pd.DataFrame:
    """Teste de Friedman entre métodos para cada condição e k (blocos = sementes)."""
    d = add_method(df)
    out = []
    for (cond, k), sub in d.groupby(["condition", "k"]):
        wide = sub.pivot_table(index="seed", columns="method_short", values=metric).dropna(axis=1)
        if wide.shape[1] < 3 or wide.shape[0] < 3:
            continue
        stat, p = stats.friedmanchisquare(*[wide[c].to_numpy() for c in wide.columns])
        out.append({"condition": cond, "k": k, "metric": metric, "n_methods": wide.shape[1], "n_seeds": wide.shape[0],
                    "chi2": float(stat), "p_value": float(p)})
    return pd.DataFrame(out)


def _holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def pairwise_wilcoxon(df: pd.DataFrame, metric: str, k: int, reference: str, condition: str) -> pd.DataFrame:
    """Wilcoxon pareado por semente: cada método vs. um de referência (method_short), com correção de Holm.

    Com n sementes, o menor p exato bilateral é 2/2^n (n=10 => ~0,002), o que limita o poder após Holm."""
    d = add_method(df)
    d = d[(d["condition"] == condition) & (d["k"] == k)]
    wide = d.pivot_table(index="seed", columns="method_short", values=metric).dropna(axis=1)
    if reference not in wide.columns:
        raise KeyError(f"Referência {reference!r} ausente. Disponíveis: {list(wide.columns)}")
    rows = []
    for m in wide.columns:
        if m == reference:
            continue
        diff = wide[m] - wide[reference]
        p = 1.0 if np.allclose(diff, 0) else float(stats.wilcoxon(wide[m], wide[reference], zero_method="wilcox").pvalue)
        rows.append({"method": m, "reference": reference, "mean_diff": float(diff.mean()), "p_value": p})
    res = pd.DataFrame(rows)
    if len(res):
        res["p_holm"] = _holm(res["p_value"].tolist())
    return res.sort_values("p_value").reset_index(drop=True)


def degradation_table(df: pd.DataFrame, k: int, metric: str = "ari") -> pd.DataFrame:
    """Média da métrica por método (linhas) e condição (colunas), em k; mais a variação da última vs. a primeira condição."""
    d = add_method(df)
    conds = condition_order(d)
    t = d[d["k"] == k].pivot_table(index="method_short", columns="condition", values=metric, aggfunc="mean")[conds]
    if len(conds) > 1:
        t[f"Δ {conds[-1]} vs {conds[0]}"] = t[conds[-1]] - t[conds[0]]
    return t.sort_values(conds[0], ascending=False)
