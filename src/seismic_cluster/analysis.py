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
BALANCED = ["f1_macro", "ari_struct", "ami_struct"]          # v4: mesmo peso por classe / só estruturas
METRICS_ALL = MAIN + AUX
METRICS_V4 = MAIN + BALANCED + AUX
METRIC_NAMES = {"ari": "ARI", "ami": "AMI", "homogeneity": "Homogeneidade", "completeness": "Completude",
                "f1_macro": "F1 macro (por classe)", "ari_struct": "ARI (só estruturas)", "ami_struct": "AMI (só estruturas)"}

# critérios internos para escolher k: coluna -> (nome, "max" ou "min")
CRITERIA = {"silhouette_internal": ("Silhouette", "max"), "bic": ("BIC", "min"), "aic": ("AIC", "min"),
            "calinski_harabasz": ("Calinski-Harabasz", "max"), "davies_bouldin": ("Davies-Bouldin", "min")}

REDUCER_NAMES = {"none": "Sem redução", "pca": "PCA", "opentsne": "openTSNE", "umap": "UMAP"}
CLUSTERER_NAMES = {"kmeans": "k-Means", "gmm": "GMM", "som": "SOM", "som_proto": "SOM (protótipos)"}


def available(df: pd.DataFrame, cols) -> list[str]:
    """Só as colunas presentes e com algum valor (resultados da v3 não têm as métricas/critérios da v4)."""
    return [c for c in cols if c in df.columns and df[c].notna().any()]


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
    if name == "som_proto":
        g = params.get("grid", (10, 10))
        return f"SOM {int(g[0])}x{int(g[1])} + k-Means"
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
    metrics = available(df, metrics)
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
def k_selection(df: pd.DataFrame, criteria=("silhouette_internal", "bic", "aic"), metric: str = "ari") -> pd.DataFrame:
    """k escolhido por critérios INTERNOS (sem rótulos), por condição, método e semente, comparado ao k de melhor `metric`.

      silhouette_internal, calinski_harabasz : maior valor (todos)     davies_bouldin : menor valor (todos)
      bic / aic : menor valor (só GMM)
    Critérios são comparados apenas ENTRE valores de k dentro do mesmo espaço (mesmo redutor e agrupador).
    Colunas: k_selected, k_best (argmax da métrica na grade), <metric>_selected, <metric>_best,
    regret (= <metric>_best - <metric>_selected), direction (under/exact/over em relação a k_true).
    Critérios ausentes nos resultados (ex.: resultados da v3) são ignorados.
    """
    d = add_method(df)
    keys = ["condition", "reducer_short", "clusterer_short", "seed"]
    extra = list(dict.fromkeys(["ari", "ami", metric]))
    out = []
    for crit in available(d, criteria):
        sub = d.dropna(subset=[crit])
        if sub.empty:
            continue
        sub = sub.sort_values("k")
        pick = (sub.groupby(keys)[crit].idxmax() if CRITERIA[crit][1] == "max" else sub.groupby(keys)[crit].idxmin())
        sel = sub.loc[pick, keys + ["k", "k_true"] + extra].rename(columns={"k": "k_selected", **{m: f"{m}_selected" for m in extra}})
        best = d.sort_values("k").loc[d.sort_values("k").groupby(keys)[metric].idxmax(), keys + ["k", metric]]
        best = best.rename(columns={"k": "k_best", metric: f"{metric}_best"})
        t = sel.merge(best, on=keys)
        t["criterion"] = CRITERIA[crit][0]
        t["metric"] = metric
        t["regret"] = t[f"{metric}_best"] - t[f"{metric}_selected"]
        t["direction"] = np.sign(t["k_selected"] - t["k_true"]).map({-1.0: "under", 0.0: "exact", 1.0: "over"})
        out.append(t)
    res = pd.concat(out, ignore_index=True)
    res["snr_db"] = res["condition"].map(dict(df[["condition", "snr_db"]].drop_duplicates().itertuples(index=False)))
    return res


def k_selection_summary(sel: pd.DataFrame) -> pd.DataFrame:
    """Resumo por condição, método e critério: k médio escolhido, % de sementes under/exato/over, regret médio da métrica."""
    metric = sel["metric"].iloc[0] if "metric" in sel.columns else "ari"
    g = sel.groupby(["condition", "reducer_short", "clusterer_short", "criterion"])
    res = g.agg(k_selected_mean=("k_selected", "mean"), k_selected_median=("k_selected", "median"),
                k_best_mean=("k_best", "mean"), regret_mean=("regret", "mean"),
                **{f"{metric}_selected_mean": (f"{metric}_selected", "mean"), f"{metric}_best_mean": (f"{metric}_best", "mean")},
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
    res = pd.DataFrame(out)
    if len(res):   # v4: correção de Holm sobre TODOS os testes (condições x k)
        res["p_holm"] = _holm(res["p_value"].tolist())
    return res


def _holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def _bootstrap_ci(diff: np.ndarray, n_boot: int = 5000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """IC percentil (bootstrap pareado sobre as sementes) da diferença média."""
    diff = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(n_boot, len(diff)))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def pairwise_wilcoxon(df: pd.DataFrame, metric: str, k: int, reference: str, condition: str) -> pd.DataFrame:
    """Wilcoxon pareado por semente: cada método vs. um de referência (method_short), com correção de Holm.

    Com n sementes, o menor p exato bilateral é 2/2^n (n=10 => ~0,002), o que limita o poder após Holm.
    Colunas ci_low/ci_high (v4): IC 95% bootstrap da diferença média (tamanho de efeito).
    Atenção: escolher como referência o melhor método NOS MESMOS dados enviesa a comparação; prefira uma referência
    fixa (ex.: "Sem redução + k-Means") ou o diagrama de diferença crítica (critical_difference)."""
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
        lo, hi = _bootstrap_ci(diff.to_numpy())
        rows.append({"method": m, "reference": reference, "mean_diff": float(diff.mean()), "ci_low": lo, "ci_high": hi,
                     "p_value": p})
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


# ----------------------------------------------------------------------------- v4: diferença crítica (Friedman + Nemenyi)
def nemenyi_cd(n_methods: int, n_blocks: int, alpha: float = 0.05) -> float:
    """Diferença crítica de Nemenyi entre postos médios: q_alpha * sqrt(m(m+1) / (6N)) (Demšar, 2006)."""
    from scipy.stats import studentized_range

    q = studentized_range.ppf(1 - alpha, n_methods, np.inf) / np.sqrt(2)
    return float(q * np.sqrt(n_methods * (n_methods + 1) / (6.0 * n_blocks)))


def critical_difference(df: pd.DataFrame, metric: str, k: int, condition: str, methods=None, alpha: float = 0.05) -> dict:
    """Postos médios dos métodos (1 = melhor) entre sementes, em uma condição e um k, e a diferença crítica de Nemenyi.

    Compara TODOS os pares de uma vez (sem escolher uma referência pelos próprios dados). Com ruído por semente (v4),
    cada semente é uma réplica independente do dado; com ruído fixo (v3), mede só a variação da inicialização.
    Retorna {"ranks": Series ordenada, "cd": float, "n_seeds": int, "friedman_p": float, "cliques": [[métodos], ...]}.
    """
    d = add_method(df)
    d = d[(d["condition"] == condition) & (d["k"] == k)]
    wide = d.pivot_table(index="seed", columns="method_short", values=metric).dropna(axis=1)
    if methods is not None:
        wide = wide[[m for m in methods if m in wide.columns]]
    if wide.shape[1] < 2 or wide.shape[0] < 2:
        raise ValueError("São necessários >= 2 métodos e >= 2 sementes.")
    ranks = wide.rank(axis=1, ascending=False).mean().sort_values()
    cd = nemenyi_cd(wide.shape[1], wide.shape[0], alpha)
    p = float(stats.friedmanchisquare(*[wide[c].to_numpy() for c in wide.columns]).pvalue) if wide.shape[1] >= 3 else float("nan")
    # grupos máximos de métodos consecutivos (no posto) cuja diferença não supera a CD
    r = ranks.to_numpy()
    cliques, last_end = [], -1
    for i in range(len(r)):
        j = i
        while j + 1 < len(r) and r[j + 1] - r[i] <= cd:
            j += 1
        if j > i and j > last_end:
            cliques.append(list(ranks.index[i:j + 1]))
            last_end = j
    return {"ranks": ranks, "cd": cd, "n_seeds": int(wide.shape[0]), "friedman_p": p, "cliques": cliques}


# ----------------------------------------------------------------------------- v4: desempenho por classe
def class_f1_table(df: pd.DataFrame, k: int, condition: str, methods=None) -> pd.DataFrame:
    """F1 médio (entre sementes) de cada classe (colunas) por método (linhas), em um k e uma condição.

    Mostra quais estruturas cada método perde, independentemente do tamanho da classe. Usa f1_cN (v4); em resultados
    da v3 cai para rec_cN (fração da classe no cluster modal)."""
    d = add_method(df)
    d = d[(d["condition"] == condition) & (d["k"] == k)]
    if methods is not None:
        d = d[d["method_short"].isin(methods)]
    prefix = "f1_c" if any(c.startswith("f1_c") for c in d.columns) else "rec_c"
    ids = class_ids(d)
    t = d.groupby("method_short")[[f"{prefix}{c}" for c in ids]].mean()
    t.columns = ids
    t.attrs["value"] = "F1" if prefix == "f1_c" else "recall modal"
    order = methods if methods is not None else t.mean(axis=1).sort_values(ascending=False).index
    return t.reindex([m for m in order if m in t.index])


def tsne_kl_table(df: pd.DataFrame) -> pd.DataFrame:
    """Divergência KL final do openTSNE por configuração e condição (média ± desvio entre sementes): checa convergência."""
    d = add_method(df[df["reducer"] == "opentsne"]).drop_duplicates("job_id")
    if d.empty:
        return pd.DataFrame()
    d = d.assign(kl=d["reducer_info"].map(lambda s: json.loads(s).get("kl_divergence", np.nan)))
    return d.groupby(["condition", "reducer_short"])["kl"].agg(["mean", "std", "count"]).reset_index()
