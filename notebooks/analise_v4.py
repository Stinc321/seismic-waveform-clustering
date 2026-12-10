# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Redução de dimensionalidade × agrupamento de formas de onda sísmicas — v4
#
# Mesma pergunta e mesma grade da v3 (`analise_completa.ipynb`, que continua valendo para `config/config.yaml`), com as
# melhorias da revisão. Configuração padrão: **`config/config_v4.yaml`** (ou o arquivo em `SEISMIC_CONFIG`).
#
# | # | Mudança | Onde |
# |---|---|---|
# | 1a | **Uma realização de ruído por semente**: as sementes viram réplicas do dado (a semente 0 usa o ruído da v3) | `noise.vary_with_seed` |
# | 1b | **Métricas balanceadas**: F1 macro por classe e ARI/AMI só nas estruturas (sem o fundo, ~70% dos traços) | `metrics.py` |
# | 1c | **SOM em duas etapas**: SOM 10×10 (independe de k) + k-Means ponderado nos protótipos | `clusterers.som_proto` |
# | 1d | **Critérios internos**: Calinski-Harabasz e Davies-Bouldin; silhouette com 10 mil pontos | `evaluation.silhouette_sample` |
# | 1e | **Ruído limitado em banda e com correlação lateral** (opcional) | `config/config_v4_banda.yaml` |
# | 1f | **openTSNE com 1000 iterações** e checagem da divergência KL | `reducers.opentsne` |
# | 2 | **Estatística**: diferença crítica (Friedman + Nemenyi), Holm no Friedman, IC bootstrap no Wilcoxon contra referência fixa | `analysis.py` |
# | 3 | **Figuras**: MTD em vinho (não confunde com o Folhelho), F1 por classe, sensibilidade a todas as configurações | `plotting.py` |
#
# Estrutura: 0 configuração · 1 dados · 2 execução · 3 desempenho · 4 homogeneidade × completude · 5 fusões e divisões ·
# 6 escolha de k · 7 mapas e inlines · 8 embeddings · 9 estatística · 10 comparação com a v3.

# %%
import os, sys
from pathlib import Path

ROOT = Path.cwd().resolve()
while not (ROOT / "src" / "seismic_cluster").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

import seismic_cluster
assert Path(seismic_cluster.__file__).resolve().is_relative_to(ROOT), (
    f"Importando {seismic_cluster.__file__}, fora deste projeto ({ROOT}). Se você instalou outra versão com "
    "'pip install -e', rode 'pip uninstall seismic-cluster' (este projeto NÃO precisa de instalação).")
from seismic_cluster.config import condition_configs, load_config, resolve_dir, setup_environment
setup_environment()
from seismic_cluster import analysis as an, plotting as pl
from seismic_cluster.experiment import build_jobs, ensure_embedding, load_all_results, load_predictions, run_conditions
from seismic_cluster.io import load_dataset, load_raw, traces_to_matrix
from seismic_cluster.maps import build_panels, representative_run
from seismic_cluster.pipeline import job_matrix, prepare_dataset

pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)

# %% [markdown]
# ## 0. Configuração

# %%
INCLUDE_CLEAN = False          # True => acrescenta a condição "sem ruído"
RUN_EXPERIMENTS = False        # True => executa/retoma os experimentos aqui (lento); False => só lê os resultados prontos
REF_METRIC = "f1_macro"        # métrica que escolhe a configuração de referência de cada família (v3: "ari")
K_SEL_METRIC = "f1_macro"      # métrica do "melhor k" na seção 6 (perda ao escolher k sem rótulos)
COMPARE_V3 = True              # seção 10: compara com os resultados da v3 (config/config.yaml), se existirem

cfg = load_config(os.environ.get("SEISMIC_CONFIG") or ROOT / "config" / "config_v4.yaml")
if INCLUDE_CLEAN:
    cfg["noise"]["include_clean"] = True
conds = condition_configs(cfg)
c0 = next(iter(conds.values()))
FIG = resolve_dir(cfg, "figures_dir", create=True)
TAB = resolve_dir(cfg, "tables_dir", create=True)
K_TRUE = int(cfg["k_true"])
T_IDX = int(cfg["data"]["horizon_index"])
DT = float(cfg["data"]["dt_ms"])
KS_MAPS = [k for k in (5, K_TRUE, 14) if k in cfg["k_values"]]      # under, exato, over
KS_INLINE = [K_TRUE]
print("config:", cfg["_config_path"])
print("variante do dado:", cfg["data"]["variant"], "| condições:", list(conds), "| sementes:", len(cfg["seeds"]),
      "| k:", cfg["k_values"])
print("ruído:", {k: v for k, v in cfg["noise"].items() if k != "levels_db"})

def show(fig, name):
    pl.save_fig(fig, FIG, name)
    plt.show()
    plt.close(fig)

def tag(cond):
    return cond.replace(" ", "")

# %% [markdown]
# ## 1. Dados

# %%
traces_clean, labels_map = load_raw(c0)                    # (ny, nx, nt) e (ny, nx), sem ruído
X_clean, y_all, _, _ = traces_to_matrix(traces_clean, labels_map)
INLINES = cfg["plots"]["inline_y"]
INLINES = pl.pick_inlines(labels_map, int(cfg["plots"]["n_inlines"])) if INLINES == "auto" else list(INLINES)
print("volume:", traces_clean.shape, "| inlines (y):", INLINES)
cls, cnt = np.unique(y_all, return_counts=True)
display(pd.DataFrame({"classe": [f"{c} · {pl.CLASS_NAMES[c]}" for c in cls], "traços": cnt, "%": (100 * cnt / cnt.sum()).round(2)}))

# %%
show(pl.plot_overview(traces_clean, labels_map, T_IDX, INLINES, DT), "01_dados_fatia_e_classes")
show(pl.plot_class_waveforms(X_clean, y_all, DT, T_IDX), "02_formas_de_onda_por_classe")

# %% [markdown]
# Datasets das condições. Com `noise.vary_with_seed`, o arquivo guarda o dado limpo e a realização da semente 0; as
# outras sementes recebem cada uma a sua realização (mesmo SNR), gerada na hora da execução.

# %%
noisy = {}
for label, c in conds.items():
    if not (resolve_dir(c, "processed_dir") / "dataset.npz").exists():
        prepare_dataset(c)
    arrays, meta = load_dataset(c)
    noisy[label] = arrays["X"]
    nz = meta["noise"]
    extra = "" if not nz else (f" | tipo = {nz.get('noise_type', 'white')}" + (f" {nz['band_hz']} Hz" if "band_hz" in nz else "")
                               + (f" | correlação lateral σ = {nz['spatial_sigma']}" if "spatial_sigma" in nz else "")
                               + (" | uma realização por semente" if nz.get("vary_with_seed") else ""))
    print(f"{label:>10}: data_tag={meta['data_tag']} | n={meta['n_samples']:,} | SNR medido (semente 0) = "
          f"{'—' if not nz else round(nz['measured_snr_db'], 2)} dB{extra}".replace(",", "."))
show(pl.plot_noise_examples(X_clean, noisy, y_all, dt_ms=DT, t_index=T_IDX), "03_exemplos_de_ruido")

# %% [markdown]
# ## 2. Execução dos experimentos

# %%
if RUN_EXPERIMENTS:
    df = run_conditions(conds, prepare="auto")
else:
    df = load_all_results(conds)
df = an.add_method(df)
print(f"{len(df):,} execuções | condições: {an.condition_order(df)} | sementes: {df['seed'].nunique()}".replace(",", "."))
done = df.groupby("condition")["job_id"].nunique()
expected = {l: len(build_jobs(c, load_dataset(c)[1]['data_tag'])) for l, c in conds.items()}
display(pd.DataFrame({"jobs concluídos": done, "jobs esperados": pd.Series(expected)}))
# métricas presentes em TODAS as execuções (resultados antigos da v3 não têm as balanceadas => volta para o ARI)
METRICS = [m for m in an.METRICS_V4 if m in df.columns and df[m].notna().all()]
for name in ("REF_METRIC", "K_SEL_METRIC"):
    if globals()[name] not in METRICS:
        print(f"{name} = {globals()[name]!r} indisponível nestes resultados; usando 'ari'.")
        globals()[name] = "ari"
CLUSTERERS = pl.clusterer_order(df["clusterer_short"])
SOM_NAME = next((c for c in CLUSTERERS if c.startswith("SOM")), None)
print("métricas:", METRICS, "| agrupadores:", CLUSTERERS)

# %% [markdown]
# ### Configuração de referência por família de redutor
# Escolhida pela média de `REF_METRIC` em k = 9 (usa rótulos ⇒ seleção *oracle*). As demais configurações aparecem em
# linhas finas nas curvas (sensibilidade) e completas nos heatmaps.

# %%
REF = an.pick_reference_configs(df, REF_METRIC, K_TRUE)
print(REF)

# %% [markdown]
# ### Convergência do openTSNE (divergência KL final; menor = melhor)

# %%
kl = an.tsne_kl_table(df)
if len(kl):
    kl.to_csv(TAB / "opentsne_kl.csv", index=False)
    display(kl.round(3))

# %% [markdown]
# ## 3. Desempenho
# ### 3.1 Em função de k (under ← 9 → over)
# **ARI/AMI** (comparáveis com a v3) e as **métricas balanceadas**: F1 macro (cada classe pesa 1/9) e ARI só nas
# estruturas. Se o ARI global e o F1 macro discordam, o fundo está decidindo o ARI.

# %%
for m in METRICS:
    if m in ("homogeneity", "completeness"):
        continue
    show(pl.plot_metric_vs_k(df, m, REF, K_TRUE, show_all=True), f"04_{m}_vs_k")

# %% [markdown]
# ### 3.2 Todas as configurações em k = 9 (média ± desvio entre sementes)

# %%
for m in ("ari", "f1_macro", "ari_struct"):
    if m in METRICS:
        show(pl.plot_heatmap_k(df, m, K_TRUE), f"06_heatmap_{m}_k{K_TRUE}")

# %% [markdown]
# ### 3.3 Desempenho por classe em k = 9 (quais estruturas cada método perde)

# %%
REF_METHODS = [f"{REF[f]} + {c}" for f in REF for c in CLUSTERERS]
for cond in an.condition_order(df):
    t = an.class_f1_table(df, K_TRUE, cond, REF_METHODS)
    t.to_csv(TAB / f"f1_por_classe_k{K_TRUE}_{tag(cond)}.csv")
    show(pl.plot_class_f1_heatmap(t, K_TRUE, cond), f"07_f1_por_classe_k{K_TRUE}_{tag(cond)}")

# %% [markdown]
# ### 3.4 Efeito do ruído e variação entre sementes
# Com ruído por semente, o boxplot mostra a variação entre **realizações do dado** (na v3, só a da inicialização).

# %%
for m in ("ari", "f1_macro"):
    if m in METRICS:
        show(pl.plot_metric_vs_snr(df, m, K_TRUE, REF), f"08_{m}_vs_ruido_k{K_TRUE}")
for cond in an.condition_order(df):
    show(pl.plot_seed_boxplot(df, REF_METRIC, K_TRUE, cond), f"10_boxplot_{REF_METRIC}_k{K_TRUE}_{tag(cond)}")

# %% [markdown]
# ### 3.5 Tabelas — exportadas em `results_v4/tables/`

# %%
summ = an.summarize(df, metrics=METRICS)
summ.to_csv(TAB / "resumo_todas_as_configuracoes.csv", index=False)
for m in ("ari", "f1_macro"):
    if m in METRICS:
        an.oracle_best(df, m).to_csv(TAB / f"oracle_melhor_configuracao_por_{m}.csv", index=False)
        t = an.degradation_table(df, K_TRUE, m)
        t.to_csv(TAB / f"{m}_k{K_TRUE}_por_metodo_e_ruido.csv")
        print(f"\n{an.METRIC_NAMES[m]} em k = {K_TRUE}: média por método e condição")
        display(t.round(3).head(12))

# %% [markdown]
# ## 4. Diagnóstico: homogeneidade × completude

# %%
show(pl.plot_hom_comp(df, REF, k_true=K_TRUE), "11_homogeneidade_vs_completude")

# %% [markdown]
# ## 5. Quais classes se fundem e quais se dividem
# ### 5.1 Destino das classes em função de k (método de referência com maior `REF_METRIC` em k = 9)

# %%
ex = (df[(df["k"] == K_TRUE) & (df["condition"] == an.condition_order(df)[0]) & df["method_short"].isin(REF_METHODS)]
      .groupby("method_short")[REF_METRIC].mean().sort_values(ascending=False))
display(ex.head(5).round(3).to_frame(f"{an.METRIC_NAMES[REF_METRIC]} (k=9)"))
EX_METHOD = ex.index[0]
for cond in an.condition_order(df):
    show(pl.plot_class_fate(df, EX_METHOD, cond), f"12_destino_classes_{tag(cond)}")

# %% [markdown]
# ### 5.2 Fusões em k < 9

# %%
K_UNDER = 5 if 5 in cfg["k_values"] else min(cfg["k_values"])
METHODS_FUSION = [f"{REF[f]} + {c}" for f in ("PCA", "UMAP") for c in ("k-Means", "GMM (full)")] \
               + [f"{REF['Sem redução']} + {c}" for c in ("k-Means", SOM_NAME) if c] + [f"{REF['openTSNE']} + GMM (full)"]
for cond in an.condition_order(df):
    show(pl.plot_merge_matrices(df, K_UNDER, METHODS_FUSION, cond), f"13_matrizes_de_fusao_k{K_UNDER}_{tag(cond)}")

# %% [markdown]
# ### 5.3 Ordem em que as classes são perdidas (todas as combinações, por condição)

# %%
ms = an.merge_summary(df, [k for k in cfg["k_values"] if k <= K_TRUE], by=("condition",))
ms["classe"] = ms["class"].map(lambda c: f"{c} · {pl.CLASS_NAMES[c]}")
ms.to_csv(TAB / "fusoes_por_classe_e_k.csv", index=False)
display(ms.pivot_table(index=["condition", "classe"], columns="k", values="recovered").round(2))

# %% [markdown]
# ### 5.4 Exemplo de matriz de contingência (execução de mediana)

# %%
cond0 = an.condition_order(df)[0]
c_ex = conds[cond0]; arr_ex = load_dataset(c_ex)[0]
fam_ex, cl_ex = EX_METHOD.split(" + ", 1)    # o nome do redutor nunca contém " + " (o do SOM em duas etapas, sim)
for k in KS_MAPS:
    row = representative_run(df[df["condition"] == cond0], fam_ex, cl_ex, k)
    lab = load_predictions(c_ex, row["job_id"])[f"{row['clusterer_label']}|k{k}"]
    show(pl.plot_contingency(arr_ex["y"], lab, f"{EX_METHOD} · {cond0} · k = {k} (semente {int(row['seed'])})"), f"14_contingencia_k{k}")

# %% [markdown]
# ## 6. Escolha de k sem rótulos
# Critérios: silhouette (maior; 10 mil pontos), **Calinski-Harabasz** (maior), **Davies-Bouldin** (menor) e BIC/AIC
# (menor; só GMM). A perda é medida em `K_SEL_METRIC`. Atenção: em espaços de t-SNE/UMAP distâncias e densidades não
# são preservadas, então os critérios internos ali são menos confiáveis.

# %%
CRITS = ("silhouette_internal", "calinski_harabasz", "davies_bouldin", "bic", "aic")
sel = an.k_selection(df, CRITS, metric=K_SEL_METRIC)
ksum = an.k_selection_summary(sel)
sel.to_csv(TAB / "k_escolhido_por_semente.csv", index=False)
ksum.to_csv(TAB / "k_escolhido_resumo.csv", index=False)
display(ksum[ksum["reducer_short"].isin(REF.values())].sort_values(["condition", "criterion", "reducer_short"])
        [["condition", "criterion", "reducer_short", "clusterer_short", "k_selected_median", "k_best_mean",
          "pct_under", "pct_exact", "pct_over", "regret_mean"]].round(2).head(60))

# %%
CRIT_NAMES = [an.CRITERIA[c][0] for c in an.available(df, CRITS)]
show(pl.plot_regret_heatmap(ksum, criteria=CRIT_NAMES, metric_label=an.METRIC_NAMES[K_SEL_METRIC]), "15_custo_de_escolher_k")
for crit in CRIT_NAMES:
    show(pl.plot_k_selected(sel[sel["reducer_short"].isin(REF.values())], crit), f"16_k_escolhido_{crit.lower()}")

# %%
GMM_EX = f"{REF['PCA']} + GMM (full)"
for cond in an.condition_order(df):
    show(pl.plot_criteria_curves(df, GMM_EX, cond, K_TRUE), f"17_criterios_{tag(cond)}")

# %% [markdown]
# ## 7. Mapas e inlines
# Cores = **classe dominante** de cada cluster (MTD agora em vinho). Cada painel é a execução de **ARI mediana** entre as
# sementes. Com ruído por semente, cada painel tem a sua realização de ruído; as seções de amplitude das inlines mostram
# a realização da semente 0.

# %%
ROWS = list(REF.keys())
panel_cache = {}
for cond, c in conds.items():
    arrays = load_dataset(c)[0]
    for k in sorted(set(KS_MAPS + KS_INLINE)):
        panel_cache[(cond, k)] = build_panels(c, df, arrays, REF, CLUSTERERS, k)
    for k in KS_MAPS:
        panels, seeds = panel_cache[(cond, k)]
        show(pl.plot_cluster_maps(panels, arrays["labels_map"], ROWS, CLUSTERERS, k, inlines=INLINES,
                                  title=f"{cond} — k = {k} (execução de ARI mediana)"), f"18_mapas_{tag(cond)}_k{k}")
        print(f"[{cond}, k={k}] sementes exibidas:", {f"{a}|{b}": s for (a, b), s in seeds.items()})

# %%
for cond, c in conds.items():
    arrays = load_dataset(c)[0]
    shape = tuple(int(v) for v in arrays["shape"])
    vol = arrays["X"].reshape(shape[0], shape[1], -1)
    for k in KS_INLINE:
        panels, _ = panel_cache[(cond, k)]
        for yy in INLINES:
            strips = {f"{f} + {cl}": panels[(f, cl)][yy] for f in ROWS for cl in CLUSTERERS}
            fig = pl.plot_inline(vol[yy].T, arrays["labels_map"][yy], strips, k, yy, DT, T_IDX)
            fig.axes[0].set_title(f"{cond} — inline y = {yy} — k = {k}", fontsize=10)
            show(fig, f"19_inline_y{yy}_{tag(cond)}_k{k}")

# %% [markdown]
# ## 8. Embeddings (semente 0, condição menos ruidosa)

# %%
cond_e = an.condition_order(df)[0]
c_e = conds[cond_e]; arr_e, meta_e = load_dataset(c_e)
embs = {}
for j in build_jobs(c_e, meta_e["data_tag"]):
    if j["seed"] == cfg["seeds"][0] and j["reducer"] != "none" and an._short_reducer(j["reducer"], j["rparams"]) in REF.values():
        Z, _ = ensure_embedding(c_e, job_matrix(c_e, arr_e, meta_e, j["seed"]), j)
        embs[f"{an._short_reducer(j['reducer'], j['rparams'])} · {cond_e}"] = Z
show(pl.plot_embeddings(embs, arr_e["y"], ncols=3), "20_embeddings")

# %% [markdown]
# ## 9. Estatística (sementes como blocos)
# Com ruído por semente, cada semente é uma **réplica independente do dado**, então os testes passam a falar da
# diferença entre métodos (na v3, só da estabilidade da inicialização).
#
# **9.1 Friedman** entre todos os métodos por condição e k, com correção de Holm sobre todos os testes.

# %%
for m in ("ari", "f1_macro"):
    if m in METRICS:
        fr = an.friedman_by_k(df, m)
        fr.to_csv(TAB / f"friedman_{m}_por_k.csv", index=False)
        display(fr[fr["k"] == K_TRUE].round(5))

# %% [markdown]
# **9.2 Diferença crítica (Nemenyi)** entre as configurações de referência em k = 9. Métodos ligados por uma barra não
# diferem significativamente. Compara todos os pares de uma vez, sem escolher a referência pelos próprios dados.

# %%
for m in ("f1_macro", "ari"):
    if m not in METRICS:
        continue
    for cond in an.condition_order(df):
        res = an.critical_difference(df, m, K_TRUE, cond, methods=REF_METHODS)
        res["ranks"].rename("posto_medio").to_csv(TAB / f"cd_{m}_k{K_TRUE}_{tag(cond)}.csv")
        show(pl.plot_critical_difference(res, f"{an.METRIC_NAMES[m]} · {cond} · k = {K_TRUE} — CD = {res['cd']:.2f} "
                                              f"({res['n_seeds']} sementes, Friedman p = {res['friedman_p']:.2g})"),
             f"21_diferenca_critica_{m}_{tag(cond)}")

# %% [markdown]
# **9.3 Wilcoxon pareado contra uma referência fixa** (`Sem redução + k-Means`, o caminho mais simples), com Holm e
# IC 95% bootstrap da diferença média (tamanho do efeito).

# %%
BASELINE = f"{REF['Sem redução']} + k-Means"
for cond in an.condition_order(df):
    for m in ("f1_macro", "ari"):
        if m not in METRICS:
            continue
        w = an.pairwise_wilcoxon(df, m, K_TRUE, BASELINE, cond)
        w.to_csv(TAB / f"wilcoxon_{m}_k{K_TRUE}_{tag(cond)}.csv", index=False)
        print(f"\n{cond} · {an.METRIC_NAMES[m]} · referência = {BASELINE}")
        display(w.sort_values("mean_diff", ascending=False).head(10).round(4))

# %% [markdown]
# ## 10. Comparação com a v3
# ARI e F1 macro em k = 9, v3 (arquivo em `compare_with`, normalmente `config/config.yaml`, ruído fixo) × v4. Só entram métodos presentes nas duas. As métricas
# balanceadas não existem nos resultados antigos da v3; para elas, rode a v3 de novo com `--force` (o código novo calcula
# todas as colunas) ou compare só o ARI/AMI.

# %%
if COMPARE_V3:
    try:
        cfg3 = load_config(Path(cfg["_config_path"]).parent / cfg.get("compare_with", "config.yaml"))
        cfg3["data"]["variant"] = cfg["data"]["variant"]
        cfg3["noise"]["levels_db"] = cfg["noise"]["levels_db"]
        cfg3["noise"]["include_clean"] = cfg["noise"].get("include_clean", False)
        df3 = an.add_method(load_all_results(condition_configs(cfg3), save=False))
        cols = [m for m in ("ari", "ami", "f1_macro") if m in an.available(df3, ["ari", "ami", "f1_macro"]) and m in METRICS]
        a = df3[df3["k"] == K_TRUE].groupby(["condition", "method_short"])[cols].mean().add_suffix("_v3")
        b = df[df["k"] == K_TRUE].groupby(["condition", "method_short"])[cols].mean().add_suffix("_v4")
        comp = a.join(b, how="inner")
        for m in cols:
            comp[f"Δ{m}"] = comp[f"{m}_v4"] - comp[f"{m}_v3"]
        comp.to_csv(TAB / f"comparacao_v3_v4_k{K_TRUE}.csv")
        display(comp.round(3).sort_values(f"Δ{cols[0]}"))
    except Exception as e:      # v3 ainda não rodada nesta máquina
        print("Comparação com a v3 indisponível:", e)

# %% [markdown]
# ---
# Figuras: `results_v4/figures/`. Tabelas: `results_v4/tables/`. Resultados brutos: `results_v4/<variante>/<condição>/`.
