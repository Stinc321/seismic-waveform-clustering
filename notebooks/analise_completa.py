# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Redução de dimensionalidade × agrupamento de formas de onda sísmicas
#
# **Pergunta:** como PCA, openTSNE e UMAP (e o agrupamento direto nos traços) combinados com k-Means, GMM e SOM se
# comportam quando o número de clusters *k* está errado (**underclustering**, k < 9; **overclustering**, k > 9),
# em dado sintético com rótulos verdadeiros, sob ruído de 10, 5 e 2 dB?
#
# **Métricas.** Principais: **ARI** e **AMI**. Auxiliares (diagnóstico): **homogeneidade** (cai quando classes são
# fundidas → under) e **completude** (cai quando classes são partidas → over). Os rótulos só entram na avaliação.
# Para escolher *k* sem rótulos: silhouette (todos os métodos) e **BIC/AIC** (GMM).
#
# **Estrutura do notebook:** 0 configuração · 1 dados · 2 execução · 3 desempenho (ARI/AMI) · 4 diagnóstico
# (homogeneidade × completude) · 5 fusões e divisões por classe · 6 escolha de k sem rótulos · 7 mapas e inlines ·
# 8 embeddings · 9 estatística.
#
# Rodadas longas: de preferência pelo terminal (`python scripts/run_experiments.py`); o notebook retoma de onde parou.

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
from seismic_cluster.experiment import build_jobs, ensure_embedding, load_all_results, run_conditions
from seismic_cluster.io import load_dataset, load_raw, traces_to_matrix
from seismic_cluster.maps import build_panels
from seismic_cluster.pipeline import prepare_dataset

pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)

# %% [markdown]
# ## 0. Configuração
#
# Tudo vem de `config/config.yaml` (ou do arquivo indicado em `SEISMIC_CONFIG`). Níveis de ruído: `noise.levels_db`.
# **Para incluir também o dado sem ruído:** `noise.include_clean: true` no YAML (ou `INCLUDE_CLEAN = True` abaixo) e
# rodar a seção 2 de novo — só a condição que falta é calculada.

# %%
INCLUDE_CLEAN = False          # True => acrescenta a condição "sem ruído"
RUN_EXPERIMENTS = False        # True => executa/retoma os experimentos aqui (lento); False => só lê os resultados prontos

cfg = load_config()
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

def show(fig, name):
    pl.save_fig(fig, FIG, name)
    plt.show()
    plt.close(fig)

# %% [markdown]
# ## 1. Dados
#
# Modelo turbidítico sintético (horizonte plano; 9 classes; traços de 41 amostras de 4 ms, ±80 ms em torno do horizonte).
# A **fatia de tempo do horizonte** (amostra central) é onde as estruturas começam; as **inlines** são linhas de y fixo
# escolhidas só a partir do mapa verdadeiro para cruzar todas as classes.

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
# Datasets das condições (ruído adicionado antes de qualquer amostragem; **todos** os traços são usados). A medida do
# SNR confirma o nível pedido.

# %%
noisy = {}
for label, c in conds.items():
    if not (resolve_dir(c, "processed_dir") / "dataset.npz").exists():
        prepare_dataset(c)
    arrays, meta = load_dataset(c)
    noisy[label] = arrays["X"]
    nz = meta["noise"]
    print(f"{label:>10}: data_tag={meta['data_tag']} | n={meta['n_samples']:,} | SNR medido = "
          f"{'—' if not nz else round(nz['measured_snr_db'], 2)} dB".replace(",", "."))
show(pl.plot_noise_examples(X_clean, noisy, y_all, dt_ms=DT, t_index=T_IDX), "03_exemplos_de_ruido")

# %% [markdown]
# ## 2. Execução dos experimentos
#
# Cada *job* = (redutor, parâmetros, semente): calcula o embedding uma vez (cache em disco) e roda todos os agrupadores
# e todos os k. Checkpoint por job: pode interromper e retomar. A mesma semente controla redutor e agrupador.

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

# %% [markdown]
# ### Configuração de referência por família de redutor
# Para tornar as figuras legíveis, cada família (Sem redução, PCA, openTSNE, UMAP) aparece com **uma** configuração.
# A escolha usa o ARI em k = 9 (usa rótulos ⇒ seleção *oracle*, otimista). A tabela completa de sensibilidade
# (todas as configurações) está na seção 3.

# %%
REF = an.pick_reference_configs(df, "ari", K_TRUE)
print(REF)

# %% [markdown]
# ## 3. Desempenho: ARI e AMI
# ### 3.1 Em função de k (under ← 9 → over)

# %%
show(pl.plot_metric_vs_k(df, "ari", REF, K_TRUE), "04_ari_vs_k")
show(pl.plot_metric_vs_k(df, "ami", REF, K_TRUE), "05_ami_vs_k")

# %% [markdown]
# ### 3.2 Todas as configurações em k = 9 (média ± desvio entre sementes)

# %%
show(pl.plot_heatmap_k(df, "ari", K_TRUE), "06_heatmap_ari_k9")
show(pl.plot_heatmap_k(df, "ami", K_TRUE), "07_heatmap_ami_k9")

# %% [markdown]
# ### 3.3 Efeito do ruído e variação entre sementes

# %%
show(pl.plot_metric_vs_snr(df, "ari", K_TRUE, REF), "08_ari_vs_ruido_k9")
show(pl.plot_metric_vs_snr(df, "ami", K_TRUE, REF), "09_ami_vs_ruido_k9")
for cond in an.condition_order(df):
    show(pl.plot_seed_boxplot(df, "ari", K_TRUE, cond), f"10_boxplot_ari_k9_{cond.replace(' ', '')}")

# %% [markdown]
# ### 3.4 Tabelas (ARI/AMI, média ± desvio entre sementes) — exportadas em `results/tables/`

# %%
summ = an.summarize(df, metrics=an.METRICS_ALL)
summ.to_csv(TAB / "resumo_todas_as_configuracoes.csv", index=False)
best = an.oracle_best(df, "ari")
best.to_csv(TAB / "oracle_melhor_configuracao_por_ari.csv", index=False)
for m in ("ari", "ami"):
    t = an.degradation_table(df, K_TRUE, m)
    t.to_csv(TAB / f"{m}_k{K_TRUE}_por_metodo_e_ruido.csv")
    print(f"\n{m.upper()} em k = {K_TRUE}: média por método e condição")
    display(t.round(3).head(12))

# %% [markdown]
# ## 4. Diagnóstico: homogeneidade × completude
# Underclustering → homogeneidade baixa (clusters misturam classes). Overclustering → completude baixa (classes partidas).

# %%
show(pl.plot_hom_comp(df, REF, k_true=K_TRUE), "11_homogeneidade_vs_completude")

# %% [markdown]
# ## 5. Quais classes se fundem e quais se dividem
#
# Para cada classe: o **cluster modal** é o que mais a contém; a classe é **recuperada** se esse cluster é dominado por
# ela mesma e **absorvida** se é dominado por outra classe (fusão). A **divisão** é medida pelo nº efetivo de clusters
# que repartem a classe (exp da entropia; 1 = inteira, 2 = partida ao meio).

# %% [markdown]
# ### 5.1 Destino das classes em função de k (exemplo: o método de referência com maior ARI em k = 9)

# %%
ex = (df[(df["k"] == K_TRUE) & (df["condition"] == an.condition_order(df)[0])]
      .groupby("method_short")["ari"].mean().sort_values(ascending=False))
display(ex.head(5).round(3).to_frame("ARI (k=9)"))
EX_METHOD = ex.index[0]
for cond in an.condition_order(df):
    show(pl.plot_class_fate(df, EX_METHOD, cond), f"12_destino_classes_{cond.replace(' ', '')}")

# %% [markdown]
# ### 5.2 Fusões em k < 9 (matrizes classe → classe que domina o cluster modal)
# Diagonal = classe recuperada. Valor fora da diagonal = fração das execuções em que a classe da linha foi **absorvida**
# pela classe da coluna.

# %%
K_UNDER = 5 if 5 in cfg["k_values"] else min(cfg["k_values"])
METHODS_FUSION = [f"{REF[f]} + {c}" for f in ("PCA", "UMAP") for c in ("k-Means", "GMM (full)")] \
               + [f"{REF['Sem redução']} + {c}" for c in ("k-Means", "SOM")] + [f"{REF['openTSNE']} + GMM (full)"]
for cond in an.condition_order(df):
    show(pl.plot_merge_matrices(df, K_UNDER, METHODS_FUSION, cond), f"13_matrizes_de_fusao_k{K_UNDER}_{cond.replace(' ', '')}")

# %% [markdown]
# ### 5.3 Resumo: ordem em que as classes são perdidas (todas as combinações, por condição)
# `recovered` = fração das execuções em que a classe é recuperada; `main_absorber` = classe que mais a engole.

# %%
ms = an.merge_summary(df, [k for k in cfg["k_values"] if k <= K_TRUE], by=("condition",))
ms["classe"] = ms["class"].map(lambda c: f"{c} · {pl.CLASS_NAMES[c]}")
ms.to_csv(TAB / "fusoes_por_classe_e_k.csv", index=False)
piv = ms.pivot_table(index=["condition", "classe"], columns="k", values="recovered")
display(piv.round(2))

# %% [markdown]
# ### 5.4 Exemplo de matriz de contingência (execução de ARI mediana)

# %%
from seismic_cluster.experiment import load_predictions
from seismic_cluster.maps import representative_run
cond0 = an.condition_order(df)[0]
c_ex = conds[cond0]; arr_ex = load_dataset(c_ex)[0]
fam_ex, cl_ex = EX_METHOD.rsplit(" + ", 1)
for k in KS_MAPS:
    row = representative_run(df[df["condition"] == cond0], fam_ex, cl_ex, k)
    lab = load_predictions(c_ex, row["job_id"])[f"{row['clusterer_label']}|k{k}"]
    show(pl.plot_contingency(arr_ex["y"], lab, f"{EX_METHOD} · {cond0} · k = {k} (semente {int(row['seed'])})"), f"14_contingencia_k{k}")

# %% [markdown]
# ## 6. Escolha de k sem rótulos
#
# Critérios internos (os únicos disponíveis em dado real): **silhouette** (maior), **BIC** e **AIC** (menor; só GMM).
# Comparados só entre valores de k dentro do mesmo espaço (mesmo redutor e agrupador). Perguntas: o k escolhido cai perto
# de 9? Erra para menos ou para mais? Quanto de ARI se perde em relação ao melhor k da grade?

# %%
sel = an.k_selection(df)
ksum = an.k_selection_summary(sel)
sel.to_csv(TAB / "k_escolhido_por_semente.csv", index=False)
ksum.to_csv(TAB / "k_escolhido_resumo.csv", index=False)
display(ksum[ksum["reducer_short"].isin(REF.values())].sort_values(["condition", "criterion", "reducer_short"])
        [["condition", "criterion", "reducer_short", "clusterer_short", "k_selected_median", "k_best_mean",
          "pct_under", "pct_exact", "pct_over", "regret_mean"]].round(2).head(40))

# %%
show(pl.plot_regret_heatmap(ksum), "15_custo_de_escolher_k")
for crit in ("Silhouette", "BIC", "AIC"):
    if (sel["criterion"] == crit).any():
        show(pl.plot_k_selected(sel[sel["reducer_short"].isin(REF.values())], crit), f"16_k_escolhido_{crit.lower()}")

# %% [markdown]
# Curvas dos critérios para um método de exemplo (★ = k que cada critério escolheria):

# %%
GMM_EX = f"{REF['PCA']} + GMM (full)"
for cond in an.condition_order(df):
    show(pl.plot_criteria_curves(df, GMM_EX, cond, K_TRUE), f"17_criterios_{cond.replace(' ', '')}")

# %% [markdown]
# ## 7. Mapas e inlines: como cada combinação agrupou as estruturas
#
# Cores = **classe dominante** de cada cluster. Classe engolida por vizinha aparece com a cor da vizinha (fusão); classe
# partida aparece em tons diferentes da sua cor (divisão). Cada painel é a execução de **ARI mediana** entre as sementes
# (semente indicada abaixo). Linhas vermelhas tracejadas = inlines.

# %%
CLUSTERERS = [c for c in pl.CLUSTERER_ORDER if c in set(df["clusterer_short"])]
ROWS = list(REF.keys())
panel_cache = {}
for cond, c in conds.items():
    arrays = load_dataset(c)[0]
    shape = tuple(int(v) for v in arrays["shape"])
    for k in sorted(set(KS_MAPS + KS_INLINE)):
        panel_cache[(cond, k)] = build_panels(c, df, arrays, REF, CLUSTERERS, k)
    vol = arrays["X"].reshape(shape[0], shape[1], -1)
    for k in KS_MAPS:
        panels, seeds = panel_cache[(cond, k)]
        show(pl.plot_cluster_maps(panels, arrays["labels_map"], ROWS, CLUSTERERS, k, inlines=INLINES,
                                  title=f"{cond} — k = {k} (execução de ARI mediana)"), f"18_mapas_{cond.replace(' ', '')}_k{k}")
        print(f"[{cond}, k={k}] sementes exibidas:", {f"{a}|{b}": s for (a, b), s in seeds.items()})

# %% [markdown]
# ### Inlines (seção sísmica + agrupamento de cada traço ao longo da linha)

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
            show(fig, f"19_inline_y{yy}_{cond.replace(' ', '')}_k{k}")

# %% [markdown]
# ## 8. Embeddings (semente 0, condição menos ruidosa): como cada redutor organiza as classes

# %%
cond_e = an.condition_order(df)[0]
c_e = conds[cond_e]; arr_e = load_dataset(c_e)[0]
embs = {}
for j in build_jobs(c_e, load_dataset(c_e)[1]["data_tag"]):
    if j["seed"] == cfg["seeds"][0] and j["reducer"] != "none" and an._short_reducer(j["reducer"], j["rparams"]) in REF.values():
        Z, _ = ensure_embedding(c_e, arr_e["X"], j)
        embs[f"{an._short_reducer(j['reducer'], j['rparams'])} · {cond_e}"] = Z
show(pl.plot_embeddings(embs, arr_e["y"], ncols=3), "20_embeddings")

# %% [markdown]
# ## 9. Estatística (sementes como blocos)
# Friedman entre todos os métodos por condição e k; Wilcoxon pareado (Holm) de cada método contra o melhor em k = 9.
# Com 10 sementes o menor p exato bilateral é ≈ 0,002; reporte também os tamanhos de efeito (diferenças médias).

# %%
fr = an.friedman_by_k(df, "ari")
fr.to_csv(TAB / "friedman_ari_por_k.csv", index=False)
display(fr[fr["k"] == K_TRUE])
for cond in an.condition_order(df):
    top = (df[(df["condition"] == cond) & (df["k"] == K_TRUE)].groupby("method_short")["ari"].mean().idxmax())
    w = an.pairwise_wilcoxon(df, "ari", K_TRUE, top, cond)
    w.to_csv(TAB / f"wilcoxon_ari_k{K_TRUE}_{cond.replace(' ', '')}.csv", index=False)
    print(f"\n{cond}: referência = {top}")
    display(w.head(8).round(4))

# %% [markdown]
# ---
# Figuras: `results/figures/` (png + pdf). Tabelas: `results/tables/`. Resultados brutos por condição:
# `results/<variante>/<condição>/runs.csv` (+ `manifest.json` com configuração, versões e hashes dos dados).
