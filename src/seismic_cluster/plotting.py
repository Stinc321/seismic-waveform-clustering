"""Figuras (png + pdf). Convenções do método dataviz: cores categóricas em ordem fixa, linhas finas, grade discreta,
legenda sempre presente com >= 2 séries, escalas sequenciais de um único matiz em mapas de calor, texto em tinta
neutra (nunca na cor da série).

Mapas de clusters: cada cluster é pintado com a cor da CLASSE QUE MAIS O COMPÕE (classe dominante). Assim, a cor
mostra o que o método "enxergou": uma classe pequena engolida por um cluster grande aparece com a cor do vizinho
(fusão = underclustering); uma classe partida em vários clusters aparece em tons diferentes da sua cor (divisão =
overclustering). As cores dos clusters NÃO são arbitrárias, por isso os painéis são comparáveis entre métodos.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .analysis import METRIC_NAMES, add_method, class_fate_vs_k, condition_order, merge_matrix
from .metrics import contingency

# ----------------------------------------------------------------------------- paleta
# 8 cores categóricas, ordem fixa (Okabe-Ito adaptada, segura para daltonismo). Redutores usam as 4 primeiras.
CATEGORICAL = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#A68A00", "#555555"]
LINESTYLES = ["-", "--", ":", "-."]
MARKERS = ["o", "s", "^", "D", "v", "P"]
INK, INK2, GRID = "#1a1a1a", "#555555", "#d9d9d9"

CLASS_NAMES = {1: "Folhelho", 2: "Canal", 3: "Levee", 4: "Acreção lateral", 5: "Lobo terminal", 6: "Oxbow",
               7: "Crevasse splay", 8: "Superf. de descolamento", 9: "MTD"}
# classe 1 (fundo, ~70% dos traços) em cinza claro; as estruturas 2-8 nas 7 primeiras cores categóricas.
# MTD (9) em vinho: na v3 era cinza-escuro (#555555) e o tom clareado de um MTD dividido (~#b3b3b3) ficava igual a um
# dos tons do Folhelho (#a8a8a8) nos mapas.
CLASS_COLORS = {1: "#d9d9d9", **{c: CATEGORICAL[c - 2] for c in range(2, 9)}, 9: "#882255"}
FAMILY_COLORS = {"Sem redução": CATEGORICAL[7], "PCA": CATEGORICAL[0], "openTSNE": CATEGORICAL[1], "UMAP": CATEGORICAL[2]}
FAMILY_MARKERS = {"Sem redução": "o", "PCA": "s", "openTSNE": "^", "UMAP": "D"}
CLUSTERER_STYLES = {"k-Means": "-", "GMM (full)": "--", "GMM (diag)": ":", "SOM": "-."}
CLUSTERER_ORDER = ["k-Means", "GMM (full)", "GMM (diag)", "SOM"]


def clusterer_order(names) -> list[str]:
    """Ordem fixa dos agrupadores presentes; os não listados (ex.: "SOM 10x10 + k-Means", v4) vão ao final."""
    names = list(dict.fromkeys(names))
    return [c for c in CLUSTERER_ORDER if c in names] + sorted(c for c in names if c not in CLUSTERER_ORDER)


def _cl_style(cl: str):
    return CLUSTERER_STYLES.get(cl, (0, (5, 1, 1, 1)))
CONDITION_COLORS = [CATEGORICAL[0], CATEGORICAL[3], CATEGORICAL[4], CATEGORICAL[6]]


def apply_style() -> None:
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "axes.edgecolor": INK2, "axes.linewidth": 0.8, "axes.labelcolor": INK,
        "axes.titlesize": 10, "axes.titleweight": "regular", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.6, "font.size": 9,
        "figure.constrained_layout.use": False,
    })


apply_style()


def save_fig(fig, figures_dir, name: str, formats=("png", "pdf")) -> list[Path]:
    out = Path(figures_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        p = out / f"{name}.{fmt}"
        fig.savefig(p, bbox_inches="tight")
        paths.append(p)
    return paths


def _lum(rgb) -> float:
    r, g, b = to_rgb(rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _annotate_heat(ax, values, fmt="{:.2f}", vmax=1.0, std=None, fontsize=7, cmap="Blues", vmin=0.0):
    cm = plt.get_cmap(cmap)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values[i, j]
            if not np.isfinite(v):
                continue
            txt = fmt.format(v) + (f"\n±{std[i, j]:.2f}" if std is not None and np.isfinite(std[i, j]) else "")
            col = "white" if _lum(cm((v - vmin) / max(vmax - vmin, 1e-12))) < 0.5 else INK
            ax.text(j, i, txt, ha="center", va="center", fontsize=fontsize, color=col)


# ----------------------------------------------------------------------------- mapas (time slice / inline)
def true_rgb(labels_map: np.ndarray) -> np.ndarray:
    lut = np.array([to_rgb(CLASS_COLORS[c]) for c in range(1, 10)] + [(1, 1, 1)])
    return lut[np.clip(labels_map.astype(int) - 1, 0, 9)]


_SHALE_SHADES = ["#d9d9d9", "#a8a8a8", "#f0f0f0", "#919191", "#fafafa"]   # nunca tão escuros quanto o MTD (#555555)


def _shade(base, r: int):
    """Variante r da cor base (r=0: a própria cor). Alterna escurecer/clarear para distinguir clusters da mesma classe."""
    if base == CLASS_COLORS[1]:
        return to_rgb(_SHALE_SHADES[r % len(_SHALE_SHADES)])
    f = [0.0, -0.40, 0.55, -0.62, 0.75, -0.2, 0.35][r % 7]
    b = np.array(to_rgb(base))
    return tuple(b + (1 - b) * f) if f >= 0 else tuple(b * (1 + f))


def cluster_colors(cm: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Cor de cada cluster (colunas de cm) = cor da classe dominante; clusters da mesma classe em tons diferentes
    (o maior fica com a cor pura)."""
    dom = cm.argmax(axis=0)
    size = cm.sum(axis=0)
    cols = np.zeros((cm.shape[1], 3))
    for ci in np.unique(dom):
        members = np.where(dom == ci)[0]
        members = members[np.argsort(-size[members], kind="stable")]
        for r, u in enumerate(members):
            cols[u] = _shade(CLASS_COLORS[int(classes[ci])], r)
    return cols


def render_clusters(labels: np.ndarray, y: np.ndarray, idx: np.ndarray, shape: tuple[int, int], classes=None) -> np.ndarray:
    """Imagem RGB (ny, nx, 3) dos clusters, coloridos pela classe dominante. Pontos não amostrados ficam brancos."""
    classes = np.unique(y) if classes is None else np.asarray(classes)
    ids = np.unique(labels)
    cm = contingency(y, labels, classes)
    cols = cluster_colors(cm, classes)
    img = np.ones((shape[0] * shape[1], 3))
    img[idx] = cols[np.searchsorted(ids, labels)]
    return img.reshape(shape[0], shape[1], 3)


def class_legend(ax, loc="center", ncol=3, classes=range(1, 10), title="Classe verdadeira"):
    handles = [Patch(facecolor=CLASS_COLORS[c], edgecolor=INK2, linewidth=0.4, label=f"{c} · {CLASS_NAMES[c]}") for c in classes]
    ax.axis("off")
    ax.legend(handles=handles, loc=loc, ncol=ncol, title=title, fontsize=7.5, title_fontsize=8, handlelength=1.2)


def pick_inlines(labels_map: np.ndarray, n: int = 3, min_px: int = 8) -> list[int]:
    """Linhas (índices de y) que, juntas, cruzam o maior número de classes (escolha gulosa; usa só o mapa verdadeiro,
    portanto não tem relação com nenhum resultado de agrupamento)."""
    ny = labels_map.shape[0]
    classes = [c for c in np.unique(labels_map)]
    present = np.array([[np.sum(labels_map[i] == c) >= min_px for c in classes] for i in range(ny)])
    chosen, covered = [], np.zeros(len(classes), bool)
    for _ in range(n):
        gain = (present & ~covered).sum(axis=1)
        gain[chosen] = -1
        if gain.max() <= 0:
            break
        i = int(np.argmax(gain))
        chosen.append(i)
        covered |= present[i]
    return sorted(chosen)


def plot_overview(volume_yxt: np.ndarray, labels_map: np.ndarray, t_index: int, inlines=(), dt_ms=None):
    """Fatia de tempo (início das estruturas) em amplitude e o mapa de classes, com as inlines marcadas."""
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [1, 1, 0.62]})
    sl = volume_yxt[:, :, t_index]
    v = float(np.percentile(np.abs(sl), 99))
    im = axs[0].imshow(sl, cmap="gray", vmin=-v, vmax=v, aspect="equal", interpolation="nearest")
    t_txt = f"{(t_index - volume_yxt.shape[2] // 2) * dt_ms:+.0f} ms" if dt_ms else f"amostra {t_index}"
    axs[0].set_title(f"Amplitude na fatia de tempo do horizonte ({t_txt})")
    fig.colorbar(im, ax=axs[0], fraction=0.046, pad=0.02, label="amplitude")
    axs[1].imshow(true_rgb(labels_map), aspect="equal", interpolation="nearest")
    axs[1].set_title("Classes verdadeiras")
    for ax in axs[:2]:
        ax.grid(False)
        ax.set_xlabel("x (coluna)")
        ax.set_ylabel("y (linha)")
        for j, yy in enumerate(inlines):
            ax.axhline(yy, color="#d00000", linewidth=0.9, linestyle="--")
            ax.text(volume_yxt.shape[1] - 2, yy - 3, f"inline {j + 1}", color="#d00000", fontsize=7.5, ha="right", va="bottom")
    class_legend(axs[2], loc="center left", ncol=1)
    fig.tight_layout()
    return fig


def plot_class_waveforms(X: np.ndarray, y: np.ndarray, dt_ms: float | None = None, t_index: int | None = None):
    """Forma de onda média ± 1 desvio-padrão por classe (pequenos múltiplos, mesmo eixo y)."""
    classes = np.unique(y)
    ncols = 3
    nrows = int(np.ceil(len(classes) / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(10.5, 2.25 * nrows), sharex=True, sharey=True)
    axs = np.atleast_1d(axs).ravel()
    n = X.shape[1]
    c0 = (n // 2) if t_index is None else t_index
    t = (np.arange(n) - c0) * (dt_ms if dt_ms else 1.0)
    for ax, c in zip(axs, classes):
        sel = X[y == c]
        m, s = sel.mean(0), sel.std(0)
        col = CLASS_COLORS[int(c)] if int(c) != 1 else INK2
        ax.fill_between(t, m - s, m + s, color=col, alpha=0.25, linewidth=0)
        ax.plot(t, m, color=col)
        ax.axhline(0, color=INK2, linewidth=0.5)
        ax.axvline(0, color=INK2, linewidth=0.5, linestyle=":")
        ax.set_title(f"{int(c)} · {CLASS_NAMES.get(int(c), '')} (n = {len(sel):,})".replace(",", "."))
    for ax in axs[len(classes):]:
        ax.axis("off")
    for ax in axs[(nrows - 1) * ncols:]:
        ax.set_xlabel("tempo relativo ao horizonte (ms)" if dt_ms else "índice da amostra")
    for ax in axs[::ncols]:
        ax.set_ylabel("amplitude")
    fig.suptitle("Forma de onda média ± 1 desvio-padrão por classe", y=1.0, fontsize=10)
    fig.tight_layout()
    return fig


def plot_noise_examples(clean: np.ndarray, noisy: dict, y: np.ndarray, classes=(1, 2, 3, 6), dt_ms=4.0, t_index=20, seed=0):
    """Um traço de cada classe escolhida: limpo (linha escura) e com cada nível de ruído (mesmos pontos do dado)."""
    rng = np.random.default_rng(seed)
    fig, axs = plt.subplots(1, len(classes), figsize=(2.9 * len(classes), 2.9), sharey=True, sharex=True)
    t = (np.arange(clean.shape[1]) - t_index) * dt_ms
    for ax, c in zip(np.atleast_1d(axs), classes):
        i = int(rng.choice(np.flatnonzero(y == c)))
        for j, (lab, Xn) in enumerate(noisy.items()):
            ax.plot(t, Xn[i], color=CONDITION_COLORS[j % 4], linewidth=0.9, alpha=0.9, label=lab)
        ax.plot(t, clean[i], color=INK, linewidth=1.6, label="sem ruído")
        ax.set_title(f"{c} · {CLASS_NAMES[c]}")
        ax.set_xlabel("tempo (ms)")
    np.atleast_1d(axs)[0].set_ylabel("amplitude")
    np.atleast_1d(axs)[-1].legend(loc="upper right")
    fig.tight_layout()
    return fig


def plot_embeddings(embeddings: dict, y: np.ndarray, max_points: int = 30000, seed: int = 0, ncols: int = 4):
    """Dispersão (2 primeiras dimensões) de cada embedding, pontos coloridos pela classe verdadeira (só visualização)."""
    n = len(embeddings)
    nrows = int(np.ceil(n / ncols))
    fig = plt.figure(figsize=(3.3 * ncols, 3.3 * nrows + 0.9))
    gs = fig.add_gridspec(nrows + 1, ncols, height_ratios=[1] * nrows + [0.16])
    sel = np.random.default_rng(seed).choice(len(y), min(max_points, len(y)), replace=False)
    order = np.argsort(y[sel] != 1, kind="stable")          # classe 1 (fundo) desenhada primeiro, estruturas por cima
    sel = sel[order]
    cols = np.array([to_rgb(CLASS_COLORS[int(c)]) for c in y[sel]])
    for k, (name, Z) in enumerate(embeddings.items()):
        ax = fig.add_subplot(gs[k // ncols, k % ncols])
        ax.scatter(Z[sel, 0], Z[sel, 1], c=cols, s=1.5, linewidths=0, rasterized=True)
        ax.set_title(name, fontsize=8.5)
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
    class_legend(fig.add_subplot(gs[nrows, :]), loc="center", ncol=5, title="")
    return fig


def plot_cluster_maps(panels: dict, true_map: np.ndarray, rows: list[str], cols: list[str], k: int, title: str = "", inlines=()):
    """Grade de mapas (fatia de tempo do horizonte). panels[(linha, coluna)] = imagem RGB de render_clusters.
    Primeira faixa: mapa verdadeiro + legenda."""
    nr, nc = len(rows), len(cols)
    ny, nx = true_map.shape
    pw = 2.45
    fig = plt.figure(figsize=(pw * nc + 0.9, pw * ny / nx * (nr + 1) + 1.0))
    gs = fig.add_gridspec(nr + 1, nc, hspace=0.16, wspace=0.04, top=0.955, bottom=0.01, left=0.05, right=0.995)
    axt = fig.add_subplot(gs[0, 0])
    axt.imshow(true_rgb(true_map), interpolation="nearest")
    axt.set_title("Verdade", fontsize=9)
    axt.axis("off")
    for yy in inlines:
        axt.plot([0, nx - 1], [yy, yy], color="#d00000", linewidth=0.7, linestyle="--")
    class_legend(fig.add_subplot(gs[0, 1:]), loc="center", ncol=3 if nc >= 3 else 1)
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            ax = fig.add_subplot(gs[i + 1, j])
            img = panels.get((r, c))
            if img is not None:
                ax.imshow(img, interpolation="nearest")
            ax.axis("off")
            if i == 0:
                ax.set_title(c, fontsize=9)
            if j == 0:
                ax.text(-0.04, 0.5, r, transform=ax.transAxes, rotation=90, ha="right", va="center", fontsize=8.5)
    fig.suptitle(title or f"Agrupamento na fatia de tempo do horizonte — k = {k}", y=0.985, fontsize=10)
    return fig


def plot_inline(section: np.ndarray, y_true_row: np.ndarray, strips: dict, k: int, y_index: int, dt_ms=4.0, t_index=20,
                classes=None):
    """Inline (linha y fixa): seção de amplitude (tempo x x) e, abaixo, uma faixa por método com o agrupamento de cada
    traço (cor = classe dominante do cluster). A primeira faixa é a verdade. section: (nt, nx); strips[nome]: (nx, 3)."""
    n = len(strips) + 1
    fig = plt.figure(figsize=(11.5, 2.6 + 0.2 * n))
    gs = fig.add_gridspec(2, 1, height_ratios=[2.6, 0.2 * n], hspace=0.06)
    axs = fig.add_subplot(gs[0])
    nt, nx = section.shape
    v = float(np.percentile(np.abs(section), 99))
    t0 = (0 - t_index) * dt_ms
    axs.imshow(section, cmap="gray", vmin=-v, vmax=v, aspect="auto", interpolation="nearest",
               extent=[0, nx, (nt - 1 - t_index) * dt_ms, t0])
    axs.axhline(0, color="#d00000", linewidth=0.7, linestyle="--")
    axs.set_ylabel("tempo rel. ao horizonte (ms)")
    axs.set_xticks([])
    axs.grid(False)
    axs.set_title(f"Inline y = {y_index} — k = {k}", fontsize=10)
    axb = fig.add_subplot(gs[1])
    img = np.stack([true_rgb(y_true_row[None, :])[0]] + [strips[s] for s in strips], axis=0)
    axb.imshow(img, aspect="auto", interpolation="nearest", extent=[0, nx, n, 0])
    for i in range(1, n):
        axb.axhline(i, color="white", linewidth=1.2)
    axb.set_yticks(np.arange(n) + 0.5, ["Verdade"] + list(strips.keys()), fontsize=7)
    axb.set_xlabel("x (coluna)")
    axb.grid(False)
    for s in ("left", "bottom"):
        axb.spines[s].set_visible(False)
    axb.tick_params(left=False)
    return fig


# ----------------------------------------------------------------------------- métricas (artigo)
def _grid_axes(nr, nc, w, h, **kw):
    fig, axs = plt.subplots(nr, nc, figsize=(w * nc, h * nr), squeeze=False, **kw)
    return fig, axs


def plot_metric_vs_k(df, metric: str, ref: dict, k_true: int = 9, clusterers=None, conds=None, title="", show_all: bool = False):
    """Métrica (média ± desvio entre sementes) vs k. Linhas da figura = condições de ruído; colunas = agrupadores;
    cores = famílias de redutor (uma configuração de referência por família, ver analysis.pick_reference_configs).
    show_all=True (v4): as demais configurações de cada família aparecem como linhas finas e claras (sensibilidade)."""
    d = add_method(df)
    conds = conds or condition_order(d)
    clusterers = clusterers or clusterer_order(d["clusterer_short"])
    fam_of = {"none": "Sem redução", "pca": "PCA", "opentsne": "openTSNE", "umap": "UMAP"}
    others = d[["reducer", "reducer_short"]].drop_duplicates().assign(fam=lambda t: t["reducer"].map(fam_of))
    others = others[~others["reducer_short"].isin(list(ref.values()))] if show_all else others.iloc[:0]
    fig, axs = _grid_axes(len(conds), len(clusterers), 3.2, 2.5, sharex=True, sharey=True)
    ks = sorted(d["k"].unique())
    for i, cond in enumerate(conds):
        for j, cl in enumerate(clusterers):
            ax = axs[i, j]
            ax.axvspan(min(ks) - 0.5, k_true - 0.5, color="#f2f2f2", linewidth=0)
            ax.axvline(k_true, color=INK2, linewidth=0.8, linestyle="--")
            for fam, short in others[["fam", "reducer_short"]].itertuples(index=False):
                s = d[(d["condition"] == cond) & (d["reducer_short"] == short) & (d["clusterer_short"] == cl)]
                m = s.groupby("k")[metric].mean()
                ax.plot(m.index, m.values, color=FAMILY_COLORS.get(fam, INK2), linewidth=0.7, alpha=0.35, zorder=1)
            for fam, short in ref.items():
                s = d[(d["condition"] == cond) & (d["reducer_short"] == short) & (d["clusterer_short"] == cl)]
                g = s.groupby("k")[metric]
                m, sd = g.mean(), g.std(ddof=1).fillna(0)
                ax.fill_between(m.index, m - sd, m + sd, color=FAMILY_COLORS[fam], alpha=0.14, linewidth=0)
                ax.plot(m.index, m.values, color=FAMILY_COLORS[fam], marker=FAMILY_MARKERS[fam], markersize=3.5,
                        markeredgecolor="white", markeredgewidth=0.5, linewidth=1.3, label=f"{fam}")
            ax.set_ylim(-0.02, 1.02)
            ax.set_xticks([k for k in ks if k in (3, 5, 7, 9, 12, 16, 18) or len(ks) <= 8])
            if i == 0:
                ax.set_title(cl)
            if j == 0:
                ax.set_ylabel(f"{METRIC_NAMES.get(metric, metric)}\n{cond}")
            if i == len(conds) - 1:
                ax.set_xlabel("k (nº de clusters)")
            if i == 0:
                ax.text(0.02, 0.03, "← under", transform=ax.transAxes, fontsize=7, color=INK2, va="bottom")
                ax.text(0.98, 0.03, "over →", transform=ax.transAxes, fontsize=7, color=INK2, va="bottom", ha="right")
    h, l = axs[0, 0].get_legend_handles_labels()
    if show_all and len(others):
        h.append(Line2D([0], [0], color=INK2, linewidth=0.7, alpha=0.5))
        l.append("outras configurações")
    fig.legend(h, l, loc="lower center", ncol=len(l), bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(title or f"{METRIC_NAMES.get(metric, metric)} em função de k (média ± desvio entre sementes)", y=1.0, fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def plot_heatmap_k(df, metric: str, k: int, conds=None, title=""):
    """Média (± desvio) da métrica em k, por configuração de redutor (linhas) e agrupador (colunas); um painel por condição."""
    d = add_method(df)
    conds = conds or condition_order(d)
    clusterers = clusterer_order(d["clusterer_short"])
    order = (d[["reducer", "reducer_short"]].drop_duplicates()
             .assign(_o=lambda t: t["reducer"].map({"none": 0, "pca": 1, "opentsne": 2, "umap": 3})).sort_values(["_o", "reducer_short"]))
    rows = order["reducer_short"].tolist()
    fig, axs = _grid_axes(1, len(conds), 1.5 + 1.0 * len(clusterers), 0.9 + 0.36 * len(rows), sharey=True)
    for ax, cond in zip(axs[0], conds):
        s = d[(d["condition"] == cond) & (d["k"] == k)].groupby(["reducer_short", "clusterer_short"])[metric]
        mean = s.mean().unstack().reindex(index=rows, columns=clusterers)
        std = s.std(ddof=1).unstack().reindex(index=rows, columns=clusterers)
        im = ax.imshow(mean.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(clusterers)), clusterers, rotation=30, ha="right")
        ax.set_yticks(range(len(rows)), rows)
        ax.grid(False)
        _annotate_heat(ax, mean.to_numpy(), std=std.to_numpy())
        ax.set_title(cond)
    fig.colorbar(im, ax=axs[0].tolist(), fraction=0.02, pad=0.02, label=METRIC_NAMES.get(metric, metric))
    fig.suptitle(title or f"{METRIC_NAMES.get(metric, metric)} em k = {k} (média ± desvio entre sementes)", y=1.02, fontsize=10)
    return fig


def plot_hom_comp(df, ref: dict, conds=None, k_true: int = 9, clusterers=None):
    """Trajetória no plano homogeneidade x completude à medida que k aumenta (círculo vazio = menor k; estrela = k_true).
    Underclustering: homogeneidade baixa e completude alta (canto inferior direito). Overclustering: o oposto."""
    d = add_method(df)
    conds = conds or condition_order(d)
    clusterers = clusterers or clusterer_order(d["clusterer_short"])
    fig, axs = _grid_axes(1, len(conds), 3.9, 3.9, sharex=True, sharey=True)
    for ax, cond in zip(axs[0], conds):
        ax.plot([0, 1], [0, 1], color=GRID, linewidth=0.8, zorder=0)
        for fam, short in ref.items():
            for cl in clusterers:
                s = d[(d["condition"] == cond) & (d["reducer_short"] == short) & (d["clusterer_short"] == cl)]
                g = s.groupby("k")[["homogeneity", "completeness"]].mean().sort_index()
                if g.empty:
                    continue
                ax.plot(g["completeness"], g["homogeneity"], color=FAMILY_COLORS[fam], linestyle=_cl_style(cl),
                        linewidth=1.1, alpha=0.9)
                ax.scatter(g["completeness"].iloc[0], g["homogeneity"].iloc[0], facecolors="white", edgecolors=FAMILY_COLORS[fam],
                           s=22, zorder=3, linewidths=1.0)
                if k_true in g.index:
                    ax.scatter(g.loc[k_true, "completeness"], g.loc[k_true, "homogeneity"], marker="*", color=FAMILY_COLORS[fam],
                               edgecolors="white", linewidths=0.5, s=70, zorder=4)
        ax.set_xlim(0.2, 1.01)
        ax.set_ylim(0.2, 1.01)
        ax.set_xlabel("completude (cai no overclustering)")
        ax.set_title(cond)
    axs[0, 0].set_ylabel("homogeneidade (cai no underclustering)")
    fam_h = [Line2D([0], [0], color=FAMILY_COLORS[f], lw=2, label=f) for f in ref]
    cl_h = [Line2D([0], [0], color=INK2, lw=1.4, linestyle=_cl_style(c), label=c) for c in clusterers]
    mk_h = [Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=INK2, markersize=6, label="menor k"),
            Line2D([0], [0], marker="*", color="w", markerfacecolor=INK2, markersize=10, label=f"k = {k_true}")]
    fig.legend(handles=fam_h + cl_h + mk_h, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.12), fontsize=8)
    fig.suptitle("Homogeneidade × completude ao longo de k", y=1.02, fontsize=10)
    fig.tight_layout()
    return fig


def plot_metric_vs_snr(df, metric: str, k: int, ref: dict, clusterers=None):
    """Métrica em k fixo por condição de ruído (da menos para a mais ruidosa). Cores = família de redutor."""
    d = add_method(df)
    conds = condition_order(d)
    clusterers = clusterers or clusterer_order(d["clusterer_short"])
    fig, axs = _grid_axes(1, len(clusterers), 3.1, 2.7, sharey=True)
    x = np.arange(len(conds))
    for ax, cl in zip(axs[0], clusterers):
        for fam, short in ref.items():
            s = d[(d["k"] == k) & (d["reducer_short"] == short) & (d["clusterer_short"] == cl)].groupby("condition")[metric]
            m, sd = s.mean().reindex(conds), s.std(ddof=1).reindex(conds).fillna(0)
            ax.fill_between(x, (m - sd).values, (m + sd).values, color=FAMILY_COLORS[fam], alpha=0.14, linewidth=0)
            ax.plot(x, m.values, color=FAMILY_COLORS[fam], marker=FAMILY_MARKERS[fam], markersize=4, markeredgecolor="white",
                    markeredgewidth=0.5, label=fam)
        ax.set_xticks(x, conds)
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(cl)
    axs[0, 0].set_ylabel(f"{METRIC_NAMES.get(metric, metric)} (k = {k})")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), bbox_to_anchor=(0.5, -0.07))
    fig.suptitle(f"Efeito do ruído — {METRIC_NAMES.get(metric, metric)} em k = {k}", y=1.02, fontsize=10)
    fig.tight_layout()
    return fig


def plot_seed_boxplot(df, metric: str, k: int, condition: str, top: int | None = None):
    """Distribuição entre sementes por método (ordenado pela mediana); pontos = sementes."""
    d = add_method(df)
    d = d[(d["k"] == k) & (d["condition"] == condition)]
    order = d.groupby("method_short")[metric].median().sort_values().index.tolist()
    if top:
        order = order[-top:]
    fig, ax = plt.subplots(figsize=(7, 0.3 * len(order) + 1.3))
    data = [d.loc[d["method_short"] == m, metric].to_numpy() for m in order]
    ax.boxplot(data, vert=False, widths=0.6, showfliers=False, medianprops=dict(color=CATEGORICAL[3], linewidth=1.4),
               boxprops=dict(color=INK2), whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
    rng = np.random.default_rng(0)
    for i, v in enumerate(data, start=1):
        ax.scatter(v, i + rng.uniform(-0.15, 0.15, len(v)), s=8, color=CATEGORICAL[0], alpha=0.7, linewidths=0, zorder=3)
    ax.set_yticks(range(1, len(order) + 1), order, fontsize=7)
    ax.set_xlabel(METRIC_NAMES.get(metric, metric))
    ax.set_title(f"{METRIC_NAMES.get(metric, metric)} entre sementes — k = {k}, {condition}")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- under/overclustering: destino das classes
def plot_class_fate(df, method_short: str, condition: str):
    """Para um método e uma condição: por classe e k, (a) fração de sementes em que a classe é recuperada,
    (b) fração da classe que cai no cluster modal e (c) nº efetivo de clusters que a dividem."""
    d = add_method(df)
    d = d[(d["method_short"] == method_short) & (d["condition"] == condition)]
    f = class_fate_vs_k(d)
    ks = sorted(f["k"].unique())
    cls = sorted(f["class"].unique())
    names = [f"{c} · {CLASS_NAMES.get(c, '')}" for c in cls]
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 3.7), sharey=True)
    specs = [("recovered", "(a) classe recuperada\n(fração das sementes)", "Blues", 0, 1, "{:.1f}"),
             ("recall_modal", "(b) fração da classe no\ncluster modal", "Blues", 0, 1, "{:.2f}"),
             ("split_eff", "(c) nº efetivo de clusters\nque dividem a classe", "Oranges", 1, max(3.0, float(f["split_eff"].max())), "{:.1f}")]
    for ax, (col, ttl, cmap, lo, hi, fmt) in zip(axs, specs):
        M = f.pivot(index="class", columns="k", values=col).reindex(index=cls, columns=ks).to_numpy()
        im = ax.imshow(M, cmap=cmap, vmin=lo, vmax=hi, aspect="auto")
        ax.set_xticks(range(len(ks)), ks)
        ax.set_yticks(range(len(cls)), names)
        ax.grid(False)
        ax.set_xlabel("k")
        ax.set_title(ttl, fontsize=9)
        _annotate_heat(ax, M, fmt=fmt, vmax=hi, vmin=lo, cmap=cmap, fontsize=6.5)
        if 9 in ks:
            ax.axvline(ks.index(9) + 0.5, color=INK, linewidth=0.8, linestyle="--")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.suptitle(f"Destino das classes — {method_short} · {condition}   (tracejado: k verdadeiro)", y=1.03, fontsize=10)
    fig.tight_layout()
    return fig


def plot_merge_matrices(df, k: int, methods: list, condition: str, ncols: int = 4):
    """Matrizes de fusão (classe -> classe que domina o seu cluster modal) para vários métodos, em um k.
    Diagonal = recuperada; fora da diagonal = absorvida pela classe da coluna."""
    d = add_method(df)
    d = d[d["condition"] == condition]
    nr = int(np.ceil(len(methods) / ncols))
    fig, axs = plt.subplots(nr, ncols, figsize=(3.35 * ncols, 3.45 * nr), squeeze=False)
    im = None
    for ax, m in zip(axs.ravel(), methods):
        mm = merge_matrix(d[d["method_short"] == m], k)
        im = ax.imshow(mm.to_numpy(), cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(mm.columns)), mm.columns, fontsize=7)
        ax.set_yticks(range(len(mm.index)), mm.index, fontsize=7)
        ax.grid(False)
        ax.set_title(m, fontsize=8)
        _annotate_heat(ax, mm.to_numpy(), fmt="{:.1f}", fontsize=5.5)
    for ax in axs.ravel()[len(methods):]:
        ax.axis("off")
    for ax in axs[:, 0]:
        ax.set_ylabel("classe verdadeira")
    for ax in axs[-1]:
        ax.set_xlabel("classe que domina o cluster")
    fig.suptitle(f"Fusões em k = {k} — {condition}   (diagonal = classe recuperada)", y=1.0, fontsize=10)
    fig.tight_layout()
    return fig


def plot_contingency(y_true, y_pred, title="", classes=None):
    """Fração de cada classe verdadeira (linha) em cada cluster (coluna); colunas ordenadas pela classe dominante."""
    classes = np.unique(y_true) if classes is None else np.asarray(classes)
    cm = contingency(y_true, y_pred, classes)
    frac = cm / cm.sum(axis=1, keepdims=True)
    order = np.lexsort((-cm.sum(axis=0), cm.argmax(axis=0)))
    frac = frac[:, order]
    fig, ax = plt.subplots(figsize=(1.4 + 0.42 * frac.shape[1], 1.0 + 0.36 * len(classes)))
    im = ax.imshow(frac, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(frac.shape[1]), [f"{cm.argmax(axis=0)[o] + 1}" for o in order], fontsize=7)
    ax.set_yticks(range(len(classes)), [f"{int(c)} · {CLASS_NAMES.get(int(c), '')}" for c in classes], fontsize=7.5)
    ax.set_xlabel("cluster (rótulo = classe dominante)")
    ax.set_title(title, fontsize=9)
    ax.grid(False)
    _annotate_heat(ax, frac, fmt="{:.0f}", fontsize=6.5, vmax=1.0)
    for t in ax.texts:
        t.set_text(f"{float(t.get_text()) * 100:.0f}")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="fração da classe")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- escolha de k sem rótulos
def plot_criteria_curves(df, method_short: str, condition: str, k_true: int = 9):
    """Para um método/condição: (1) ARI e AMI vs k; (2) silhouette interna; (3) BIC e AIC (só GMM), com o k que cada
    critério escolheria (marcador) e o k verdadeiro (tracejado). Média ± desvio entre sementes."""
    d = add_method(df)
    d = d[(d["method_short"] == method_short) & (d["condition"] == condition)]
    is_gmm = d["bic"].notna().any()
    has_ch = "calinski_harabasz" in d.columns and d["calinski_harabasz"].notna().any()   # v4
    n = 2 + int(is_gmm) + 2 * int(has_ch)
    fig, axs = plt.subplots(n, 1, figsize=(6.2, 2.2 * n + 0.6), sharex=True)
    ks = sorted(d["k"].unique())

    def band(ax, col, color, label, pick=None, scale=1.0):
        g = d.groupby("k")[col]
        m, sd = g.mean() / scale, g.std(ddof=1).fillna(0) / scale
        ax.fill_between(m.index, m - sd / 1, m + sd / 1, color=color, alpha=0.14, linewidth=0)
        ax.plot(m.index, m.values, color=color, marker="o", markersize=3.5, markeredgecolor="white", markeredgewidth=0.5, label=label)
        if pick == "max":
            ax.scatter(m.idxmax(), m.max(), marker="*", s=110, color=color, edgecolors="white", linewidths=0.6, zorder=4)
        elif pick == "min":
            ax.scatter(m.idxmin(), m.min(), marker="*", s=110, color=color, edgecolors="white", linewidths=0.6, zorder=4)

    band(axs[0], "ari", CATEGORICAL[0], "ARI", "max")
    band(axs[0], "ami", CATEGORICAL[1], "AMI", "max")
    axs[0].set_ylabel("métrica externa")
    axs[0].set_ylim(-0.02, 1.02)
    band(axs[1], "silhouette_internal", CATEGORICAL[2], "Silhouette", "max")
    axs[1].set_ylabel("silhouette (interna)")
    if is_gmm:
        band(axs[2], "bic", CATEGORICAL[3], "BIC", "min", scale=1e6)
        band(axs[2], "aic", CATEGORICAL[4], "AIC", "min", scale=1e6)
        axs[2].set_ylabel("BIC / AIC (×10⁶)")
    if has_ch:
        band(axs[n - 2], "calinski_harabasz", CATEGORICAL[5], "Calinski-Harabasz", "max", scale=1e3)
        axs[n - 2].set_ylabel("Calinski-Harabasz (×10³)")
        band(axs[n - 1], "davies_bouldin", CATEGORICAL[6], "Davies-Bouldin", "min")
        axs[n - 1].set_ylabel("Davies-Bouldin")
    for ax in axs:
        ax.axvline(k_true, color=INK2, linewidth=0.8, linestyle="--")
        ax.legend(loc="best")
    axs[-1].set_xlabel("k (nº de clusters)")
    axs[-1].set_xticks(ks)
    fig.suptitle(f"{method_short} · {condition}   (★ = k escolhido pelo critério; tracejado = k verdadeiro)", y=1.0, fontsize=9.5)
    fig.tight_layout()
    return fig


def plot_k_selected(sel, criterion: str, conds=None, k_true: int = 9):
    """k escolhido pelo critério interno, uma ponta por semente, por método (linhas) e condição (cores).
    ◆ = k de melhor ARI (ou da métrica usada em k_selection) (média entre sementes); tracejado = k verdadeiro."""
    s = sel[sel["criterion"] == criterion]
    mname = METRIC_NAMES.get(s["metric"].iloc[0], s["metric"].iloc[0]) if "metric" in s.columns and len(s) else "ARI"
    conds = conds or condition_order(s)
    rows = [(r, c) for r in sorted(s["reducer_short"].unique()) for c in clusterer_order(s["clusterer_short"]) if ((s["reducer_short"] == r) & (s["clusterer_short"] == c)).any()]
    fig, ax = plt.subplots(figsize=(7.2, 0.27 * len(rows) + 1.5))
    rng = np.random.default_rng(0)
    for yi, (r, c) in enumerate(rows):
        for j, cond in enumerate(conds):
            t = s[(s["reducer_short"] == r) & (s["clusterer_short"] == c) & (s["condition"] == cond)]
            ax.scatter(t["k_selected"] + rng.uniform(-0.18, 0.18, len(t)), np.full(len(t), yi + (j - (len(conds) - 1) / 2) * 0.22),
                       s=9, color=CONDITION_COLORS[j % 4], alpha=0.75, linewidths=0, label=cond if yi == 0 else None)
        kb = s[(s["reducer_short"] == r) & (s["clusterer_short"] == c)]["k_best"].mean()
        ax.scatter(kb, yi, marker="D", s=26, color="white", edgecolors=INK, linewidths=0.9, zorder=5, label=f"k de melhor {mname}" if yi == 0 else None)
    ax.axvline(k_true, color=INK2, linewidth=0.8, linestyle="--")
    ax.set_yticks(range(len(rows)), [f"{r} + {c}" for r, c in rows], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("k escolhido")
    ax.set_title(f"k escolhido por {criterion} (um ponto por semente)", fontsize=9.5)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", ncol=1, fontsize=7)
    fig.tight_layout()
    return fig


def plot_regret_heatmap(summary, conds=None, criteria=("Silhouette", "BIC", "AIC"), metric_label: str = "ARI"):
    """Perda média da métrica (ARI por padrão) por usar o k escolhido pelo critério em vez do melhor k da grade (menor = melhor)."""
    s = summary[summary["criterion"].isin(criteria)]
    conds = conds or list(dict.fromkeys(s["condition"]))
    rows = [(r, c) for r in sorted(s["reducer_short"].unique()) for c in clusterer_order(s["clusterer_short"]) if ((s["reducer_short"] == r) & (s["clusterer_short"] == c)).any()]
    cols = [(cr, cd) for cr in criteria for cd in conds if ((s["criterion"] == cr) & (s["condition"] == cd)).any()]
    M = np.full((len(rows), len(cols)), np.nan)
    for i, (r, c) in enumerate(rows):
        for j, (cr, cd) in enumerate(cols):
            t = s[(s["reducer_short"] == r) & (s["clusterer_short"] == c) & (s["criterion"] == cr) & (s["condition"] == cd)]
            if len(t):
                M[i, j] = float(t["regret_mean"].iloc[0])
    fig, ax = plt.subplots(figsize=(1.8 + 0.62 * len(cols), 1.0 + 0.3 * len(rows)))
    vmax = max(0.05, float(np.nanmax(M)))
    im = ax.imshow(M, cmap="Oranges", vmin=0, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)), [f"{cr}\n{cd}" for cr, cd in cols], fontsize=7)
    ax.set_yticks(range(len(rows)), [f"{r} + {c}" for r, c in rows], fontsize=7)
    ax.grid(False)
    _annotate_heat(ax, M, fmt="{:.2f}", vmax=vmax, cmap="Oranges", fontsize=6.5)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label=f"perda de {metric_label} (melhor k − k escolhido)")
    ax.set_title("Custo de escolher k sem rótulos", fontsize=9.5)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- v4: desempenho por classe e diferença crítica
def plot_class_f1_heatmap(table, k: int, condition: str):
    """F1 médio por classe (colunas) e método (linhas): quais estruturas cada método perde (tabela de class_f1_table)."""
    M = table.to_numpy(dtype=float)
    cls = list(table.columns)
    fig, ax = plt.subplots(figsize=(1.8 + 0.62 * len(cls), 1.1 + 0.3 * len(table)))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cls)), [f"{c} · {CLASS_NAMES.get(int(c), '')}" for c in cls], rotation=35, ha="right", fontsize=7)
    ax.set_yticks(range(len(table)), table.index, fontsize=7)
    ax.grid(False)
    _annotate_heat(ax, M, fmt="{:.2f}", fontsize=6.5)
    value = table.attrs.get("value", "F1")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label=f"{value} médio entre sementes")
    ax.set_title(f"{value} por classe — k = {k}, {condition}", fontsize=9.5)
    fig.tight_layout()
    return fig


def plot_critical_difference(res: dict, title: str = ""):
    """Diagrama de diferença crítica (Demšar, 2006): posto médio de cada método (1 = melhor); métodos ligados por
    uma barra NÃO diferem significativamente (Nemenyi). `res` vem de analysis.critical_difference."""
    ranks, cd = res["ranks"], res["cd"]
    m = len(ranks)
    lo, hi = 1, max(m, int(np.ceil(ranks.max())))
    half = int(np.ceil(m / 2))
    n_cl = len(res["cliques"])
    fig_h = 1.3 + 0.24 * half + 0.12 * n_cl
    fig, ax = plt.subplots(figsize=(9.0, fig_h))
    ax.set_xlim(lo - 0.5, hi + 0.5)
    ax.set_ylim(-(half + 1.2), 1.6)
    ax.axis("off")
    ax.plot([lo, hi], [0, 0], color=INK, linewidth=0.9)
    for t in range(lo, hi + 1):
        ax.plot([t, t], [0, 0.12], color=INK, linewidth=0.8)
        ax.text(t, 0.22, str(t), ha="center", va="bottom", fontsize=7)
    ax.plot([lo, lo + cd], [1.15, 1.15], color=CATEGORICAL[3], linewidth=2)
    ax.text(lo + cd / 2, 1.25, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=7.5, color=CATEGORICAL[3])
    for i, (name, r) in enumerate(ranks.items()):
        left = i < half
        row = i if left else m - 1 - i
        yy = -(row + 0.9)
        x_text = lo - 0.45 if left else hi + 0.45
        ax.plot([r, r, x_text], [0, yy, yy], color=INK2, linewidth=0.6)
        ax.text(x_text + (-0.05 if left else 0.05), yy, f"{name} ({r:.1f})", ha="right" if left else "left", va="center", fontsize=7)
    for j, cl in enumerate(res["cliques"]):
        yb = -0.25 - 0.14 * j
        ax.plot([ranks[cl[0]] - 0.03, ranks[cl[-1]] + 0.03], [yb, yb], color=CATEGORICAL[0], linewidth=2.2, solid_capstyle="round")
    ax.set_title(title or f"Diferença crítica (Nemenyi, α = 0,05) — {res['n_seeds']} sementes, Friedman p = {res['friedman_p']:.2g}",
                 fontsize=9.5)
    return fig
