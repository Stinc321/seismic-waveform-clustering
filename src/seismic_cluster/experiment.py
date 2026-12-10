"""Orquestração dos experimentos: jobs, cache de embeddings, checkpoint por job, paralelismo e manifesto.

Unidade de trabalho (job) = (redutor, parâmetros do redutor, semente).
Cada job:
  1. obtém o embedding (do cache ou calculando; cada embedding é calculado UMA vez e reutilizado por
     todos os agrupadores e valores de k);
  2. roda cada agrupador (x cada configuração) x cada k;
  3. calcula as métricas externas (único ponto que usa os rótulos) e uma métrica interna (silhouette);
  4. grava um CSV e um NPZ de rótulos previstos em results/ (checkpoint: jobs prontos são pulados).

A semente s controla tanto o redutor (se estocástico: openTSNE, UMAP) quanto o agrupador.
Cada condição de ruído tem seu próprio cfg (condition_configs), pastas e checkpoints; run_conditions roda todas
num único pool de processos.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .clusterers import cluster
from .config import clean_config, noise_varies_with_seed, resolve_dir, stable_hash
from .io import load_dataset
from .metrics import class_diagnostics, external_metrics, scenario
from .pipeline import job_matrix
from .preprocessing import noise_seed_for
from .reducers import is_stochastic, reduce

SILHOUETTE_SAMPLE = 2000   # padrão (v3); configurável em evaluation.silhouette_sample


# ----------------------------------------------------------------------------- especificação dos jobs
def _label(name: str, entry: dict) -> str:
    if not entry:
        return name
    return f"{name}(" + ",".join(f"{k}={v}" for k, v in sorted(entry.items())) + ")"


def reducer_specs(cfg: dict) -> list[dict]:
    """Lista de redutores habilitados x configurações da grade."""
    specs = []
    for name, rc in cfg["reducers"].items():
        if not rc.get("enabled", True):
            continue
        fixed = rc.get("fixed", {}) or {}
        for entry in rc.get("grid", [{}]) or [{}]:
            specs.append({"name": name, "entry": entry, "params": {**fixed, **entry}, "label": _label(name, entry)})
    return specs


def clusterer_specs(cfg: dict) -> list[dict]:
    specs = []
    for name, cc in cfg["clusterers"].items():
        if not cc.get("enabled", True):
            continue
        fixed = cc.get("fixed", {}) or {}
        for entry in cc.get("grid", [{}]) or [{}]:
            specs.append({"name": name, "entry": entry, "params": {**fixed, **entry}, "label": _label(name, entry)})
    return specs


def build_jobs(cfg: dict, data_tag: str) -> list[dict]:
    """Todos os jobs do experimento, com identificadores estáveis (dependem de dados, parâmetros e sementes)."""
    cspecs = clusterer_specs(cfg)
    ks = list(cfg["k_values"])
    vary = noise_varies_with_seed(cfg)
    base_noise_seed = int((cfg.get("noise") or {}).get("seed", 123))
    jobs = []
    for r in reducer_specs(cfg):
        for seed in cfg["seeds"]:
            h = stable_hash(
                {
                    "data": data_tag,
                    "reducer": r["name"],
                    "rparams": r["params"],
                    "seed": seed,
                    "clusterers": [(c["name"], c["params"]) for c in cspecs],
                    "ks": ks,
                    "k_true": cfg["k_true"],
                },
                n=10,
            )
            job = {
                "job_id": f"{r['name']}_{stable_hash(r['params'], 6)}_s{seed:03d}_{h}",
                "reducer": r["name"],
                "reducer_label": r["label"],
                "rparams": r["params"],
                "seed": int(seed),
                "data_tag": data_tag,
            }
            if vary:   # v4: a semente também escolhe a realização do ruído (o data_tag já distingue da v3)
                job["noise_seed"] = noise_seed_for(base_noise_seed, seed, True)
            jobs.append(job)
    return jobs


def _order_by_cost(jobs: list[dict]) -> list[dict]:
    cost = {"opentsne": 0, "none": 1, "umap": 2, "pca": 3}   # mais caros primeiro (melhor balanceamento entre processos)
    return sorted(jobs, key=lambda j: (cost.get(j["reducer"], 9), j["job_id"]))


# ----------------------------------------------------------------------------- cache de embeddings
def _atomic_write_bytes_path(final: Path, writer) -> None:
    tmp = final.with_name(final.stem + f".tmp{os.getpid()}" + final.suffix)
    writer(tmp)
    os.replace(tmp, final)


def embedding_key(data_tag: str, name: str, rparams: dict, seed: int, noise_seed: int | None = None) -> str:
    """Chave do cache. Redutores determinísticos (PCA) não dependem da semente; com ruído por semente (v4), todos
    dependem da realização do ruído (noise_seed). Sem noise_seed, a chave é idêntica à da v3."""
    obj = {"data": data_tag, "reducer": name, "rparams": rparams, "seed": seed if is_stochastic(name) else None}
    if noise_seed is not None:
        obj["noise_seed"] = int(noise_seed)
    return stable_hash(obj, n=12)


def ensure_embedding(cfg: dict, X: np.ndarray, job: dict, n_jobs: int = 1):
    """Retorna (Z, info). 'none' devolve X sem gravar cache; os demais usam o cache em disco."""
    name = job["reducer"]
    if name == "none":
        return X.astype(np.float32, copy=False), {"time_reduce_s": 0.0}

    cache = resolve_dir(cfg, "cache_dir", create=True)
    key = embedding_key(job["data_tag"], name, job["rparams"], job["seed"], job.get("noise_seed"))
    zpath, jpath = cache / f"{name}_{key}.npy", cache / f"{name}_{key}.json"
    if zpath.exists() and jpath.exists():
        with open(jpath, "r", encoding="utf-8") as fh:
            return np.load(zpath), json.load(fh)

    t0 = time.perf_counter()
    Z, info = reduce(name, X, job["rparams"], seed=job["seed"], n_jobs=n_jobs)
    info = {**info, "time_reduce_s": time.perf_counter() - t0}
    _atomic_write_bytes_path(zpath, lambda p: np.save(p, Z))
    _atomic_write_bytes_path(jpath, lambda p: Path(p).write_text(json.dumps(info), encoding="utf-8"))
    return Z, info


# ----------------------------------------------------------------------------- execução de um job
def _internal_silhouette(Z: np.ndarray, labels: np.ndarray, sample: int = SILHOUETTE_SAMPLE) -> float:
    """Silhouette interna (sem rótulos verdadeiros), em subamostra FIXA (RandomState(0)) para ser comparável.

    Devolve NaN se houver menos de 2 clusters (ou clusters == amostras), inclusive dentro da subamostra.
    """
    from sklearn.metrics import silhouette_score

    labels = np.asarray(labels)
    n_samples = len(labels)
    n_clusters = len(np.unique(labels))

    if n_clusters < 2 or n_clusters >= n_samples:
        return float("nan")

    if n_samples <= sample:
        return float(silhouette_score(Z, labels))

    rng = np.random.RandomState(0)
    sample_idx = rng.choice(n_samples, size=sample, replace=False)
    labels_sample = labels[sample_idx]
    n_clusters_sample = len(np.unique(labels_sample))
    if n_clusters_sample < 2 or n_clusters_sample >= sample:
        return float("nan")
    return float(silhouette_score(Z[sample_idx], labels_sample))


def _internal_ch_db(Z: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Calinski-Harabasz (maior = melhor) e Davies-Bouldin (menor = melhor), em TODOS os pontos (custo O(N·k·d))."""
    from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score

    if len(np.unique(labels)) < 2:
        return float("nan"), float("nan")
    Z64 = np.asarray(Z, dtype=np.float64)
    return float(calinski_harabasz_score(Z64, labels)), float(davies_bouldin_score(Z64, labels))


def _part_paths(cfg: dict, job_id: str) -> tuple[Path, Path]:
    parts = resolve_dir(cfg, "results_dir", create=True) / "runs_parts"
    parts.mkdir(parents=True, exist_ok=True)
    return parts / f"{job_id}.csv", parts / f"{job_id}.npz"


def _run_job(cfg: dict, job: dict) -> tuple[str, int]:
    """Executa um job. Roda dentro de um processo trabalhador (ou no processo principal)."""
    from threadpoolctl import threadpool_limits

    csv_path, npz_path = _part_paths(cfg, job["job_id"])
    if csv_path.exists():
        return job["job_id"], 0

    threads = int(cfg["compute"].get("threads_per_worker", 1))
    with threadpool_limits(limits=threads):
        arrays, meta = load_dataset(cfg)
        y = arrays["y"]
        X = job_matrix(cfg, arrays, meta, job["seed"]) if "noise_seed" in job else arrays["X"]
        Z, rinfo = ensure_embedding(cfg, X, job, n_jobs=threads)

        k_true = int(cfg["k_true"])
        classes = np.unique(y)
        ev = cfg.get("evaluation") or {}
        sil_n = int(ev.get("silhouette_sample", SILHOUETTE_SAMPLE))
        background = cfg["data"].get("background_class", 1)
        som_cache: dict = {}
        rows, preds = [], {}
        for cs in clusterer_specs(cfg):
            for k in cfg["k_values"]:
                t0 = time.perf_counter()
                labels, cinfo = cluster(cs["name"], Z, int(k), seed=job["seed"], params=cs["params"], cache=som_cache)
                t_cluster = time.perf_counter() - t0
                m = external_metrics(y, labels, background=background)  # único uso dos rótulos verdadeiros
                ch, db = _internal_ch_db(Z, labels)
                rows.append(
                    {
                        "job_id": job["job_id"],
                        "data_tag": job["data_tag"],
                        "reducer": job["reducer"],
                        "reducer_label": job["reducer_label"],
                        "reducer_params": json.dumps(job["rparams"], sort_keys=True),
                        "seed": job["seed"],
                        "clusterer": cs["name"],
                        "clusterer_label": cs["label"],
                        "clusterer_params": json.dumps(cs["params"], sort_keys=True),
                        "k": int(k),
                        "k_true": k_true,
                        "scenario": scenario(int(k), k_true),
                        **m,
                        **class_diagnostics(y, labels, classes),   # destino de cada classe: fusão (under) / divisão (over)
                        # critérios INTERNOS (sem rótulos) para escolher k: silhouette (todos), BIC/AIC (só GMM)
                        "silhouette_internal": _internal_silhouette(Z, labels, sil_n),
                        "calinski_harabasz": ch,
                        "davies_bouldin": db,
                        "noise_seed": job.get("noise_seed", (cfg.get("noise") or {}).get("seed")),
                        "bic": float(cinfo.get("bic", np.nan)),
                        "aic": float(cinfo.get("aic", np.nan)),
                        "n_samples": int(len(Z)),
                        "n_dims_cluster": int(Z.shape[1]),
                        "time_reduce_s": float(rinfo.get("time_reduce_s", 0.0)),
                        "time_cluster_s": float(t_cluster),
                        "reducer_info": json.dumps({k_: v for k_, v in rinfo.items() if k_ != "time_reduce_s"}),
                        "cluster_info": json.dumps(cinfo),
                    }
                )
                preds[f"{cs['label']}|k{k}"] = labels.astype(np.uint8)

    # grava primeiro os rótulos previstos e, por último, o CSV (o CSV é o marcador de job concluído)
    _atomic_write_bytes_path(npz_path, lambda p: np.savez_compressed(p, **preds))
    _atomic_write_bytes_path(csv_path, lambda p: pd.DataFrame(rows).to_csv(p, index=False))
    return job["job_id"], len(rows)


# ----------------------------------------------------------------------------- execução em lote
def status(cfg: dict, data_tag: str) -> pd.DataFrame:
    jobs = build_jobs(cfg, data_tag)
    done = [_part_paths(cfg, j["job_id"])[0].exists() for j in jobs]
    return pd.DataFrame(
        {"job_id": [j["job_id"] for j in jobs], "reducer": [j["reducer_label"] for j in jobs],
         "seed": [j["seed"] for j in jobs], "done": done}
    )


def expected_runs(cfg: dict, data_tag: str) -> int:
    return len(build_jobs(cfg, data_tag)) * len(clusterer_specs(cfg)) * len(cfg["k_values"])


def write_manifest(cfg: dict, meta: dict) -> Path:
    import sklearn

    def _ver(mod: str) -> str:
        try:
            return __import__(mod).__version__
        except Exception:
            return "?"

    out = resolve_dir(cfg, "results_dir", create=True) / "manifest.json"
    manifest = {
        "written": datetime.now().isoformat(timespec="seconds"),
        "config_path": cfg.get("_config_path"),
        "config": clean_config(cfg),
        "dataset": meta,
        "software": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "umap-learn": _ver("umap"),
            "openTSNE": _ver("openTSNE"),
            "minisom": _ver("minisom"),
        },
    }
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return out


def run_conditions(conds: dict, prepare="auto", force: bool = False, verbose: int = 5) -> pd.DataFrame:
    """Roda (ou retoma) TODAS as condições num único pool de processos e devolve o DataFrame consolidado.

    conds   : saída de condition_configs(cfg) -> {rótulo: cfg}
    prepare : "auto" (gera o dataset da condição só se faltar) | True (regenera sempre) | False (exige que exista)
    force   : descarta checkpoints e recalcula
    """
    from .pipeline import prepare_dataset

    tasks = []
    for label, c in conds.items():
        exists = (resolve_dir(c, "processed_dir") / "dataset.npz").exists()
        if prepare is True or (prepare == "auto" and not exists):
            prepare_dataset(c)
        arrays, meta = load_dataset(c)
        write_manifest(c, meta)
        jobs = build_jobs(c, meta["data_tag"])
        if force:
            for j in jobs:
                for p in _part_paths(c, j["job_id"]):
                    p.unlink(missing_ok=True)
        pending = [j for j in jobs if not _part_paths(c, j["job_id"])[0].exists()]
        print(f"[{label}] {len(jobs)} jobs | {len(jobs) - len(pending)} já concluídos | {len(pending)} pendentes")
        # embeddings determinísticos (PCA): calcula uma vez no processo principal, evitando condição de corrida.
        # Com ruído por semente (v4) cada job tem seu próprio dado => não há embedding compartilhado nem corrida.
        seen = set()
        for j in pending:
            if "noise_seed" not in j and j["reducer"] != "none" and not is_stochastic(j["reducer"]):
                key = embedding_key(j["data_tag"], j["reducer"], j["rparams"], j["seed"])
                if key not in seen:
                    seen.add(key)
                    ensure_embedding(c, arrays["X"], j)
        tasks += [(c, j) for j in pending]

    if tasks:
        order = {"opentsne": 0, "none": 1, "umap": 2, "pca": 3}
        tasks.sort(key=lambda t: (order.get(t[1]["reducer"], 9), t[0]["_condition"]["tag"], t[1]["job_id"]))
        n_workers = int(next(iter(conds.values()))["compute"].get("n_workers", 1))
        t0 = time.perf_counter()
        Parallel(n_jobs=n_workers, verbose=verbose)(delayed(_run_job)(c, j) for c, j in tasks)
        print(f"Concluído em {(time.perf_counter() - t0) / 60:.1f} min")
    return load_all_results(conds)


def collect_results(cfg: dict, data_tag: str | None = None, save: bool = True) -> pd.DataFrame:
    """Consolida os CSVs dos jobs da configuração ATUAL de UMA condição (partes de configurações antigas são ignoradas)."""
    if data_tag is None:
        data_tag = load_dataset(cfg)[1]["data_tag"]
    frames, missing = [], []
    for j in build_jobs(cfg, data_tag):
        p = _part_paths(cfg, j["job_id"])[0]
        (frames if p.exists() else missing).append(pd.read_csv(p) if p.exists() else j["job_id"])
    if missing:
        print(f"Aviso [{cfg['_condition']['label']}]: {len(missing)} jobs ainda sem resultado (rode run_conditions para concluí-los).")
    if not frames:
        raise RuntimeError(f"Nenhum resultado encontrado para a condição {cfg['_condition']['label']}.")
    df = pd.concat(frames, ignore_index=True)
    df["condition"] = cfg["_condition"]["label"]
    df["cond_tag"] = cfg["_condition"]["tag"]
    df["snr_db"] = np.nan if cfg["_condition"]["snr_db"] is None else float(cfg["_condition"]["snr_db"])
    if save:
        df.to_csv(resolve_dir(cfg, "results_dir", create=True) / "runs.csv", index=False)
    return df


def load_all_results(conds: dict, save: bool = True) -> pd.DataFrame:
    """Concatena os resultados de todas as condições (cada uma também grava seu próprio runs.csv)."""
    frames = []
    for label, c in conds.items():
        try:
            frames.append(collect_results(c, save=save))
        except RuntimeError as e:
            print(f"Aviso: {e}")
    if not frames:
        raise RuntimeError("Nenhum resultado encontrado em nenhuma condição.")
    return pd.concat(frames, ignore_index=True)


def load_predictions(cfg: dict, job_id: str) -> dict[str, np.ndarray]:
    npz = _part_paths(cfg, job_id)[1]
    with np.load(npz) as f:
        return {k: f[k] for k in f.files}


def find_job(cfg: dict, data_tag: str, reducer_label: str, seed: int) -> dict:
    for j in build_jobs(cfg, data_tag):
        if j["reducer_label"] == reducer_label and j["seed"] == seed:
            return j
    raise KeyError(f"Job não encontrado: {reducer_label}, semente {seed}")
