"""Preparação do conjunto de dados de UMA condição (um nível de ruído). Usar cfg vindo de condition_configs()."""
from __future__ import annotations

import numpy as np

from .config import clean_config, noise_varies_with_seed
from .io import file_sha1, load_raw, raw_paths, save_dataset, traces_to_matrix
from .preprocessing import add_noise, apply_scaling, data_tag, make_noise, noise_options, noise_seed_for, sample_indices


def prepare_dataset(cfg: dict, verbose: bool = True):
    """Carrega o volume, adiciona o ruído da condição, escalona (globalmente), amostra os traços e grava dataset.npz.

    Todas as combinações redutor x agrupador usam EXATAMENTE este conjunto de traços.
    Retorna (arrays, meta).
    """
    if "_condition" not in cfg:
        raise ValueError("Use uma configuração de condition_configs(cfg): ela define o nível de ruído e as pastas.")
    traces, labels = load_raw(cfg)
    X_all, y_all, rows_all, cols_all = traces_to_matrix(traces, labels)
    X_clean_all = X_all
    nz = cfg.get("noise") or {}
    opts = noise_options(nz)
    vary = noise_varies_with_seed(cfg)
    # ruído ANTES do escalonamento e da amostragem. Com vary_with_seed, X guarda a realização da semente 0 (igual à v3)
    # e as demais são geradas sob demanda em job_matrix() a partir de X_clean.
    X_all, noise_info = add_noise(X_all, nz.get("snr_db"), noise_seed_for(nz.get("seed", 123), 0, vary),
                                  kind=opts["kind"], band_hz=opts["band_hz"], dt_ms=float(cfg["data"].get("dt_ms", 4.0)),
                                  spatial_sigma=opts["spatial_sigma"], grid_shape=tuple(labels.shape))
    if vary:
        noise_info = {**noise_info, "vary_with_seed": True, "base_seed": int(nz.get("seed", 123))}
    X_all, scale_info = apply_scaling(X_all, cfg["preprocessing"]["scaling"])

    s = cfg["sampling"]
    idx = sample_indices(y_all, s["n_samples"], s["scheme"], s["seed"])

    arrays = {
        "X": np.ascontiguousarray(X_all[idx], dtype=np.float32),
        "y": y_all[idx],
        "rows": rows_all[idx].astype(np.int32),
        "cols": cols_all[idx].astype(np.int32),
        "idx": idx.astype(np.int64),
        "shape": np.array(labels.shape),
        "labels_map": labels,
    }
    if vary:
        arrays["X_clean"] = np.ascontiguousarray(X_clean_all[idx], dtype=np.float32)
    vol_path, lab_path = raw_paths(cfg)
    sha = {vol_path.name: file_sha1(vol_path), lab_path.name: file_sha1(lab_path)}
    # o data_tag inclui: índices amostrados, pré-processamento, ruído (se houver), variante e hash dos arquivos brutos
    # => cache/checkpoints de OUTRO dado (ou de outra geração do mesmo dado) nunca são reaproveitados por engano
    tag_cfg = {**cfg["preprocessing"], **scale_info, **({"noise": noise_info} if noise_info else {}),
               "variant": cfg["data"]["variant"], "raw_sha1": sha}
    tag = data_tag(idx, tag_cfg)
    classes, counts_all = np.unique(y_all, return_counts=True)
    _, counts_s = np.unique(arrays["y"], return_counts=True)
    meta = {
        "data_tag": tag,
        "condition": cfg["_condition"],
        "variant": cfg["data"]["variant"],
        "n_total": int(len(y_all)),
        "n_samples": int(len(idx)),
        "n_dims": int(X_all.shape[1]),
        "map_shape_yx": [int(v) for v in labels.shape],
        "preprocessing": {**cfg["preprocessing"], **scale_info},
        "noise": noise_info or None,
        "sampling": dict(s),
        "classes": [int(c) for c in classes],
        "class_counts_total": [int(c) for c in counts_all],
        "class_counts_sample": [int(c) for c in counts_s],
        "raw_files_sha1": sha,
        "config": clean_config(cfg),
    }
    out = save_dataset(cfg, arrays, meta)
    if verbose:
        nz_txt = "sem ruído adicional" if not noise_info else (
            f"ruído {noise_info['snr_db']:g} dB (medido: {noise_info['measured_snr_db']:.2f} dB)")
        print(f"[{cfg['_condition']['label']}] dataset em {out} | data_tag = {tag} | X = {arrays['X'].shape} | {nz_txt}")
    return arrays, meta


def job_matrix(cfg: dict, arrays: dict, meta: dict, seed: int | None) -> np.ndarray:
    """Matriz de traços que a execução de semente `seed` deve usar.

    Ruído fixo (v3): sempre arrays["X"]. Ruído por semente (noise.vary_with_seed, v4): X_clean + a realização de ruído
    da semente (base + seed), gerada no volume INTEIRO e depois amostrada, como na preparação. A semente 0 devolve
    arrays["X"] sem recalcular. Não usa rótulos.
    """
    nz = meta.get("noise") or {}
    if not nz.get("vary_with_seed") or seed is None or int(seed) == 0:
        return arrays["X"]
    ny, nx = (int(v) for v in arrays["shape"])
    nt = arrays["X_clean"].shape[1]
    noise = make_noise((ny * nx, nt), nz["noise_sigma"], noise_seed_for(nz["base_seed"], seed, True),
                       kind=nz.get("noise_type", "white"), band_hz=nz.get("band_hz"), dt_ms=float(nz.get("dt_ms", 4.0)),
                       spatial_sigma=float(nz.get("spatial_sigma", 0.0)), grid_shape=(ny, nx))
    X = (arrays["X_clean"] + noise[arrays["idx"]]).astype(np.float32)
    X, _ = apply_scaling(X, cfg["preprocessing"]["scaling"])
    return np.ascontiguousarray(X, dtype=np.float32)
