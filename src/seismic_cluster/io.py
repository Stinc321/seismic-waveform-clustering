"""Carregamento dos dados brutos e persistência do conjunto de dados processado."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from .config import resolve_dir


def raw_paths(cfg: dict) -> tuple[Path, Path]:
    raw = resolve_dir(cfg, "raw_dir") / cfg["data"]["variant"]
    return raw / cfg["data"]["volume_file"], raw / cfg["data"]["labels_file"]


def file_sha1(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()[:12]


def load_raw(cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Lê o pseudo-volume e os rótulos.

    Retorna
    -------
    traces : (ny, nx, nt) float32 — traces[i, j, :] é a forma de onda do ponto (i, j)
    labels : (ny, nx) uint8       — classe verdadeira de cada ponto
    """
    vol_path, lab_path = raw_paths(cfg)
    for p in (vol_path, lab_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Arquivo não encontrado: {p}\n"
                f"Gere os dados com:  python scripts/make_data.py   (ou ajuste paths.raw_dir / data.variant em config/config.yaml)."
            )
    with np.load(vol_path) as f:
        vol = f[cfg["data"]["volume_key"]]
    with np.load(lab_path) as f:
        labels = f[cfg["data"]["labels_key"]]

    traces = np.ascontiguousarray(vol.transpose(*cfg["data"]["volume_to_yxt"]), dtype=np.float32)
    if labels.shape != traces.shape[:2]:
        raise ValueError(
            f"Formas incompatíveis: traces {traces.shape} vs labels {labels.shape}. "
            f"Revise data.volume_to_yxt em config.yaml (layout atual do arquivo: {vol.shape})."
        )
    return traces, labels


def traces_to_matrix(traces: np.ndarray, labels: np.ndarray):
    """Vetoriza o volume: cada ponto (i, j) vira uma linha.

    Retorna X (N, nt), y (N,), rows (N,), cols (N,), com N = ny * nx e ordem C (linha a linha).
    """
    ny, nx, nt = traces.shape
    X = traces.reshape(-1, nt)
    y = labels.reshape(-1)
    rows, cols = np.divmod(np.arange(ny * nx), nx)
    return X, y, rows, cols


def save_dataset(cfg: dict, arrays: dict, meta: dict) -> Path:
    out = resolve_dir(cfg, "processed_dir", create=True)
    np.savez_compressed(out / "dataset.npz", **arrays)
    meta = {**meta, "created": datetime.now().isoformat(timespec="seconds")}
    with open(out / "meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
    return out


def load_dataset(cfg: dict) -> tuple[dict, dict]:
    """Retorna (arrays, meta). arrays: X, y, rows, cols, idx, shape."""
    out = resolve_dir(cfg, "processed_dir")
    path = out / "dataset.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} não existe. Rode a preparação dos dados (notebook, seção 2, ou run_experiments.py --prepare).")
    with np.load(path) as f:
        arrays = {k: f[k] for k in f.files}
    with open(out / "meta.json", "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    return arrays, meta
