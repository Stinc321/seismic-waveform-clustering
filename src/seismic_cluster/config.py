"""Leitura da configuração e utilitários de caminho/hash."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def setup_environment() -> None:
    """Garante que `src/` esteja no sys.path E no PYTHONPATH (herdado pelos processos paralelos)."""
    src = str(PROJECT_ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    current = os.environ.get("PYTHONPATH", "")
    if src not in current.split(os.pathsep):
        os.environ["PYTHONPATH"] = src + (os.pathsep + current if current else "")


def _deep_merge(base: dict, over: dict) -> dict:
    """Mescla recursivamente `over` sobre `base` (dicionários se mesclam; listas e valores são substituídos)."""
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def _resolve_config_path(path, relative_to: Path | None = None) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    for cand in ([relative_to / p] if relative_to else []) + [Path.cwd() / p, PROJECT_ROOT / p]:
        if cand.exists():
            return cand.resolve()
    return (PROJECT_ROOT / p).resolve()


def _read_yaml(path: Path, _chain: tuple = ()) -> dict:
    """Lê um YAML; a chave `base:` (caminho relativo ao próprio arquivo) herda de outro YAML."""
    if str(path) in _chain:
        raise ValueError(f"Herança circular de configuração: {' -> '.join(_chain + (str(path),))}")
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    base = cfg.pop("base", None)
    if base:
        parent = _read_yaml(_resolve_config_path(base, path.parent), _chain + (str(path),))
        cfg = _deep_merge(parent, cfg)
    return cfg


def load_config(path: str | os.PathLike | None = None) -> dict:
    """Carrega o YAML. Ordem: argumento > variável SEISMIC_CONFIG > config/config.yaml.

    Suporta herança: `base: config.yaml` num YAML (ex.: config_snr10.yaml) herda tudo do arquivo base e
    sobrescreve só o que for redefinido (mesclagem recursiva de dicionários).
    """
    chosen = path or os.environ.get("SEISMIC_CONFIG") or (PROJECT_ROOT / "config" / "config.yaml")
    chosen = _resolve_config_path(chosen)
    cfg = _read_yaml(chosen)
    cfg["_config_path"] = str(chosen)
    return cfg


def resolve_dir(cfg: dict, key: str, create: bool = False) -> Path:
    """Resolve cfg['paths'][key]; relativo => a partir da raiz do projeto."""
    p = Path(cfg["paths"][key])
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    if create:
        p.mkdir(parents=True, exist_ok=True)
    return p


# ----------------------------------------------------------------------------- condições (níveis de ruído)
def snr_tag(snr_db) -> str:
    """Nome de pasta da condição: snr10, snr05, snr02, ... ou 'clean' (sem ruído)."""
    if snr_db is None:
        return "clean"
    s = float(snr_db)
    return f"snr{int(s):02d}" if s.is_integer() else "snr" + f"{s:g}".replace(".", "p")


def snr_label(snr_db) -> str:
    return "sem ruído" if snr_db is None else f"{snr_db:g} dB"


def condition_configs(cfg: dict) -> dict:
    """Uma configuração por condição de ruído: {rótulo: cfg}. É a ÚNICA porta de entrada do pipeline.

    Cada condição ganha pastas próprias (data/processed/<variante>/<tag>, results/<variante>/<tag>) e
    cfg['noise'] = {'snr_db': nível, 'seed': semente}. Para incluir o dado sem ruído basta `noise.include_clean: true`
    (ou colocar `null` em levels_db): nenhum outro ponto do código muda.
    """
    nz = cfg.get("noise", {}) or {}
    levels = list(nz.get("levels_db", []))
    if nz.get("include_clean", False) and None not in levels:
        levels = [None] + levels
    if not levels:
        levels = [None]
    variant = cfg["data"]["variant"]
    out = {}
    for snr in levels:
        c = copy.deepcopy(cfg)
        c["noise"] = {"snr_db": snr, "seed": int(nz.get("seed", 123)),
                      # opções da v4 (tipo/banda/correlação espacial/ruído por semente) só são copiadas se definidas
                      **{k: copy.deepcopy(nz[k]) for k in ("type", "band_hz", "spatial_sigma", "vary_with_seed") if k in nz}}
        tag = snr_tag(snr)
        c["_condition"] = {"tag": tag, "label": snr_label(snr), "snr_db": snr, "variant": variant}
        for key in ("processed_dir", "results_dir"):
            c["paths"][key] = str(Path(cfg["paths"][key]) / variant / tag)
        out[snr_label(snr)] = c
    return out


def noise_varies_with_seed(cfg: dict) -> bool:
    """True se cada semente usa uma realização própria de ruído (v4). Sem ruído (condição limpa) => False."""
    nz = cfg.get("noise") or {}
    return bool(nz.get("vary_with_seed", False)) and nz.get("snr_db", 0) is not None


def stable_hash(obj, n: int = 8) -> str:
    """Hash curto e estável de um objeto serializável em JSON."""
    payload = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:n]


def clean_config(cfg: dict) -> dict:
    """Cópia da configuração sem chaves internas (prefixo '_'), para registrar nos resultados."""
    return {k: v for k, v in cfg.items() if not k.startswith("_")}
