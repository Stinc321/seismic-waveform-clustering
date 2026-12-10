"""Escalonamento (sem normalizar traços) e amostragem dos traços usados nos experimentos."""
from __future__ import annotations

import hashlib
import json

import numpy as np


def apply_scaling(X: np.ndarray, mode: str = "none") -> tuple[np.ndarray, dict]:
    """Escalonamento GLOBAL. Nunca é feito por traço nem por amostra (feature).

    none          : mantém as amplitudes originais.
    global_scalar : divide todo o dado por um único escalar (desvio-padrão global). Preserva a forma de
                    onda e as razões de amplitude entre traços; só muda a unidade (importa para
                    parâmetros com escala absoluta). Não usa rótulos.
    """
    if mode == "none":
        return X, {"mode": "none"}
    if mode == "global_scalar":
        s = float(X.std())
        return (X / s).astype(X.dtype, copy=False), {"mode": mode, "scalar": s}
    raise ValueError(f"scaling desconhecido: {mode!r} (use 'none' ou 'global_scalar')")


def add_noise(X: np.ndarray, snr_db: float | None, seed: int = 123) -> tuple[np.ndarray, dict]:
    """Adiciona ruído gaussiano branco com SNR global alvo (em dB): SNR = 10 log10(P_sinal / P_ruído).

    P_sinal = potência média global (média de x²) do dado fornecido, que é tratado como "sinal limpo".
    O mesmo sigma vale para todos os traços (a razão de amplitudes entre traços é preservada em média).
    snr_db=None -> sem ruído. Gerador com semente fixa: a MESMA realização de ruído vale para todos os métodos.
    Não usa rótulos.
    """
    if snr_db is None:
        return X, {}
    p_sig = float(np.mean(X.astype(np.float64) ** 2))
    sigma = float(np.sqrt(p_sig / 10.0 ** (float(snr_db) / 10.0)))
    noise = np.random.default_rng(seed).standard_normal(X.shape, dtype=np.float32) * np.float32(sigma)
    Xn = (X + noise).astype(np.float32)
    measured = 10.0 * np.log10(p_sig / float(np.mean(noise.astype(np.float64) ** 2)))
    return Xn, {"snr_db": float(snr_db), "noise_seed": int(seed), "noise_sigma": sigma,
                "signal_power": p_sig, "measured_snr_db": float(measured)}


def _balanced_allocation(counts: np.ndarray, n: int) -> np.ndarray:
    """Divide n amostras igualmente entre classes, respeitando o máximo disponível em cada uma."""
    alloc = np.zeros(len(counts), dtype=int)
    active = counts > 0
    remaining = min(n, int(counts.sum()))
    while remaining > 0 and active.any():
        share = max(1, remaining // int(active.sum()))
        for i in np.where(active)[0]:
            take = int(min(share, remaining, counts[i] - alloc[i]))
            alloc[i] += take
            remaining -= take
            if alloc[i] >= counts[i]:
                active[i] = False
            if remaining == 0:
                break
    return alloc


def sample_indices(y: np.ndarray, n, scheme: str = "uniform", seed: int = 0) -> np.ndarray:
    """Índices (ordenados) do subconjunto usado nos experimentos.

    n="all" : usa todos os traços (padrão do projeto).
    uniform  : sorteio aleatório simples; NÃO usa rótulos; preserva a distribuição natural das classes.
    balanced : usa os rótulos APENAS para decidir quantos pontos sortear por classe (iguala as classes
               até o limite disponível). Altera a prevalência das classes; deve ser documentado.
    """
    rng = np.random.default_rng(seed)
    N = len(y)
    if n is None or (isinstance(n, str) and n.lower() == "all") or int(n) >= N:
        return np.arange(N)                      # TODOS os traços (mapas completos; nada é sorteado)
    n = int(n)
    if scheme == "uniform":
        return np.sort(rng.choice(N, size=n, replace=False))
    if scheme == "balanced":
        classes, counts = np.unique(y, return_counts=True)
        alloc = _balanced_allocation(counts, n)
        parts = []
        for c, a in zip(classes, alloc):
            members = np.flatnonzero(y == c)
            parts.append(rng.choice(members, size=a, replace=False))
        return np.sort(np.concatenate(parts))
    raise ValueError(f"scheme desconhecido: {scheme!r} (use 'uniform' ou 'balanced')")


def data_tag(idx: np.ndarray, preprocessing_cfg: dict) -> str:
    """Identificador curto do conjunto de dados (índices + escalonamento).

    Entra nas chaves de cache e de execução: mudar a amostra ou o escalonamento invalida o cache.
    """
    h = hashlib.sha1()
    h.update(np.asarray(idx, dtype=np.int64).tobytes())
    h.update(json.dumps(preprocessing_cfg, sort_keys=True).encode("utf-8"))
    return h.hexdigest()[:8]
