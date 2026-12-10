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


NOISE_KINDS = ("white", "bandlimited")


def _band_mask(nt: int, dt_ms: float, band_hz) -> np.ndarray:
    """Filtro trapezoidal (Ormsby) no domínio da frequência: band_hz = [f1, f2, f3, f4] em Hz.

    Ganho 0 abaixo de f1 e acima de f4, 1 entre f2 e f3, rampas de cosseno entre f1-f2 e f3-f4.
    """
    f1, f2, f3, f4 = (float(v) for v in band_hz)
    if not (0 <= f1 <= f2 < f3 <= f4):
        raise ValueError(f"band_hz deve ser [f1 <= f2 < f3 <= f4], recebido {band_hz}")
    f = np.fft.rfftfreq(nt, d=dt_ms / 1000.0)
    g = np.zeros_like(f)
    g[(f >= f2) & (f <= f3)] = 1.0
    if f2 > f1:
        r = (f > f1) & (f < f2)
        g[r] = 0.5 - 0.5 * np.cos(np.pi * (f[r] - f1) / (f2 - f1))
    if f4 > f3:
        r = (f > f3) & (f < f4)
        g[r] = 0.5 + 0.5 * np.cos(np.pi * (f[r] - f3) / (f4 - f3))
    if not g.any():
        raise ValueError(f"A banda {band_hz} Hz não contém nenhuma frequência da janela (nt={nt}, dt={dt_ms} ms).")
    return g


def make_noise(shape: tuple[int, int], sigma: float, seed: int, kind: str = "white", band_hz=None,
               dt_ms: float = 4.0, spatial_sigma: float = 0.0, grid_shape: tuple[int, int] | None = None) -> np.ndarray:
    """Uma realização de ruído gaussiano (N, nt) com desvio-padrão global `sigma`. Não usa rótulos.

    kind="white"        : branco (independente entre amostras e traços). Sem correlação espacial, é idêntico à v3.
    kind="bandlimited"  : filtrado na banda `band_hz` = [f1, f2, f3, f4] Hz (só as frequências do sinal sísmico).
    spatial_sigma > 0   : correlação lateral (filtro gaussiano em y e x, em nº de traços); exige grid_shape = (ny, nx),
                          com as linhas de X em ordem C (como em io.traces_to_matrix).
    Com filtragem (banda ou espacial), o ruído é renormalizado para que a potência global seja exatamente sigma².
    """
    if kind not in NOISE_KINDS:
        raise ValueError(f"noise.type desconhecido: {kind!r} (use {NOISE_KINDS})")
    n, nt = shape
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((n, nt), dtype=np.float32)
    filtered = False
    if kind == "bandlimited":
        if band_hz is None:
            raise ValueError("noise.type = bandlimited exige noise.band_hz = [f1, f2, f3, f4]")
        g = _band_mask(nt, dt_ms, band_hz)
        noise = np.fft.irfft(np.fft.rfft(noise, axis=1) * g, n=nt, axis=1).astype(np.float32)
        filtered = True
    if spatial_sigma and float(spatial_sigma) > 0:
        if grid_shape is None or grid_shape[0] * grid_shape[1] != n:
            raise ValueError("Correlação espacial exige grid_shape = (ny, nx) com ny * nx = nº de traços (amostragem 'all').")
        from scipy.ndimage import gaussian_filter

        s = float(spatial_sigma)
        noise = gaussian_filter(noise.reshape(grid_shape[0], grid_shape[1], nt), sigma=(s, s, 0), mode="reflect")
        noise = noise.reshape(n, nt).astype(np.float32)
        filtered = True
    if filtered:
        noise /= np.float32(np.sqrt(np.mean(noise.astype(np.float64) ** 2)))
    return noise * np.float32(sigma)


def noise_options(nz: dict) -> dict:
    """Opções de ruído além de snr_db/seed, com os padrões da v3 (ruído branco, mesma realização para todas as sementes)."""
    nz = nz or {}
    return {
        "kind": nz.get("type", "white"),
        "band_hz": nz.get("band_hz"),
        "spatial_sigma": float(nz.get("spatial_sigma", 0.0) or 0.0),
        "vary_with_seed": bool(nz.get("vary_with_seed", False)),
    }


def noise_seed_for(base_seed: int, run_seed: int | None, vary_with_seed: bool) -> int:
    """Semente do ruído de uma execução: fixa (v3) ou base + semente da execução (v4: uma realização por semente).

    A semente 0 sempre usa a realização base, idêntica à da v3.
    """
    return int(base_seed) + (int(run_seed) if vary_with_seed and run_seed is not None else 0)


def add_noise(X: np.ndarray, snr_db: float | None, seed: int = 123, kind: str = "white", band_hz=None,
              dt_ms: float = 4.0, spatial_sigma: float = 0.0, grid_shape: tuple[int, int] | None = None,
              signal_power: float | None = None) -> tuple[np.ndarray, dict]:
    """Adiciona ruído gaussiano com SNR global alvo (em dB): SNR = 10 log10(P_sinal / P_ruído).

    P_sinal = potência média global (média de x²) do dado fornecido, que é tratado como "sinal limpo"
    (ou `signal_power`, se dado). O mesmo sigma vale para todos os traços (a razão de amplitudes entre traços é
    preservada em média). snr_db=None -> sem ruído. Gerador com semente fixa: a mesma semente dá a mesma realização.
    Tipo de ruído, banda e correlação espacial: ver make_noise. Não usa rótulos.
    """
    if snr_db is None:
        return X, {}
    p_sig = float(np.mean(X.astype(np.float64) ** 2)) if signal_power is None else float(signal_power)
    sigma = float(np.sqrt(p_sig / 10.0 ** (float(snr_db) / 10.0)))
    noise = make_noise(X.shape, sigma, seed, kind, band_hz, dt_ms, spatial_sigma, grid_shape)
    Xn = (X + noise).astype(np.float32)
    measured = 10.0 * np.log10(p_sig / float(np.mean(noise.astype(np.float64) ** 2)))
    info = {"snr_db": float(snr_db), "noise_seed": int(seed), "noise_sigma": sigma,
            "signal_power": p_sig, "measured_snr_db": float(measured)}
    # chaves extras só quando diferentes do padrão da v3: o data_tag (e o cache) da v3 continua o mesmo
    if kind != "white":
        info.update({"noise_type": kind, "band_hz": [float(v) for v in band_hz], "dt_ms": float(dt_ms)})
    if spatial_sigma and float(spatial_sigma) > 0:
        info["spatial_sigma"] = float(spatial_sigma)
    return Xn, info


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
