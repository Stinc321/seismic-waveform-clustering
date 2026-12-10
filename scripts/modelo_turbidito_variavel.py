"""Modelo turbiditico sintetico simplificado sob uma superficie plana.

Convencao: TWT cresce para baixo. A camada superior ocupa TWT < horizonte;
todos os elementos arquiteturais ocupam TWT >= horizonte. O horizonte
marcado coincide exatamente com a superficie plana, sem picking automatico.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from scipy.ndimage import convolve1d, distance_transform_edt, gaussian_filter, map_coordinates
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
from scipy.special import expit


(
    CAMADA_SUPERIOR, FOLHELHO, CANAL, LEVEE, ACRECAO,
    LOBO, OXBOW, CREVASSE, SUPERFICIE_DESCOLAMENTO, MTC,
) = range(10)

NOMES = {
    CAMADA_SUPERIOR: "Camada superior",
    FOLHELHO: "Folhelho inferior",
    CANAL: "Canal",
    LEVEE: "Levee",
    ACRECAO: "Acreção lateral",
    LOBO: "Lobo terminal",
    OXBOW: "Oxbow abandonado",
    CREVASSE: "Crevasse splay",
    SUPERFICIE_DESCOLAMENTO: "Superfície de Descolamento",
    MTC: "MTD",
}

CORES = [
    "#d9d9d9", "#60758a", "#ed7625", "#d6c27f",
    "#ffd43b", "#85b96f", "#74a9b8", "#df8377",
    "#28b779", "#c92d2d",
]

# Valores ilustrativos: Vp [m/s] e densidade [kg/m3].
ROCHAS = {
    CAMADA_SUPERIOR: (2800.0, 2380.0),
    FOLHELHO: (3100.0, 2480.0),
    CANAL: (2500.0, 2120.0),
    LEVEE: (2950.0, 2340.0),
    ACRECAO: (2800.0, 2280.0),
    LOBO: (2600.0, 2200.0),
    OXBOW: (3000.0, 2400.0),
    CREVASSE: (2700.0, 2240.0),
    SUPERFICIE_DESCOLAMENTO: (3400.0, 2520.0),
    MTC: (3300.0, 2480.0),
}


def criar_grade(nx=161, ny=201, lx_km=8.0, ly_km=10.0):
    """Cria uma grade XY regular."""
    if nx < 61 or ny < 61:
        raise ValueError("Use nx e ny >= 61.")
    x = np.linspace(0.0, lx_km, nx, dtype=np.float32)
    y = np.linspace(0.0, ly_km, ny, dtype=np.float32)
    X, Y = np.meshgrid(x, y)
    return x, y, X, Y


def eixo_canal(y):
    """Eixo sinuoso simplificado do canal, em km."""
    y = np.asarray(y, dtype=float)
    u = (y - 0.45) / 6.8
    return 4.0 + 0.72 * np.sin(3.15 * np.pi * u - 0.35)


def distancia_a_eixo(X, Y, x_eixo, y_eixo):
    """Distancia euclidiana ao eixo amostrado e indice do ponto mais proximo."""
    arvore = cKDTree(np.column_stack([x_eixo, y_eixo]))
    distancia, indice = arvore.query(
        np.column_stack([X.ravel(), Y.ravel()]), workers=-1
    )
    return distancia.reshape(X.shape), indice.reshape(X.shape)


def distancia_a_polilinha(X, Y, pontos):
    """Distancia aproximada a uma polilinha densamente interpolada."""
    pontos = np.asarray(pontos, dtype=float)
    comprimentos = np.linalg.norm(np.diff(pontos, axis=0), axis=1)
    acumulado = np.concatenate(([0.0], np.cumsum(comprimentos)))
    amostras = np.linspace(0.0, acumulado[-1], max(100, int(acumulado[-1] / 0.01)))
    xx = np.interp(amostras, acumulado, pontos[:, 0])
    yy = np.interp(amostras, acumulado, pontos[:, 1])
    return distancia_a_eixo(X, Y, xx, yy)[0]


def criar_elementos(X, Y):
    """Cria canal, levees, acrecao, oxbow, crevasse e lobo em planta."""
    yc = np.linspace(0.45, 7.20, 700)
    xc = eixo_canal(yc)
    distancia, indice = distancia_a_eixo(X, Y, xc, yc)

    derivada = np.gradient(xc, yc)
    norma = np.sqrt(1.0 + derivada**2)
    tx = derivada[indice] / norma[indice]
    ty = 1.0 / norma[indice]
    lado = np.sign(tx * (Y - yc[indice]) - ty * (X - xc[indice]))
    s_eixo = np.r_[0.0, np.cumsum(np.hypot(np.diff(xc), np.diff(yc)))]
    s_canal = (s_eixo[indice] + tx * (X - xc[indice]) + ty * (Y - yc[indice]))
    n_canal = ty * (X - xc[indice]) - tx * (Y - yc[indice])
    curvatura = np.gradient(derivada, yc) / (1.0 + derivada**2) ** 1.5
    curvatura = gaussian_filter(curvatura, sigma=14.0, mode="nearest")
    lado_interno = -np.sign(curvatura[indice])

    meia_largura = 0.27 + 0.025 * np.clip(Y / 7.2, 0.0, 1.0)
    trecho = (Y >= 0.50) & (Y <= 7.20)
    canal = trecho & (distancia <= meia_largura)
    levee = trecho & (distancia > meia_largura) & (distancia <= meia_largura + 0.38)
    acrecao = (
        trecho
        & (Y >= 0.85)
        & (Y <= 6.65)
        & (distancia > meia_largura + 0.015)
        & (distancia <= meia_largura + 0.43)
        & (lado * lado_interno > 0)
        & (np.abs(curvatura[indice]) > 0.08)
    )

    # Oxbow em ferradura, isolado do canal e posicionado no lado esquerdo.
    centro_oxbow_x, centro_oxbow_y = 1.62, 3.38
    angulo = np.linspace(-0.22 * np.pi, 1.30 * np.pi, 320)
    pontos_oxbow = np.column_stack(
        [centro_oxbow_x - 0.78 * np.sin(angulo), centro_oxbow_y + 0.72 * np.cos(angulo)]
    )
    distancia_oxbow = distancia_a_polilinha(X, Y, pontos_oxbow)
    _, indice_oxbow = distancia_a_eixo(X, Y, pontos_oxbow[:, 0], pontos_oxbow[:, 1])
    arco_oxbow = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pontos_oxbow, axis=0), axis=1))]
    tangente_oxbow = np.gradient(pontos_oxbow, axis=0)
    tangente_oxbow /= np.linalg.norm(tangente_oxbow, axis=1)[:, None]
    txo, tyo = tangente_oxbow[indice_oxbow, 0], tangente_oxbow[indice_oxbow, 1]
    dxo = X - pontos_oxbow[indice_oxbow, 0]
    dyo = Y - pontos_oxbow[indice_oxbow, 1]
    s_oxbow = arco_oxbow[indice_oxbow] + txo * dxo + tyo * dyo
    n_oxbow = tyo * dxo - txo * dyo
    oxbow = (
        (distancia_oxbow <= 0.12)
        & (X <= 2.55)
        & (Y >= 2.35)
        & (Y <= 4.25)
        & ~canal
    )

    # Rompimento do levee para a direita e deposito terminal em leque.
    y_brecha = 4.85
    x_brecha = float(eixo_canal(np.array([y_brecha]))[0])
    eixo_brecha = np.array(
        [
            [x_brecha + 0.04, y_brecha],
            [x_brecha + 0.38, y_brecha + 0.07],
            [x_brecha + 0.80, y_brecha + 0.22],
            [x_brecha + 1.22, y_brecha + 0.47],
            [x_brecha + 1.52, y_brecha + 0.68],
        ]
    )
    distancia_brecha = distancia_a_polilinha(X, Y, eixo_brecha)
    canal_brecha = (distancia_brecha <= 0.105) & (X >= x_brecha)
    centro_crevasse_x = x_brecha + 1.58
    centro_crevasse_y = y_brecha + 0.72
    dx_crevasse = X - centro_crevasse_x
    dy_crevasse = Y - centro_crevasse_y
    leque_crevasse = (
        (dx_crevasse / 0.88) ** 2 + (dy_crevasse / 0.68) ** 2 <= 1.0
    ) & (X >= x_brecha + 0.65)
    crevasse = (canal_brecha | leque_crevasse) & ~canal

    # Contrastes adicionais no lado direito, nas posicoes do croqui indicado.
    # Blocos de mesma área em planta e com uma aresta horizontal comum.
    # Os intervalos semiabertos evitam sobreposição na fronteira Y = 2.60 km.
    superficie_descolamento = (
        (X >= 5.85) & (X <= 7.60) & (Y >= 0.75) & (Y < 2.60)
    )
    mtc = (
        (X >= 5.85) & (X <= 7.60) & (Y >= 2.60) & (Y < 4.45)
    )

    y_saida = 7.12
    x_saida = float(eixo_canal(np.array([y_saida]))[0])
    dy = Y - y_saida
    centro_x = x_saida - 0.18 * np.maximum(dy, 0.0)
    largura = 0.24 + 0.72 * np.maximum(dy, 0.0)
    lobo = (
        (dy >= 0.0)
        & (dy <= 2.45)
        & (np.abs(X - centro_x) <= largura)
        & (((X - centro_x) / (largura + 1e-9)) ** 2 + (dy / 2.5) ** 2 <= 1.05)
    )

    return {
        "canal": canal,
        "levee": levee,
        "acrecao": acrecao,
        "oxbow": oxbow,
        "crevasse": crevasse,
        "superficie_descolamento": superficie_descolamento,
        "mtc": mtc,
        "lobo": lobo,
        "distancia_canal": distancia,
        "s_canal": s_canal,
        "n_canal": n_canal,
        "s_oxbow": s_oxbow,
        "n_oxbow": n_oxbow,
        "distancia_oxbow": distancia_oxbow,
        "raio_oxbow": np.hypot(X - centro_oxbow_x, Y - centro_oxbow_y),
        "meia_largura": meia_largura,
        "x_canal": xc,
        "y_canal": yc,
        "x_saida": x_saida,
        "y_saida": y_saida,
        "x_brecha": x_brecha,
        "y_brecha": y_brecha,
    }


def criar_mapa_facies(X, elementos):
    """Mapa de labels imediatamente abaixo da superficie plana."""
    facies = np.full(X.shape, FOLHELHO, dtype=np.uint8)
    for nome, codigo in [
        ("superficie_descolamento", SUPERFICIE_DESCOLAMENTO),
        ("mtc", MTC),
        ("lobo", LOBO),
        ("levee", LEVEE),
        ("acrecao", ACRECAO),
        ("oxbow", OXBOW),
        ("crevasse", CREVASSE),
        ("canal", CANAL),
    ]:
        facies[elementos[nome]] = codigo
    return facies


# Faixas reforcadas para aumentar os contrastes de espessura em todos os corpos.
# A minima do lobo permanece em 10 ms para preservar a polaridade negativa
# a 25 Hz, inclusive com a PSF padrao. A hierarquia assinada das demais facies
# e verificada no notebook para a configuracao sem PSF.
LIMITES_ESPESSURA_MS = {
    CANAL: (26.0, 34.0),
    LEVEE: (8.5, 14.0),
    ACRECAO: (10.5, 17.5),
    MTC: (22.0, 41.0),
    OXBOW: (10.0, 16.0),
    CREVASSE: (10.5, 17.5),
    LOBO: (10.0, 22.0),
    SUPERFICIE_DESCOLAMENTO: (11.0, 15.0),
}
FRACOES_MINIMAS_ESPESSURA = {
    codigo: minima / maxima
    for codigo, (minima, maxima) in LIMITES_ESPESSURA_MS.items()
}


# Campos de perturbacao do crevasse e lobo: escalas em km e angulo de +X para +Y.
ANISOTROPIA_BASES = {
    CREVASSE: (0.30, 0.10, 35.0),
    LOBO: (0.45, 0.14, 70.0),
}

VARIACAO_DIRECIONAL_BASES = {
    "peso_campo_principal": 0.50,
    "peso_campo_cruzado": 0.50,
    "afinamento_transversal_lobo": 0.55,
    "afinamento_transversal_crevasse": 0.55,
    "referencial_canal_levee_acrecao": "arco_e_normal_local_do_canal",
    "referencial_oxbow": "arco_e_normal_local_do_oxbow",
    "tendencia_mtd": "gaussianas_aleatorias_positivas_e_negativas",
    "tendencia_canal_acrecao_levee_oxbow": "afinamento_direcional_com_irregularidades_subordinadas",
    "tendencia_crevasse": "afinamento_distal_e_lateral",
    "contraste_superficies_aleatorias": 2.0,
    "proporcao_direcoes_gaussianas": (0.5, 0.5),
    "peso_irregularidade_afinamento_direcional": 0.12,
    "afinamento_canal_acrecao_levee": "da_borda_interna_para_a_externa",
    "afinamento_oxbow": "radial_do_centro_da_ferradura_para_fora",
    "centro_radial_oxbow_km": (1.62, 3.38),
}

ELEMENTOS_AFINAMENTO_DIRECIONAL = (CANAL, ACRECAO, LEVEE, OXBOW)


# Centros, sinais, amplitudes e orientacoes sorteados, sem arranjo predefinido.
SUPERFICIE_ALEATORIA_MTD = {
    "numero_gaussianas": 48,
    "sigma_maior_km": (0.08, 0.20),
    "razao_menor_maior": (0.55, 0.90),
    "peso_absoluto": (0.5, 1.5),
    "intensidade_referencia": 0.40,
}

SUPERFICIES_ALEATORIAS = {
    MTC: SUPERFICIE_ALEATORIA_MTD,
    CANAL: {"numero_gaussianas": 180, "sigma_maior_km": (0.18, 0.40),
            "razao_menor_maior": (0.25, 0.55), "peso_absoluto": (0.5, 1.5),
            "intensidade_referencia": 0.40},
    ACRECAO: {"numero_gaussianas": 120, "sigma_maior_km": (0.15, 0.32),
              "razao_menor_maior": (0.25, 0.55), "peso_absoluto": (0.5, 1.5),
              "intensidade_referencia": 0.40},
    LEVEE: {"numero_gaussianas": 180, "sigma_maior_km": (0.18, 0.40),
            "razao_menor_maior": (0.25, 0.55), "peso_absoluto": (0.5, 1.5),
            "intensidade_referencia": 0.40},
    OXBOW: {"numero_gaussianas": 80, "sigma_maior_km": (0.12, 0.28),
            "razao_menor_maior": (0.25, 0.55), "peso_absoluto": (0.5, 1.5),
            "intensidade_referencia": 0.40},
    SUPERFICIE_DESCOLAMENTO: {
        "numero_gaussianas": 60, "sigma_maior_km": (0.12, 0.30),
        "razao_menor_maior": (0.40, 0.85), "peso_absoluto": (0.5, 1.5),
        "intensidade_referencia": 0.40,
    },
}


def realcar_oscilacao_superficie(normalizado):
    """Amplia os contrastes locais suavemente, preservando exatamente 0 e 1."""
    contraste = VARIACAO_DIRECIONAL_BASES["contraste_superficies_aleatorias"]
    return np.clip(
        0.5 + 0.5 * np.tanh(contraste * (normalizado - 0.5)) / np.tanh(contraste / 2),
        0.0, 1.0,
    )


def coordenadas_superficie_aleatoria(X, Y, elementos, codigo):
    """Mantem as gaussianas conectadas ao eixo dos corpos sinuosos."""
    if codigo in (CANAL, ACRECAO, LEVEE):
        return elementos["s_canal"], elementos["n_canal"]
    if codigo == OXBOW:
        return elementos["s_oxbow"], elementos["n_oxbow"]
    return X, Y


def gerar_gaussianas_superficie(X, Y, elementos, mascara, codigo, semente=42):
    """Centros sorteados dentro do corpo e componentes de sinais opostos."""
    if codigo == MTC:
        return gerar_gaussianas_mtd(semente)
    c1, c2 = coordenadas_superficie_aleatoria(X, Y, elementos, codigo)
    rng = np.random.default_rng(np.random.SeedSequence([semente, codigo, 2]))
    config = SUPERFICIES_ALEATORIAS[codigo]
    n = config["numero_gaussianas"]
    sinais = np.where(np.arange(n) < n // 2, -1.0, 1.0)
    rng.shuffle(sinais)
    pesos = sinais * rng.uniform(*config["peso_absoluto"], n)
    indices = rng.integers(0, np.count_nonzero(mascara), n)
    centros1, centros2 = c1[mascara][indices], c2[mascara][indices]
    maior = rng.uniform(*config["sigma_maior_km"], n)
    menor = maior * rng.uniform(*config["razao_menor_maior"], n)
    # Duas familias aproximadamente ortogonais, orientadas no referencial local.
    angulo = rng.uniform(-25.0, 25.0, n) + rng.choice(
        [0.0, 90.0], n, p=VARIACAO_DIRECIONAL_BASES["proporcao_direcoes_gaussianas"]
    )
    return np.column_stack([pesos, centros1, centros2, maior, menor, angulo])


def espessura_superficie_aleatoria(X, Y, elementos, mascara, codigo,
                                  intensidade=0.40, semente=42):
    """Picos e vales suaves, sem posicoes fixas nem afinamento simetrico imposto."""
    if codigo == MTC:
        return espessura_mtd_gaussianas(X, Y, mascara, intensidade, semente)
    c1, c2 = coordenadas_superficie_aleatoria(X, Y, elementos, codigo)
    valores = np.zeros(np.count_nonzero(mascara), dtype=float)
    for peso, centro1, centro2, maior, menor, angulo in gerar_gaussianas_superficie(
        X, Y, elementos, mascara, codigo, semente
    ):
        a = np.deg2rad(angulo)
        p, q = c1[mascara] - centro1, c2[mascara] - centro2
        u, v = np.cos(a) * p + np.sin(a) * q, -np.sin(a) * p + np.cos(a) * q
        valores += peso * np.exp(-0.5 * ((u / maior)**2 + (v / menor)**2))
    normalizado = (valores - valores.min()) / max(float(np.ptp(valores)), 1e-12)
    normalizado = realcar_oscilacao_superficie(normalizado)
    minima, maxima = LIMITES_ESPESSURA_MS[codigo]
    config = SUPERFICIES_ALEATORIAS[codigo]
    ganho = np.clip(intensidade / config["intensidade_referencia"], 0.0, 1.0)
    return (minima + maxima) / 2.0 + ganho * (maxima - minima) * (normalizado - 0.5)


def gerar_gaussianas_mtd(semente=42):
    """Sorteia peso assinado, centro XY, sigmas e orientacao de cada componente."""
    rng = np.random.default_rng(np.random.SeedSequence([semente, MTC, 2]))
    config = SUPERFICIE_ALEATORIA_MTD
    n = config["numero_gaussianas"]
    sinais = np.where(np.arange(n) < n // 2, -1.0, 1.0)
    rng.shuffle(sinais)
    pesos = sinais * rng.uniform(*config["peso_absoluto"], n)
    centro_x = rng.uniform(5.85, 7.60, n)
    centro_y = rng.uniform(2.60, 4.45, n)
    maior = rng.uniform(*config["sigma_maior_km"], n)
    menor = maior * rng.uniform(*config["razao_menor_maior"], n)
    angulo = rng.uniform(0.0, 180.0, n)
    return np.column_stack([pesos, centro_x, centro_y, maior, menor, angulo])


def espessura_mtd_gaussianas(X, Y, mascara, intensidade=0.40, semente=42):
    """MTD espesso com diversos vales e picos suaves em posicoes aleatorias."""
    mistura = np.zeros(X.shape, dtype=float)
    for peso, centro_x, centro_y, maior, menor, angulo in gerar_gaussianas_mtd(semente):
        a = np.deg2rad(angulo)
        xx, yy = X - centro_x, Y - centro_y
        u = np.cos(a) * xx + np.sin(a) * yy
        v = -np.sin(a) * xx + np.cos(a) * yy
        mistura += peso * np.exp(-0.5 * ((u / maior)**2 + (v / menor)**2))
    valores = mistura[mascara]
    normalizado = (valores - valores.min()) / max(float(np.ptp(valores)), 1e-12)
    normalizado = realcar_oscilacao_superficie(normalizado)
    minima, maxima = LIMITES_ESPESSURA_MS[MTC]
    ganho = np.clip(intensidade / SUPERFICIE_ALEATORIA_MTD["intensidade_referencia"], 0.0, 1.0)
    return (minima + maxima) / 2.0 + ganho * (maxima - minima) * (normalizado - 0.5)


def campo_anisotropico(X, Y, mascara, sigma_maior_km, sigma_menor_km,
                       angulo_graus, semente):
    """Campo aleatorio suave, orientado e limitado a [-1, 1].

    Filtra ruido branco com uma gaussiana eliptica no dominio de Fourier.
    O campo e gerado com margem e recortado para evitar emendas periodicas
    nas bordas da grade. As escalas sao dadas em km, nao em numero de pixels.
    """
    dx = float(np.mean(np.diff(X[0].astype(float))))
    dy = float(np.mean(np.diff(Y[:, 0].astype(float))))
    margem_x = int(np.ceil(4.0 * sigma_maior_km / dx))
    margem_y = int(np.ceil(4.0 * sigma_maior_km / dy))
    ny, nx = X.shape
    forma = (ny + 2 * margem_y, nx + 2 * margem_x)
    rng = np.random.default_rng(semente)
    ruido = rng.standard_normal(forma)
    fx = np.fft.rfftfreq(forma[1], d=dx)[None, :]
    fy = np.fft.fftfreq(forma[0], d=dy)[:, None]
    angulo = np.deg2rad(angulo_graus)
    f_maior = np.cos(angulo) * fx + np.sin(angulo) * fy
    f_menor = -np.sin(angulo) * fx + np.cos(angulo) * fy
    filtro = np.exp(-2.0 * np.pi**2 * (
        (sigma_maior_km * f_maior)**2 + (sigma_menor_km * f_menor)**2
    ))
    campo = np.fft.irfft2(np.fft.rfft2(ruido) * filtro, s=forma)
    campo = campo[margem_y:margem_y+ny, margem_x:margem_x+nx]
    centro = float(np.mean(campo[mascara]))
    escala = max(float(np.std(campo[mascara])), 1e-12)
    return np.tanh((campo - centro) / (1.5 * escala))


def campo_curvilineo(s, n, mascara, passo_km, sigma_s_km, sigma_n_km, semente):
    """Campo correlacionado no arco s e na normal n do canal sinuoso."""
    origem_s = float(np.min(s[mascara])) - 4 * sigma_s_km
    origem_n = float(np.min(n[mascara])) - 4 * sigma_n_km
    ns = int(np.ceil((np.ptp(s[mascara]) + 8 * sigma_s_km) / passo_km)) + 1
    nn = int(np.ceil((np.ptp(n[mascara]) + 8 * sigma_n_km) / passo_km)) + 1
    rng = np.random.default_rng(semente)
    campo = gaussian_filter(
        rng.standard_normal((ns, nn)),
        sigma=(sigma_s_km / passo_km, sigma_n_km / passo_km), mode="reflect",
    )
    valores = map_coordinates(
        campo, [(s[mascara] - origem_s) / passo_km,
                (n[mascara] - origem_n) / passo_km], order=3, mode="nearest",
    )
    return np.tanh((valores - valores.mean()) / max(1.5 * valores.std(), 1e-12))


def criar_espessuras(X, Y, elementos, facies,
                     intensidade_heterogeneidade=0.40, semente_heterogeneidade=42):
    """Constroi oito bases variaveis suaves, movendo somente suas bases.

    Limites definidos em LIMITES_ESPESSURA_MS. A 25 Hz, o lobo preserva
    a polaridade negativa, com maior variacao que a calibracao inicial.
    A interpolacao quintica smootherstep tem derivadas primeira e segunda
    nulas nos extremos, suavizando a curvatura das bases.
    O topo continua no horizonte flat. Todos os corpos arquiteturais
    possuem bases variaveis, inclusive oxbow e superficie de descolamento.
    As direcoes seguem as setas do croqui (Y cresce para baixo no mapa).
    Canal, acrecao e levee afinam para fora; oxbow afina radialmente do lado
    voltado ao centro da ferradura para sua borda externa.
    MTD e descolamento preservam seus picos e vales aleatorios.
    Crevasse e lobo preservam afinamento distal/lateral com heterogeneidade.
    Intensidade zero remove a aleatoriedade, sem extrapolar os limites.
    """
    if (not np.isfinite(intensidade_heterogeneidade)
            or not 0.0 <= intensidade_heterogeneidade <= 0.75):
        raise ValueError("Intensidade da heterogeneidade deve estar entre 0 e 0.75.")
    espessura = np.zeros(X.shape, dtype=np.float32)

    def aplicar_afinamento_direcional(codigo, progresso):
        mascara = facies == codigo
        if not np.any(mascara):
            return
        p = progresso[mascara].astype(float)
        u = (p - p.min()) / max(float(np.ptp(p)), 1e-12)
        tendencia = u**3 * (10.0 + u * (-15.0 + 6.0 * u))
        minima, maxima = LIMITES_ESPESSURA_MS[codigo]
        suave = tendencia.copy()
        if intensidade_heterogeneidade > 0:
            campo = espessura_superficie_aleatoria(
                X, Y, elementos, mascara, codigo,
                intensidade_heterogeneidade, semente_heterogeneidade,
            )
            ruido = 2.0 * (campo - (minima + maxima) / 2.0) / (maxima - minima)
            peso = VARIACAO_DIRECIONAL_BASES["peso_irregularidade_afinamento_direcional"]
            suave += peso * 4.0 * tendencia * (1.0 - tendencia) * ruido
        # As perturbacoes desaparecem nas extremidades e nao dominam o afinamento.
        suave = np.clip(suave, 0.0, 1.0)
        espessura[mascara] = minima + (maxima - minima) * (1.0 - suave)

    def aplicar_afinamento(codigo, progresso, referencia=None, transversal=None):
        mascara = facies == codigo
        if not np.any(mascara):
            return
        if referencia is None or not np.any(referencia):
            referencia = mascara
        inicio = np.min(progresso[referencia])
        fim = np.max(progresso[referencia])
        u = np.clip(
            (progresso[mascara] - inicio) / max(float(fim - inicio), 1e-9),
            0.0, 1.0,
        )
        if transversal is not None:
            peso = VARIACAO_DIRECIONAL_BASES[
                "afinamento_transversal_lobo" if codigo == LOBO
                else "afinamento_transversal_crevasse"
            ]
            # Afinamento secundario nas duas laterais, sem apagar a tendencia distal.
            u = np.clip(u + peso * (1.0 - u) * transversal[mascara]**2, 0.0, 1.0)
            u = (u - u.min()) / max(float(np.ptp(u)), 1e-12)
        suave = u**3 * (10.0 + u * (-15.0 + 6.0 * u))
        suave = np.clip(suave, 0.0, 1.0)
        if intensidade_heterogeneidade > 0:
            maior, menor, angulo = ANISOTROPIA_BASES[codigo]
            sementes = [np.random.SeedSequence([semente_heterogeneidade, codigo, k])
                        for k in (0, 1)]
            principal = campo_anisotropico(
                X, Y, mascara, maior, menor, angulo, sementes[0]
            )[mascara]
            cruzado = campo_anisotropico(
                X, Y, mascara, maior, menor, angulo + 90.0, sementes[1]
            )[mascara]
            campo = (VARIACAO_DIRECIONAL_BASES["peso_campo_principal"] * principal
                     + VARIACAO_DIRECIONAL_BASES["peso_campo_cruzado"] * cruzado)
            # Perturbacao logistica forte e suave: preserva os extremos sem
            # cortar valores em patamares quando a intensidade aumenta.
            interior = (suave > 0.0) & (suave < 1.0)
            s = suave[interior].astype(float)
            suave[interior] = expit(
                np.log(s / (1.0 - s))
                + 5.0 * intensidade_heterogeneidade * campo[interior]
            )
        minima_ms, maxima_ms = LIMITES_ESPESSURA_MS[codigo]
        espessura[mascara] = minima_ms + (maxima_ms - minima_ms) * (1.0 - suave)

    distancia = elementos["distancia_canal"]
    meia_largura = elementos["meia_largura"]
    progressos_direcionais = {
        CANAL: distancia / meia_largura,
        ACRECAO: (distancia - meia_largura - 0.015) / (0.43 - 0.015),
        LEVEE: (distancia - meia_largura) / 0.38,
        # Raio a partir do centro: mais espesso no lado interno e fino no externo.
        OXBOW: elementos["raio_oxbow"],
    }
    for codigo in SUPERFICIES_ALEATORIAS:
        mascara = facies == codigo
        if np.any(mascara):
            if codigo in progressos_direcionais:
                aplicar_afinamento_direcional(codigo, progressos_direcionais[codigo])
            else:
                espessura[mascara] = espessura_superficie_aleatoria(
                    X, Y, elementos, mascara, codigo,
                    intensidade_heterogeneidade, semente_heterogeneidade,
                )

    # Crevasse: restaura o afinamento distal diagonal e para as duas laterais.
    # O conduto nao participa da normalizacao da porcao arredondada.
    mascara_crevasse = facies == CREVASSE
    porcao_arredondada = (
        ((X - (elementos["x_brecha"] + 1.58)) / 0.88) ** 2
        + ((Y - (elementos["y_brecha"] + 0.72)) / 0.68) ** 2 <= 1.0
    ) & (X >= elementos["x_brecha"] + 0.65) & mascara_crevasse
    transversal_crevasse = (
        (Y - (elementos["y_brecha"] + 0.72))
        - (X - (elementos["x_brecha"] + 1.58))
    ) / np.hypot(0.88, 0.68)
    aplicar_afinamento(
        CREVASSE, X + Y, referencia=porcao_arredondada,
        transversal=np.clip(transversal_crevasse, -1.0, 1.0),
    )

    # Lobo: da saida do canal para a extremidade distal (+Y).
    dy_lobo = np.maximum(Y - elementos["y_saida"], 0.0)
    centro_lobo = elementos["x_saida"] - 0.18 * dy_lobo
    largura_lobo = (0.24 + 0.72 * dy_lobo) * np.minimum(
        1.0, np.sqrt(np.maximum(1.05 - (dy_lobo / 2.5)**2, 0.0))
    )
    transversal_lobo = (X - centro_lobo) / np.maximum(largura_lobo, 1e-9)
    aplicar_afinamento(
        LOBO, Y - elementos["y_saida"],
        transversal=np.clip(transversal_lobo, -1.0, 1.0),
    )
    return espessura

def criar_volume(
    facies2d, espessura_ms, nt=81, dt_ms=2.0, horizonte_ms=1200.0
):
    """Cria facies e propriedades; os corpos existem apenas sob o horizonte."""
    if nt < 43 or nt % 2 != 1:
        raise ValueError("nt deve ser impar e >= 43.")
    if dt_ms <= 0:
        raise ValueError("dt_ms deve ser positivo.")

    ny, nx = facies2d.shape
    twt = horizonte_ms + (np.arange(nt) - nt // 2) * dt_ms
    T = twt[:, None, None]
    H = np.full((ny, nx), horizonte_ms, dtype=np.float32)

    facies3d = np.where(
        T < horizonte_ms,
        CAMADA_SUPERIOR,
        FOLHELHO,
    ).astype(np.uint8)
    facies3d = np.broadcast_to(facies3d, (nt, ny, nx)).copy()

    arquitetural = facies2d >= CANAL
    corpo = (
        arquitetural[None, :, :]
        & (T >= horizonte_ms)
        # Compara offsets: evita arredondar espessura ao soma-la ao horizonte.
        & ((T - horizonte_ms) <= espessura_ms[None, :, :])
    )
    facies3d = np.where(corpo, facies2d[None, :, :], facies3d).astype(np.uint8)

    vp_lut = np.array([ROCHAS[i][0] for i in range(len(ROCHAS))], dtype=np.float32)
    rho_lut = np.array([ROCHAS[i][1] for i in range(len(ROCHAS))], dtype=np.float32)
    vp = vp_lut[facies3d]
    rho = rho_lut[facies3d]
    return twt.astype(np.float32), H, facies3d, vp, rho


def calcular_impedancia(vp, rho):
    """Impedancia acustica em MRayl."""
    return (np.asarray(vp) * np.asarray(rho) / 1e6).astype(np.float32)


def calcular_refletividade(impedancia):
    """Coeficiente de reflexao em incidencia normal."""
    z = np.asarray(impedancia, dtype=np.float32)
    refletividade = np.zeros_like(z)
    refletividade[1:] = (z[1:] - z[:-1]) / np.maximum(z[1:] + z[:-1], 1e-12)
    return refletividade


def ricker(f_hz=30.0, dt_ms=2.0, duracao_ms=96.0):
    """Wavelet Ricker impar e centrada."""
    if f_hz <= 0 or dt_ms <= 0:
        raise ValueError("f_hz e dt_ms devem ser positivos.")
    n = int(np.ceil(duracao_ms / dt_ms))
    n += 1 - n % 2
    tempo_ms = (np.arange(n) - n // 2) * dt_ms
    a = (np.pi * f_hz * tempo_ms / 1000.0) ** 2
    wavelet = (1.0 - 2.0 * a) * np.exp(-a)
    wavelet /= np.max(np.abs(wavelet))
    return tempo_ms.astype(np.float32), wavelet.astype(np.float32)


def sintetizar_sismica(refletividade, f_hz=30.0, dt_ms=2.0):
    """Convolucao temporal independente em cada traco."""
    tempo_wavelet, wavelet = ricker(f_hz, dt_ms)
    sismica = convolve1d(
        np.asarray(refletividade), wavelet, axis=0, mode="constant", cval=0.0
    )
    return sismica.astype(np.float32), tempo_wavelet, wavelet


def sintetizar_sismica_continua(
    facies2d, espessura_ms, twt_ms, horizonte_ms=1200.0, f_hz=30.0, dt_ms=2.0
):
    """Soma respostas Ricker nos tempos exatos das interfaces, sem quantizar bases.

    s(t) = R_topo * w(t - H) + R_base * w(t - H - espessura).
    O folhelho tem apenas o contato superior. As impedancias sao as de ROCHAS.
    A Ricker analitica e avaliada diretamente na grade de saida, sem truncar
    suas caudas. A wavelet retornada conserva a janela de referencia de 96 ms.
    A refletividade calculada a partir dos voxels nao alimenta esta sintese.
    """
    facies2d = np.asarray(facies2d)
    espessura = np.asarray(espessura_ms, dtype=np.float64)
    if espessura.shape != facies2d.shape:
        raise ValueError("Facies e espessuras devem ter a mesma forma.")
    if not np.all(np.isfinite(espessura)) or np.any(espessura < 0):
        raise ValueError("Espessuras devem ser finitas e nao negativas.")
    tempo_wavelet, wavelet = ricker(f_hz, dt_ms)
    z_lut = np.array([np.prod(ROCHAS[i]) / 1e6 for i in range(len(ROCHAS))])
    z = z_lut[facies2d]
    z_superior, z_folhelho = z_lut[CAMADA_SUPERIOR], z_lut[FOLHELHO]
    r_topo = (z - z_superior) / (z + z_superior)
    r_base = np.where(
        facies2d >= CANAL, (z_folhelho - z) / (z_folhelho + z), 0.0
    )

    def avaliar_ricker(tempo_relativo_ms):
        a = (np.pi * f_hz * tempo_relativo_ms / 1000.0) ** 2
        return (1.0 - 2.0 * a) * np.exp(-a)

    offsets = np.asarray(twt_ms, dtype=np.float64) - horizonte_ms
    sismica = np.empty((len(offsets), *facies2d.shape), dtype=np.float32)
    for it, offset in enumerate(offsets):
        sismica[it] = (
            r_topo * avaliar_ricker(offset)
            + r_base * avaliar_ricker(offset - espessura)
        )
    return sismica, tempo_wavelet, wavelet


def extrair_waveforms_horizonte(modelo, n_amostras=41):
    """Extrai janelas impares centradas exatamente na superficie plana."""
    if n_amostras < 3 or n_amostras % 2 != 1:
        raise ValueError("n_amostras deve ser impar e >= 3.")
    sismica = np.asarray(modelo["sismica"])
    centro = int(modelo["indice_horizonte"])
    raio = n_amostras // 2
    if centro - raio < 0 or centro + raio >= sismica.shape[0]:
        raise ValueError("A janela solicitada excede o volume.")
    janela = np.moveaxis(sismica[centro - raio : centro + raio + 1], 0, -1)
    offsets = (np.arange(n_amostras) - raio) * float(modelo["dt_ms"])
    return janela, offsets.astype(np.float32)


def aplicar_psf_espacial(modelo, sigma_x_km=0.08, sigma_y_km=0.08):
    """Aplica a parte espacial de uma PSF separavel Ricker x gaussiana XY.

    A Ricker temporal ja esta incluida na sintese de interfaces exatas;
    nao ha segunda convolucao temporal. Esta e uma aproximacao estacionaria
    da resolucao lateral, nao uma PSF estimada de aquisicao e migracao reais.
    A gaussiana tem soma unitaria e contorno prolongado pelo valor da borda.
    Retorna outro dicionario, sem alterar a sismica ou os labels de entrada.
    """
    if modelo.get("psf_aplicada", False):
        raise ValueError("O modelo ja possui PSF; use o modelo sem PSF como entrada.")
    sigmas = np.asarray([sigma_x_km, sigma_y_km], dtype=float)
    if not np.all(np.isfinite(sigmas)) or np.any(sigmas < 0):
        raise ValueError("Sigmas da PSF devem ser finitos e nao negativos.")
    espacamentos = []
    for nome in ("x", "y"):
        diferencas = np.diff(np.asarray(modelo[nome], dtype=float))
        if not len(diferencas) or np.any(diferencas <= 0):
            raise ValueError("A PSF exige eixos XY crescentes com pelo menos dois pontos.")
        passo = float(np.mean(diferencas))
        if not np.allclose(diferencas, passo, rtol=1e-4, atol=1e-7):
            raise ValueError("A PSF exige uma grade XY regular.")
        espacamentos.append(passo)
    dx, dy = espacamentos
    sismica = gaussian_filter(
        modelo["sismica"], sigma=(0.0, sigma_y_km / dy, sigma_x_km / dx),
        mode="nearest", truncate=4.0,
    ).astype(np.float32)
    resultado = dict(modelo)
    resultado.update(
        sismica=sismica,
        amplitude_horizonte=sismica[int(modelo["indice_horizonte"])],
        psf_aplicada=True,
        psf_tipo="gaussiana_xy_separavel",
        psf_sigma_x_km=float(sigma_x_km),
        psf_sigma_y_km=float(sigma_y_km),
    )
    return resultado


def montar_modelo(
    nx=161,
    ny=201,
    nt=81,
    dt_ms=2.0,
    f_hz=30.0,
    horizonte_ms=1200.0,
    com_psf=False,
    sigma_x_km=0.08,
    sigma_y_km=0.08,
    intensidade_heterogeneidade=0.40,
    semente_heterogeneidade=42,
):
    """Executa todo o fluxo do modelo simplificado."""
    x, y, X, Y = criar_grade(nx, ny)
    elementos = criar_elementos(X, Y)
    facies = criar_mapa_facies(X, elementos)
    espessura = criar_espessuras(
        X, Y, elementos, facies, intensidade_heterogeneidade, semente_heterogeneidade
    )
    tendencia = criar_espessuras(X, Y, elementos, facies, intensidade_heterogeneidade=0.0)
    twt, horizonte, facies3d, vp, rho = criar_volume(
        facies, espessura, nt, dt_ms, horizonte_ms
    )
    impedancia = calcular_impedancia(vp, rho)
    refletividade = calcular_refletividade(impedancia)
    # A refletividade dos voxels permanece como diagnostico do volume amostrado.
    # A sintese usa os contatos geometricos, incluindo bases entre amostras.
    sismica, tempo_wavelet, wavelet = sintetizar_sismica_continua(
        facies, espessura, twt, horizonte_ms, f_hz, dt_ms
    )
    indice_horizonte = int(np.argmin(np.abs(twt - horizonte_ms)))
    horizonte_marcado = np.full_like(horizonte, twt[indice_horizonte])
    amplitude_horizonte = sismica[indice_horizonte]
    modelo = {
        "x": x,
        "y": y,
        "X": X,
        "Y": Y,
        "twt_ms": twt,
        "horizonte_ms": horizonte,
        "horizonte_marcado_ms": horizonte_marcado,
        "indice_horizonte": indice_horizonte,
        "facies": facies,
        "labels_horizonte": facies.copy(),
        "espessura_ms": espessura,
        "espessura_tendencia_ms": tendencia,
        "heterogeneidade_intensidade": float(intensidade_heterogeneidade),
        "heterogeneidade_semente": int(semente_heterogeneidade),
        "heterogeneidade_anisotropia": {
            NOMES[codigo]: {
                "sigma_maior_km": valores[0], "sigma_menor_km": valores[1],
                "angulo_graus": valores[2],
                "referencial": "xy",
            }
            for codigo, valores in ANISOTROPIA_BASES.items()
        },
        "heterogeneidade_direcoes_cruzadas": dict(VARIACAO_DIRECIONAL_BASES),
        "mtd_mistura_gaussianas": gerar_gaussianas_mtd(semente_heterogeneidade).tolist(),
        "mtd_superficie_parametros": dict(SUPERFICIE_ALEATORIA_MTD),
        "superficies_aleatorias_parametros": {
            NOMES[c]: dict(config) for c, config in SUPERFICIES_ALEATORIAS.items()
        },
        "superficies_aleatorias_componentes": {
            NOMES[c]: gerar_gaussianas_superficie(
                X, Y, elementos, facies == c, c, semente_heterogeneidade
            ).tolist()
            for c in SUPERFICIES_ALEATORIAS if np.any(facies == c)
        },
        "facies3d": facies3d,
        "vp": vp,
        "rho": rho,
        "impedancia": impedancia,
        "refletividade": refletividade,
        "sismica": sismica,
        "amplitude_horizonte": amplitude_horizonte,
        "wavelet": wavelet,
        "tempo_wavelet_ms": tempo_wavelet,
        "elementos": elementos,
        "dt_ms": float(dt_ms),
        "f_hz": float(f_hz),
        "metodo_sintese": "interfaces_tempos_exatos",
        "psf_aplicada": False,
        "psf_tipo": "sem_psf_espacial",
        "psf_sigma_x_km": 0.0,
        "psf_sigma_y_km": 0.0,
    }
    if com_psf:
        return aplicar_psf_espacial(modelo, sigma_x_km, sigma_y_km)
    return modelo


def montar_modelos_comparativos(sigma_x_km=0.08, sigma_y_km=0.08, **parametros):
    """Gera o par sem/com PSF a partir da mesma geometria e sintese temporal."""
    parametros.pop("com_psf", None)
    sem_psf = montar_modelo(com_psf=False, **parametros)
    return {
        "sem_psf": sem_psf,
        "com_psf": aplicar_psf_espacial(sem_psf, sigma_x_km, sigma_y_km),
    }


def plotar_comparacao_psf(modelos):
    """Compara amplitudes na mesma escala e mostra o efeito espacial da PSF."""
    sem, com = modelos["sem_psf"], modelos["com_psf"]
    a, b = sem["amplitude_horizonte"], com["amplitude_horizonte"]
    limite = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))), 1e-12)
    fig, axs = plt.subplots(1, 3, figsize=(17, 6), constrained_layout=True)
    for ax, dados, titulo in zip(
        axs[:2], (a, b), ("Sem PSF espacial", "Com PSF espacial")
    ):
        im = ax.pcolormesh(sem["X"], sem["Y"], dados, shading="nearest",
                           cmap="seismic", vmin=-limite, vmax=limite)
        ax.set_title(titulo)
    fig.colorbar(im, ax=list(axs[:2]), label="Amplitude (mesma escala)")
    diferenca = b - a
    limite_diferenca = max(float(np.max(np.abs(diferenca))), 1e-12)
    im = axs[2].pcolormesh(
        sem["X"], sem["Y"], diferenca, shading="nearest", cmap="seismic",
        vmin=-limite_diferenca, vmax=limite_diferenca,
    )
    axs[2].set_title("Diferenca: com PSF - sem PSF")
    fig.colorbar(im, ax=axs[2], label="Diferenca de amplitude")
    for ax in axs:
        ax.set(xlabel="X (km)", ylabel="Y (km)", aspect="equal")
        ax.invert_yaxis()
    return fig


def plotar_heterogeneidade_bases(modelo):
    """Compara a tendencia de afinamento com a base irregular e sua perturbacao."""
    mascara = modelo["facies"] >= CANAL
    tendencia = np.ma.masked_where(~mascara, modelo["espessura_tendencia_ms"])
    espessura = np.ma.masked_where(~mascara, modelo["espessura_ms"])
    delta = espessura - tendencia
    limite = max(float(np.max(np.abs(delta))), 1e-12)
    fig, axs = plt.subplots(1, 3, figsize=(17, 6), constrained_layout=True)
    for ax, dados, titulo in zip(
        axs[:2], (tendencia, espessura), ("Tendencia geral", "Base heterogenea e anisotropica")
    ):
        im = ax.pcolormesh(modelo["X"], modelo["Y"], dados, shading="nearest",
                           cmap="YlOrBr", vmin=0, vmax=float(espessura.max()))
        ax.set_title(titulo)
    fig.colorbar(im, ax=list(axs[:2]), label="Espessura (ms TWT)")
    im = axs[2].pcolormesh(modelo["X"], modelo["Y"], delta, shading="nearest",
                           cmap="RdBu_r", vmin=-limite, vmax=limite)
    axs[2].set_title("Variacao local em torno da tendencia")
    fig.colorbar(im, ax=axs[2], label="Diferenca de espessura (ms)")
    for ax in axs:
        ax.set(xlabel="X (km)", ylabel="Y (km)", aspect="equal")
        ax.invert_yaxis()
    return fig


def plotar_bases_multidirecionais(modelo):
    """Mostra as superficies basais exatas de lobo, crevasse e MTD em 3D."""
    fig = plt.figure(figsize=(19, 6))
    fig.subplots_adjust(left=0.02, right=0.94, bottom=0.10, top=0.90, wspace=0.30)
    for i, codigo in enumerate((LOBO, CREVASSE, MTC), start=1):
        ax = fig.add_subplot(1, 3, i, projection="3d")
        mascara = modelo["facies"] == codigo
        iy, ix = np.where(mascara)
        recorte = np.s_[iy.min():iy.max()+1, ix.min():ix.max()+1]
        base = np.where(mascara[recorte], modelo["espessura_ms"][recorte], np.nan)
        lo, hi = LIMITES_ESPESSURA_MS[codigo]
        ax.plot_surface(
            modelo["X"][recorte], modelo["Y"][recorte], base,
            cmap="YlOrBr", vmin=lo, vmax=hi, rstride=1, cstride=1,
            linewidth=0, antialiased=True,
        )
        ax.set(title=NOMES[codigo] + " - base exata", xlabel="X (km)",
               ylabel="Y (km)", zlabel="ms abaixo do horizonte")
        ax.set_zlim(hi, lo)
        ax.invert_yaxis()
        ax.view_init(elev=28, azim=-55)
        ax.set_box_aspect((1, 1, 0.6))
        ax.tick_params(labelsize=8, pad=1)
        ax.zaxis.labelpad = 5
    return fig


def plotar_superficies_aleatorias(modelo, codigos=None):
    """Mapas por elemento para inspecionar picos e vales, com escalas em ms."""
    codigos = list(SUPERFICIES_ALEATORIAS if codigos is None else codigos)
    ncols = int(np.ceil(len(codigos) / 2))
    fig, axs = plt.subplots(2, ncols, figsize=(5*ncols, 10), constrained_layout=True,
                            squeeze=False)
    for ax, codigo in zip(axs.ravel(), codigos):
        mascara = modelo["facies"] == codigo
        dados = np.ma.masked_where(~mascara, modelo["espessura_ms"])
        lo, hi = LIMITES_ESPESSURA_MS[codigo]
        im = ax.pcolormesh(modelo["X"], modelo["Y"], dados, shading="nearest",
                           cmap="terrain", vmin=lo, vmax=hi)
        ax.set(title=NOMES[codigo], xlabel="X (km)", ylabel="Y (km)", aspect="equal")
        ax.set_xlim(float(modelo["X"][mascara].min()) - 0.05,
                    float(modelo["X"][mascara].max()) + 0.05)
        ax.set_ylim(float(modelo["Y"][mascara].max()) + 0.05,
                    float(modelo["Y"][mascara].min()) - 0.05)
        fig.colorbar(im, ax=ax, label="Espessura (ms)")
    for ax in axs.ravel()[len(codigos):]:
        ax.axis("off")
    return fig


def cmap_facies():
    cmap = ListedColormap(CORES)
    norm = BoundaryNorm(np.arange(-0.5, len(CORES) + 0.5), len(CORES))
    return cmap, norm


def plotar_mapa(modelo, ax=None):
    """Mapa de labels imediatamente abaixo do horizonte plano."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 7))
    cmap, norm = cmap_facies()
    ax.pcolormesh(
        modelo["X"], modelo["Y"], modelo["facies"],
        shading="nearest", cmap=cmap, norm=norm
    )
    el = modelo["elementos"]
    ax.plot(el["x_canal"], el["y_canal"], color="#6d2d16", lw=0.9)
    ax.set(
        xlabel="X (km)", ylabel="Y (km)", aspect="equal",
        title="Fácies imediatamente abaixo da superfície plana"
    )
    ax.invert_yaxis()
    ax.legend(
        handles=[Patch(facecolor=CORES[i], label=NOMES[i]) for i in range(1, len(CORES))],
        loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False
    )
    return ax


def plotar_secoes(modelo, fig=None):
    """Secoes com bases geometricas curvas e sismica na amostragem original."""
    if fig is None:
        fig, axs = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    else:
        axs = fig.subplots(2, 2)
    x, y, twt = modelo["x"], modelo["y"], modelo["twt_ms"]
    iy = int(np.argmin(np.abs(y - 3.6)))
    ix = int(np.argmin(np.abs(x - 4.0)))
    horizonte = float(modelo["horizonte_ms"][0, 0])

    def desenhar_geologia(ax, eixo, labels, espessuras):
        ax.axhspan(twt[0], horizonte, color=CORES[CAMADA_SUPERIOR])
        ax.axhspan(horizonte, twt[-1], color=CORES[FOLHELHO])
        # Cada trecho de facies e independente: nao mistura corpos vizinhos.
        limites = np.r_[0, np.flatnonzero(np.diff(labels.astype(int))) + 1, len(labels)]
        for inicio, fim in zip(limites[:-1], limites[1:]):
            codigo = int(labels[inicio])
            if codigo < CANAL:
                continue
            xx = eixo[inicio:fim]
            hh = espessuras[inicio:fim]
            if len(xx) > 1:
                # Curva continua sem exceder as espessuras amostradas.
                curva_x = np.linspace(float(xx[0]), float(xx[-1]), 8 * len(xx))
                curva_h = PchipInterpolator(xx, hh)(curva_x)
            else:
                curva_x, curva_h = xx, hh
            esquerda = float(eixo[0] if inicio == 0 else (eixo[inicio-1] + eixo[inicio]) / 2)
            direita = float(eixo[-1] if fim == len(eixo) else (eixo[fim-1] + eixo[fim]) / 2)
            base_x = np.r_[esquerda, curva_x, direita]
            base_h = np.r_[hh[0], curva_h, hh[-1]]
            ax.fill_between(
                base_x, horizonte, horizonte + base_h,
                facecolor=CORES[codigo], linewidth=0, antialiased=True,
            )
        ax.set_xlim(float(eixo[0]), float(eixo[-1]))
        ax.set_ylim(float(twt[-1]), float(twt[0]))

    entradas = [
        (axs[0, 0], x, modelo["facies"][iy, :], modelo["espessura_ms"][iy, :],
         "Secao geologica transversal - bases curvas", "X (km)"),
        (axs[1, 0], y, modelo["facies"][:, ix], modelo["espessura_ms"][:, ix],
         "Secao geologica longitudinal - bases curvas", "Y (km)"),
    ]
    for ax, eixo, labels, espessuras, titulo, xlabel in entradas:
        desenhar_geologia(ax, eixo, labels, espessuras)
        ax.set(title=titulo, xlabel=xlabel, ylabel="TWT (ms)")

    for ax, dados, eixo, titulo, xlabel in [
        (axs[0, 1], modelo["sismica"][:, iy, :], x,
         "Secao sismica transversal", "X (km)"),
        (axs[1, 1], modelo["sismica"][:, :, ix], y,
         "Secao sismica longitudinal", "Y (km)"),
    ]:
        limite = max(float(np.max(np.abs(dados))), 1e-6)
        ax.imshow(
            dados, origin="upper", aspect="auto", interpolation="nearest",
            extent=[eixo.min(), eixo.max(), twt[-1], twt[0]],
            cmap="seismic", vmin=-limite, vmax=limite,
        )
        ax.set(title=titulo, xlabel=xlabel, ylabel="TWT (ms)")
    for ax in axs.ravel():
        ax.axhline(horizonte, color="#00e05a", lw=1.8,
                   label="Horizonte flat marcado")
        ax.legend(loc="lower right", fontsize=8)
    return fig

def plotar_formas_onda(modelo, n_amostras=41, fig=None):
    """Mostra uma forma de onda representativa de cada fácies sob o horizonte."""
    waveforms, offsets = extrair_waveforms_horizonte(modelo, n_amostras)
    classes = [
        FOLHELHO, SUPERFICIE_DESCOLAMENTO, CANAL,
        LEVEE, ACRECAO, OXBOW,
        CREVASSE, LOBO, MTC,
    ]
    tracos = []
    for classe in classes:
        mascara = modelo["facies"] == classe
        distancia = distance_transform_edt(mascara)
        iy, ix = np.unravel_index(np.argmax(distancia), distancia.shape)
        tracos.append(waveforms[iy, ix])

    minimo = min(float(np.min(traco)) for traco in tracos)
    maximo = max(float(np.max(traco)) for traco in tracos)
    intervalo = maximo - minimo
    margem = 0.04 * intervalo if intervalo > 0.0 else max(abs(minimo) * 0.04, 1e-3)
    limite_amplitude = (minimo - margem, maximo + margem)

    if fig is None:
        fig, axs = plt.subplots(3, 3, figsize=(14, 12), sharex=True, sharey=True,
                                constrained_layout=True)
    else:
        axs = fig.subplots(3, 3, sharex=True, sharey=True)
    eixos = np.ravel(axs)
    for ax, classe, traco in zip(eixos, classes, tracos):
        ax.plot(traco, offsets, color=CORES[classe], lw=2.0)
        ax.axhline(0.0, color="#00a84f", ls="--", lw=1.2)
        ax.axvline(0.0, color="0.5", lw=0.7)
        ax.set_xlim(*limite_amplitude)
        ax.set(title=NOMES[classe], xlabel="Amplitude", ylabel="Tempo relativo (ms)")
        ax.grid(alpha=0.2)
    for ax in eixos[len(classes):]:
        ax.axis("off")
    eixos[0].invert_yaxis()
    fig.suptitle(
        "Formas de onda centradas no horizonte flat — escala de amplitude comum\n"
        f"min={minimo:.4f}, max={maximo:.4f}"
    )
    return fig


def plotar_superficie_flat(modelo, fig=None):
    """Plano do horizonte colorido pelos labels imediatamente abaixo dele."""
    if fig is None:
        fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection="3d")
    cmap, norm = cmap_facies()
    cores = cmap(norm(modelo["facies"]))
    H = modelo["horizonte_ms"]
    ax.plot_surface(
        modelo["X"], modelo["Y"], H, facecolors=cores,
        shade=False, linewidth=0, antialiased=False
    )
    ax.set(
        xlabel="X (km)", ylabel="Y (km)", zlabel="TWT (ms)",
        title="Superficie flat: todos os elementos ficam abaixo deste plano"
    )
    margem = 18.0
    ax.set_zlim(float(H[0, 0]) + margem, float(H[0, 0]) - margem)
    ax.view_init(elev=24, azim=-62)
    ax.set_box_aspect((8, 10, 2.2))
    return ax


def validar_modelo(modelo):
    """Verificacoes essenciais da geometria simplificada."""
    h = np.asarray(modelo["horizonte_ms"])
    marcado = np.asarray(modelo["horizonte_marcado_ms"])
    twt = np.asarray(modelo["twt_ms"])
    facies3d = np.asarray(modelo["facies3d"])
    centro = int(modelo["indice_horizonte"])
    assert np.all(h == h.flat[0])
    assert np.array_equal(h, marcado)
    assert twt[centro] == h.flat[0]
    assert np.all(facies3d[:centro] == CAMADA_SUPERIOR)
    assert np.all(facies3d[centro] != CAMADA_SUPERIOR)
    assert not np.any(facies3d[:centro] >= CANAL)
    assert set(np.unique(modelo["facies"])) == set(range(FOLHELHO, MTC + 1))
    assert modelo["sismica"].shape == facies3d.shape
    assert np.all(np.isfinite(modelo["sismica"]))
    assert np.array_equal(modelo["amplitude_horizonte"], modelo["sismica"][centro])
    mascara_lobo = np.asarray(modelo["facies"]) == LOBO
    if np.any(modelo["amplitude_horizonte"][mascara_lobo] >= 0):
        raise ValueError(
            "O lobo apresenta amplitude nao negativa no horizonte. "
            "Aumente sua espessura minima ou reveja a frequencia e a largura da PSF."
        )
    return True


def salvar_resultados(modelo, saida="resultados_variaveis"):
    """Salva o modelo completo e as figuras de controle."""
    validar_modelo(modelo)
    saida = Path(saida)
    saida.mkdir(parents=True, exist_ok=True)
    waveforms, offsets = extrair_waveforms_horizonte(modelo, 41)
    pseudo_volume = np.moveaxis(waveforms, -1, 0).astype(np.float32)
    labels_horizonte = np.asarray(modelo["labels_horizonte"], dtype=np.uint8)
    np.savez_compressed(
        saida / "modelo_turbiditico_variavel.npz",
        x_km=modelo["x"], y_km=modelo["y"], twt_ms=modelo["twt_ms"],
        horizonte_ms=modelo["horizonte_ms"],
        horizonte_marcado_ms=modelo["horizonte_marcado_ms"],
        labels_horizonte=labels_horizonte,
        facies3d=modelo["facies3d"], vp_m_s=modelo["vp"],
        rho_kg_m3=modelo["rho"], impedancia_mrayl=modelo["impedancia"],
        refletividade=modelo["refletividade"], sismica=modelo["sismica"],
        espessura_ms=modelo["espessura_ms"],
        espessura_tendencia_ms=modelo["espessura_tendencia_ms"],
        heterogeneidade_intensidade=modelo["heterogeneidade_intensidade"],
        heterogeneidade_semente=modelo["heterogeneidade_semente"],
        heterogeneidade_anisotropia_json=json.dumps(
            modelo["heterogeneidade_anisotropia"], ensure_ascii=False
        ),
        heterogeneidade_direcoes_json=json.dumps(
            modelo["heterogeneidade_direcoes_cruzadas"], ensure_ascii=False
        ),
        mtd_mistura_gaussianas_json=json.dumps(modelo["mtd_mistura_gaussianas"]),
        mtd_superficie_parametros_json=json.dumps(modelo["mtd_superficie_parametros"]),
        superficies_aleatorias_parametros_json=json.dumps(
            modelo["superficies_aleatorias_parametros"], ensure_ascii=False
        ),
        superficies_aleatorias_componentes_json=json.dumps(
            modelo["superficies_aleatorias_componentes"], ensure_ascii=False
        ),
        metodo_sintese=modelo["metodo_sintese"],
        dt_ms=modelo["dt_ms"], f_hz=modelo["f_hz"],
        amplitude_horizonte=modelo["amplitude_horizonte"],
        psf_aplicada=modelo["psf_aplicada"], psf_tipo=modelo["psf_tipo"],
        psf_sigma_x_km=modelo["psf_sigma_x_km"],
        psf_sigma_y_km=modelo["psf_sigma_y_km"],
        pseudo_volume_41=pseudo_volume, offsets_41_ms=offsets,
        wavelet=modelo["wavelet"], tempo_wavelet_ms=modelo["tempo_wavelet_ms"],
    )

    ax = plotar_mapa(modelo)
    ax.figure.savefig(saida / "01_mapa_facies.png", dpi=150, bbox_inches="tight")
    plt.close(ax.figure)
    fig = plotar_secoes(modelo)
    fig.savefig(saida / "02_secoes_flat.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    fig = plotar_formas_onda(modelo)
    fig.savefig(saida / "03_formas_onda_41.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    fig = plt.figure(figsize=(11, 8))
    plotar_superficie_flat(modelo, fig)
    fig.savefig(saida / "04_superficie_flat.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    amplitude = modelo["amplitude_horizonte"]
    limite = max(float(np.max(np.abs(amplitude))), 1e-12)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.pcolormesh(modelo["X"], modelo["Y"], amplitude, shading="nearest",
                       cmap="seismic", vmin=-limite, vmax=limite)
    ax.set(title="Amplitude no horizonte - " + modelo["psf_tipo"],
           xlabel="X (km)", ylabel="Y (km)", aspect="equal")
    ax.invert_yaxis()
    fig.colorbar(im, ax=ax, label="Amplitude")
    fig.savefig(saida / "05_mapa_amplitude.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    centro = int(modelo["indice_horizonte"])
    np.savez_compressed(
        saida / "pseudo_volume_horizonte_41.npz",
        pseudo_volume=pseudo_volume, amplitudes=pseudo_volume,
        offsets_ms=offsets, twt_ms=modelo["twt_ms"][centro-20:centro+21],
        indice_horizonte_janela=np.int16(20),
        x_km=modelo["x"], y_km=modelo["y"],
        psf_aplicada=modelo["psf_aplicada"], psf_tipo=modelo["psf_tipo"],
        psf_sigma_x_km=modelo["psf_sigma_x_km"],
        psf_sigma_y_km=modelo["psf_sigma_y_km"],
    )
    ids_facies = np.array(sorted(NOMES), dtype=np.uint8)
    np.savez_compressed(
        saida / "labels_verdadeiros_horizonte.npz",
        labels=labels_horizonte, labels_horizonte=labels_horizonte,
        ids_facies=ids_facies, nomes_facies=np.array([NOMES[int(i)] for i in ids_facies]),
        horizonte_twt_ms=modelo["twt_ms"][centro], x_km=modelo["x"], y_km=modelo["y"],
    )
    return saida


def salvar_modelos_comparativos(modelos, saida="resultados_variaveis"):
    """Exporta ambos os modelos em subpastas distintas e a comparacao de amplitudes."""
    for nome in ("sem_psf", "com_psf"):
        validar_modelo(modelos[nome])
    saida = Path(saida)
    caminhos = {
        nome: salvar_resultados(modelos[nome], saida / nome)
        for nome in ("sem_psf", "com_psf")
    }
    fig = plotar_comparacao_psf(modelos)
    fig.savefig(saida / "06_comparacao_amplitudes_psf.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    fig = plotar_heterogeneidade_bases(modelos["sem_psf"])
    fig.savefig(saida / "07_heterogeneidade_bases.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    fig = plotar_bases_multidirecionais(modelos["sem_psf"])
    fig.savefig(saida / "08_bases_multidirecionais_3d.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    fig = plotar_superficies_aleatorias(modelos["sem_psf"])
    fig.savefig(saida / "09_picos_vales_por_elemento.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    fig = plotar_superficies_aleatorias(modelos["sem_psf"], codigos=LIMITES_ESPESSURA_MS)
    fig.savefig(saida / "10_variacao_todos_elementos.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    com = modelos["com_psf"]
    (saida / "LEIA_ME_MODELOS.txt").write_text(
        "Modelos atuais: sem_psf/ e com_psf/.\n"
        "Cada subpasta inclui modelo completo, pseudo-volume de 41 amostras, labels e figuras.\n"
        "Os NPZ e PNG antigos diretamente nesta pasta principal nao foram atualizados.\n"
        f"dt={com['dt_ms']:g} ms; frequencia={com['f_hz']:g} Hz.\n"
        f"PSF gaussiana XY: sigma_x={com['psf_sigma_x_km']:g} km; "
        f"sigma_y={com['psf_sigma_y_km']:g} km; contorno nearest; truncate=4.\n"
        "A Ricker temporal ja esta incluida na sintese com tempos exatos.\n"
        f"Heterogeneidade das bases: intensidade={com['heterogeneidade_intensidade']:g}; "
        f"semente={com['heterogeneidade_semente']}.\n"
        "A PSF espacial e aproximada e estacionaria; nao e calibrada a uma aquisicao real.\n"
        "A geometria e as propriedades sao identicas entre as duas versoes.\n",
        encoding="utf-8",
    )
    return caminhos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saida", default="resultados_variaveis")
    parser.add_argument("--nx", type=int, default=161)
    parser.add_argument("--ny", type=int, default=201)
    parser.add_argument("--nt", type=int, default=81)
    parser.add_argument("--dt-ms", type=float, default=2.0)
    parser.add_argument("--frequencia", type=float, default=30.0)
    parser.add_argument("--horizonte-ms", type=float, default=1200.0)
    parser.add_argument("--psf", choices=["sem", "com", "ambos"], default="ambos")
    parser.add_argument("--sigma-x-km", type=float, default=0.08)
    parser.add_argument("--sigma-y-km", type=float, default=0.08)
    parser.add_argument("--heterogeneidade", type=float, default=0.40)
    parser.add_argument("--semente-heterogeneidade", type=int, default=42)
    args = parser.parse_args()
    if args.psf == "ambos":
        modelos = montar_modelos_comparativos(
            nx=args.nx, ny=args.ny, nt=args.nt, dt_ms=args.dt_ms,
            f_hz=args.frequencia, horizonte_ms=args.horizonte_ms,
            sigma_x_km=args.sigma_x_km, sigma_y_km=args.sigma_y_km,
            intensidade_heterogeneidade=args.heterogeneidade,
            semente_heterogeneidade=args.semente_heterogeneidade,
        )
        for modelo in modelos.values():
            validar_modelo(modelo)
        caminhos = salvar_modelos_comparativos(modelos, args.saida)
        for nome, caminho in caminhos.items():
            print(nome + ":", caminho.resolve())
        return
    modelo = montar_modelo(
        args.nx, args.ny, args.nt, args.dt_ms, args.frequencia, args.horizonte_ms,
        com_psf=args.psf == "com", sigma_x_km=args.sigma_x_km,
        sigma_y_km=args.sigma_y_km,
        intensidade_heterogeneidade=args.heterogeneidade,
        semente_heterogeneidade=args.semente_heterogeneidade,
    )
    validar_modelo(modelo)
    caminho = salvar_resultados(modelo, args.saida)
    print("Resultados:", caminho.resolve())
    print("Volume:", modelo["sismica"].shape)
    print("Horizonte flat (ms):", float(modelo["horizonte_ms"][0, 0]))


if __name__ == "__main__":
    main()
