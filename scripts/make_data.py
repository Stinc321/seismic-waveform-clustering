"""Gera o dado sintético (modelo turbidítico de variação de espessura, de scripts/modelo_turbidito_variavel.py).

Grava, para cada variante (com_psf e/ou sem_psf), os dois arquivos que o projeto lê:
    <saida>/<variante>/pseudo_volume_horizonte_41.npz   chave 'pseudo_volume' (t, y, x) = (41, 402, 322) float32
    <saida>/<variante>/labels_verdadeiros_horizonte.npz chave 'labels' (402, 322) uint8
    <saida>/<variante>/dados_info.json                  parâmetros usados

Os parâmetros padrão são os do tutorial do modelo (322 x 402, 43 amostras de 4 ms, 25 Hz, horizonte em 1200 ms,
PSF gaussiana de sigma 0,08 km, heterogeneidade 0,40, semente 42). O modelo NÃO é alterado: este script apenas o chama
e extrai a janela de 41 amostras (±80 ms) centrada no horizonte plano, exatamente como o próprio modelo faz.

Uso:
    python scripts/make_data.py                        # data/raw/com_psf e data/raw/sem_psf
    python scripts/make_data.py --variantes com_psf    # só uma variante
    python scripts/make_data.py --small                # grade reduzida (101 x 121) para testes -> data/smoke/raw
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import modelo_turbidito_variavel as mts  # noqa: E402

ROOT = HERE.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", default=None, help="pasta de saída (padrão: data/raw, ou data/smoke/raw com --small)")
    ap.add_argument("--variantes", nargs="+", default=["com_psf", "sem_psf"], choices=["com_psf", "sem_psf"])
    ap.add_argument("--small", action="store_true", help="grade reduzida (101 x 121) só para testar o código")
    ap.add_argument("--nx", type=int, default=None)
    ap.add_argument("--ny", type=int, default=None)
    ap.add_argument("--heterogeneidade", type=float, default=0.40)
    ap.add_argument("--semente", type=int, default=42)
    ap.add_argument("--sigma-psf-km", type=float, default=0.08)
    args = ap.parse_args()

    nx = args.nx or (101 if args.small else 322)
    ny = args.ny or (121 if args.small else 402)
    out = Path(args.saida) if args.saida else ROOT / "data" / ("smoke/raw" if args.small else "raw")
    params = dict(nx=nx, ny=ny, nt=43, dt_ms=4.0, f_hz=25.0, horizonte_ms=1200.0,
                  intensidade_heterogeneidade=args.heterogeneidade, semente_heterogeneidade=args.semente)

    modelos = mts.montar_modelos_comparativos(sigma_x_km=args.sigma_psf_km, sigma_y_km=args.sigma_psf_km, **params)
    for nome in args.variantes:
        modelo = modelos[nome]
        if not mts.validar_modelo(modelo):
            raise RuntimeError(f"O modelo {nome} não passou na validação do próprio modelo.")
        waveforms, offsets = mts.extrair_waveforms_horizonte(modelo, 41)          # (ny, nx, 41)
        volume = np.ascontiguousarray(np.moveaxis(waveforms, -1, 0), dtype=np.float32)  # (41, ny, nx)
        labels = np.asarray(modelo["labels_horizonte"], dtype=np.uint8)
        pasta = out / nome
        pasta.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(pasta / "pseudo_volume_horizonte_41.npz", pseudo_volume=volume,
                            offsets_41_ms=offsets.astype(np.float32))
        np.savez_compressed(pasta / "labels_verdadeiros_horizonte.npz", labels=labels)
        classes, counts = np.unique(labels, return_counts=True)
        info = {"variante": nome, "parametros": {**params, "sigma_psf_km": args.sigma_psf_km},
                "shape_volume_t_y_x": list(volume.shape), "classes": classes.tolist(), "contagens": counts.tolist(),
                "nomes_classes": {int(c): mts.NOMES[int(c)] for c in classes}}
        (pasta / "dados_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[{nome}] {pasta}  volume {volume.shape}  classes {dict(zip(classes.tolist(), counts.tolist()))}")


if __name__ == "__main__":
    main()
