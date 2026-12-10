"""Executa/retoma os experimentos de TODAS as condições de ruído fora do Jupyter (rodadas longas; retomável).

Uso:
    python scripts/run_experiments.py                              # config/config.yaml (ou SEISMIC_CONFIG)
    python scripts/run_experiments.py --config config/config_smoke.yaml
    python scripts/run_experiments.py --prepare                    # regenera os datasets (ruído) antes
    python scripts/run_experiments.py --force                      # apaga checkpoints e refaz tudo
    python scripts/run_experiments.py --clean                      # inclui a condição "sem ruído"
    python scripts/run_experiments.py --snr 10 2                   # só estes níveis de ruído
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seismic_cluster.config import condition_configs, load_config, resolve_dir, setup_environment  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--prepare", action="store_true", help="regenera o dataset de cada condição antes de rodar")
    ap.add_argument("--force", action="store_true", help="descarta checkpoints e recalcula")
    ap.add_argument("--clean", action="store_true", help="inclui a condição sem ruído")
    ap.add_argument("--snr", type=float, nargs="+", default=None, help="sobrescreve noise.levels_db (ex.: --snr 10 2)")
    args = ap.parse_args()

    setup_environment()
    cfg = load_config(args.config)
    if args.snr is not None:
        cfg["noise"]["levels_db"] = args.snr
    if args.clean:
        cfg["noise"]["include_clean"] = True
    conds = condition_configs(cfg)
    from seismic_cluster.experiment import run_conditions

    df = run_conditions(conds, prepare=True if args.prepare else "auto", force=args.force)
    for label, c in conds.items():
        n = int((df["condition"] == label).sum())
        print(f"[{label}] {n} execuções consolidadas em {resolve_dir(c, 'results_dir') / 'runs.csv'}")


if __name__ == "__main__":  # a guarda é obrigatória no Windows (multiprocessing)
    main()
