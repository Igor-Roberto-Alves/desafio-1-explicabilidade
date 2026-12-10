"""Carga da configuração YAML com sobrescrita do modo --quick."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml


def _deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path: str | Path, quick: bool = False) -> dict:
    """Lê o YAML. `extends: outro.yaml` (relativo a este arquivo) herda tudo do outro e
    sobrescreve só as chaves dadas, o que permite trocar o explicador num arquivo de 4 linhas."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    if "extends" in cfg:
        base = load_config(path.parent / cfg.pop("extends"))
        cfg = _deep_update(base, cfg)
    if quick and "quick" in cfg:
        cfg = _deep_update(copy.deepcopy(cfg), cfg["quick"])
    return cfg
