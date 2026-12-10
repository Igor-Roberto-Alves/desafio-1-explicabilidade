"""Log estruturado em JSON Lines e manifesto do ambiente.

Cada evento vira uma linha em outputs/logs/run_<timestamp>.jsonl, o que dá
rastreabilidade (critério 4 das diretrizes globais).
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import textwrap
import time
from contextlib import contextmanager
from datetime import datetime
from importlib import metadata
from pathlib import Path


def json_safe(obj):
    """NaN e infinito viram null: JSON estrito (RFC 8259) não aceita NaN."""
    import math
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if hasattr(obj, "item") and getattr(obj, "ndim", 1) == 0:          # escalares do numpy
        return json_safe(obj.item())
    return obj


def dump_json(obj, **kw) -> str:
    return json.dumps(json_safe(obj), allow_nan=False, default=str, **kw)


def _short(v, depth=0):
    """Versão curta de um valor para o terminal. O arquivo .jsonl guarda o valor completo."""
    v = json_safe(v)
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, dict):
        items = list(v.items())
        body = ", ".join(f"{k}={_short(x, depth + 1)}" for k, x in items[:4])
        return "{" + body + (f", … +{len(items) - 4}" if len(items) > 4 else "") + "}"
    if isinstance(v, list):
        body = ", ".join(_short(x, depth + 1) for x in v[:3])
        return "[" + body + (f", … +{len(v) - 3}" if len(v) > 3 else "") + "]"
    return str(v)


class RunLogger:
    """Grava cada evento como uma linha JSON e imprime uma versão legível no terminal.

    `section(n, título)` abre uma etapa do pipeline. Os eventos seguintes levam o campo
    "etapa" no .jsonl e aparecem agrupados sob um cabeçalho no terminal.
    """

    def __init__(self, log_dir: str | Path):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = self.log_dir / f"run_{stamp}.jsonl"
        self.etapa = None
        self.t0 = time.perf_counter()

    def section(self, num, title: str) -> None:
        self.etapa = num
        head = f"── Etapa {num} · {title} "
        print("\n" + head + "─" * max(4, 72 - len(head)), flush=True)

    def log(self, stage: str, **fields) -> None:
        event = {"ts": datetime.now().isoformat(timespec="seconds"), "etapa": self.etapa, "stage": stage, **fields}
        with self.path.open("a") as f:
            f.write(dump_json(event, ensure_ascii=False) + "\n")
        elapsed = time.perf_counter() - self.t0
        if stage == "timing" and "median_s" in fields:          # tempo: só o essencial no terminal
            detail = (f"{fields['etapa']} · n={fields['n_linhas']} · mediana {1000 * fields['median_s']:.2f} ms"
                      f" · IQR {1000 * fields['iqr_s']:.2f} ms")
        else:
            detail = "  ".join(f"{k}={_short(v)}" for k, v in fields.items())
        lines = textwrap.wrap(detail, width=88, break_long_words=False, break_on_hyphens=False) or [""]
        pad = " " * 37
        print(f"  {elapsed:6.1f}s  {stage:<26} " + ("\n" + pad).join(lines), flush=True)

    @contextmanager
    def timed(self, stage: str, **fields):
        t0 = time.perf_counter()
        yield
        self.log(stage, seconds=round(time.perf_counter() - t0, 4), **fields)


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def environment_manifest(packages=("catboost", "shap", "lime", "numpy", "pandas", "scikit-learn")) -> dict:
    versions = {}
    for p in packages:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            versions[p] = None
    cpu_model = None
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    try:
        load = os.getloadavg()
    except OSError:
        load = None
    return {
        "python": sys.version,
        "cpu_model": cpu_model or platform.processor(),
        "load_avg_1_5_15m": load,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "packages": versions,
    }
