# Registro de runs y decisiones
# Cada run deja un json en runs/ y una fila en runs/index.csv
# Cada decision deja una fila en docs/decisiones.jsonl y un bloque en docs/decisiones.md

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from opciones import paths

TRACKED_PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "xgboost", "optuna", "torch")


def _git(*args) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=paths.ROOT, capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def git_info() -> dict:
    status = _git("status", "--porcelain")
    return {"commit": _git("rev-parse", "--short", "HEAD"), "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(status) if status is not None else None}


def env_info() -> dict:
    versions = {}
    for p in TRACKED_PACKAGES:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": versions}


def fingerprint(df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    h.update(",".join(map(str, df.columns)).encode())
    h.update(pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes())
    return h.hexdigest()[:16]


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, (np.ndarray, pd.Series)):
        return _jsonable(o.tolist())
    if isinstance(o, Path):
        return str(o)
    if hasattr(o, "to_dict"):
        return _jsonable(o.to_dict())
    return o


class Run:
    # un experimento en curso, se crea con run(...) y se completa con log_metrics, log_data y step
    def __init__(self, name: str, params: dict | None, features, notes: str):
        self.name = name
        self.started = datetime.now()
        self.params = params or {}
        self.features = list(features) if features is not None else []
        self.notes = notes
        self.metrics: dict = {}
        self.data: dict = {}
        self.timings_s: dict = {}
        self.status = "running"
        self.duration_s: float | None = None
        self.git = git_info()
        self.env = env_info()

    def log_metrics(self, **metrics) -> None:
        self.metrics.update(metrics)

    def log_data(self, **info) -> None:
        # descripcion de los datos usados, por ejemplo filas, cuencas o fingerprint
        self.data.update(info)

    @contextmanager
    def step(self, name: str):
        # mide el tiempo de una etapa del run
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.timings_s[name] = round(time.perf_counter() - t0, 3)

    def to_dict(self) -> dict:
        return {"name": self.name, "started": self.started.isoformat(timespec="seconds"), "status": self.status,
                "duration_s": self.duration_s, "git": self.git, "env": self.env, "params": self.params,
                "features": self.features, "n_features": len(self.features), "data": self.data,
                "timings_s": self.timings_s, "metrics": self.metrics, "notes": self.notes}


@contextmanager
def run(name: str, params: dict | None = None, features=None, notes: str = "", base_dir: Path | None = None):
    # el run se guarda siempre al salir, tambien si falla, con su estado
    base = Path(base_dir) if base_dir else paths.RUNS
    base.mkdir(parents=True, exist_ok=True)
    r = Run(name, params, features, notes)
    t0 = time.perf_counter()
    try:
        yield r
        r.status = "ok"
    except Exception as e:
        r.status = f"error {type(e).__name__} {e}"
        raise
    finally:
        r.duration_s = round(time.perf_counter() - t0, 3)
        stamp = r.started.strftime("%Y%m%d_%H%M%S")
        out = base / f"{stamp}_{name}.json"
        k = 2
        while out.exists():
            # dos runs con el mismo nombre en el mismo segundo no se pisan
            out = base / f"{stamp}_{k}_{name}.json"
            k += 1
        out.write_text(json.dumps(_jsonable(r.to_dict()), indent=2, ensure_ascii=False), encoding="utf-8")
        _append_index(base, r, out.name)


def _append_index(base: Path, r: Run, filename: str) -> None:
    flat_metrics = {k: v for k, v in r.metrics.items() if isinstance(v, (int, float, np.number))}
    row = {"file": filename, "name": r.name, "started": r.started.isoformat(timespec="seconds"),
           "commit": r.git["commit"], "dirty": r.git["dirty"], "status": r.status, "duration_s": r.duration_s,
           "n_features": len(r.features), "metrics": json.dumps(_jsonable(flat_metrics))}
    idx = base / "index.csv"
    pd.DataFrame([row]).to_csv(idx, mode="a", header=not idx.exists(), index=False)


def log_decision(titulo: str, decision: str, evidencia: dict | None = None, params: dict | None = None,
                 alternativas: list[str] | None = None, base_dir: Path | None = None) -> dict:
    base = Path(base_dir) if base_dir else paths.DOCS
    base.mkdir(parents=True, exist_ok=True)
    entry = _jsonable({
        "fecha": datetime.now().isoformat(timespec="seconds"), "titulo": titulo, "decision": decision,
        "evidencia": evidencia or {}, "params": params or {}, "alternativas": alternativas or [],
        "git": git_info(),
    })
    with open(base / "decisiones.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    lines = [f"\n## {entry['fecha'][:10]} {titulo}\n", f"Decision {decision}\n"]
    if entry["alternativas"]:
        lines.append("Alternativas descartadas " + ", ".join(entry["alternativas"]) + "\n")
    if entry["params"]:
        lines.append("Parametros `" + json.dumps(entry["params"], ensure_ascii=False) + "`\n")
    if entry["evidencia"]:
        lines.append("Evidencia\n\n```json\n" + json.dumps(entry["evidencia"], indent=2, ensure_ascii=False) + "\n```\n")
    lines.append(f"Commit {entry['git']['commit']} (dirty {entry['git']['dirty']})\n")
    with open(base / "decisiones.md", "a", encoding="utf-8") as f:
        f.writelines(lines)
    return entry


def load_run(name: str, base_dir: Path | None = None) -> dict:
    # el ultimo run exitoso con ese nombre
    base = Path(base_dir) if base_dir else paths.RUNS
    files = sorted(base.glob(f"*_{name}.json"))
    for f in reversed(files):
        r = json.loads(f.read_text(encoding="utf-8"))
        if r["status"] == "ok":
            return {**r, "file": f.name}
    raise FileNotFoundError(f"no hay runs ok de {name} en {base}")
