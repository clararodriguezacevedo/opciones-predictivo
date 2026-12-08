# Baja dolt (release oficial, version fija) y clona o actualiza la base de opciones de DoltHub
# La base es post-no-preference/options, se actualiza a diario, pull trae lo nuevo

import io
import os
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from opciones import paths, tracking  # noqa: E402

DOLT_VERSION = "v2.8.0"
DOLT_URL = f"https://github.com/dolthub/dolt/releases/download/{DOLT_VERSION}/dolt-windows-amd64.zip"
REMOTE = "post-no-preference/options"
CLONE_RETRIES = 5


def ensure_dolt() -> None:
    if paths.DOLT_EXE.exists():
        return
    r = requests.get(DOLT_URL, timeout=300)
    r.raise_for_status()
    zipfile.ZipFile(io.BytesIO(r.content)).extractall(paths.TOOLS)


def dolt(*args, cwd: Path) -> str:
    env = {**os.environ, "DOLT_ROOT_PATH": str(paths.DOLT_HOME)}
    out = subprocess.run([str(paths.DOLT_EXE), *args], cwd=cwd, env=env, check=True, capture_output=True, text=True)
    return out.stdout


def ensure_config() -> None:
    paths.DOLT_HOME.mkdir(parents=True, exist_ok=True)
    for k, v in {"user.name": "local", "user.email": "local@localhost", "metrics.disabled": "true"}.items():
        dolt("config", "--global", "--add", k, v, cwd=paths.ROOT)


def main() -> None:
    with tracking.run("clone_data", params={"dolt": DOLT_VERSION, "remote": REMOTE}) as r:
        ensure_dolt()
        ensure_config()
        if (paths.DOLT_REPO / ".dolt").exists():
            with r.step("pull"):
                dolt("pull", cwd=paths.DOLT_REPO)
        else:
            paths.DOLT_REPO.parent.mkdir(parents=True, exist_ok=True)
            # solo el ultimo commit, la historia de ediciones no hace falta y triplica el tamanio
            # un corte de red borra el clon a medias, por eso se reintenta
            with r.step("clone"):
                for intento in range(1, CLONE_RETRIES + 1):
                    try:
                        dolt("clone", "--depth", "1", "-b", "master", REMOTE, cwd=paths.DOLT_REPO.parent)
                        break
                    except subprocess.CalledProcessError as e:
                        print(f"intento {intento} fallo {e.stderr.strip()[-200:]}", flush=True)
                        if intento == CLONE_RETRIES:
                            raise
                        time.sleep(60)
                r.log_data(intentos_clone=intento)
        head = re.sub(r"\x1b\[[0-9;]*m", "", dolt("log", "-n", "1", "--oneline", cwd=paths.DOLT_REPO)).strip()
        r.log_data(dolt_head=head)
        print(head)


if __name__ == "__main__":
    main()
