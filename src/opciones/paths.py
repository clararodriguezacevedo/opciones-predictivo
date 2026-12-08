from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
DOLT_REPO = DATA / "dolt" / "options"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
CONFIG = ROOT / "config"
ARTIFACTS = ROOT / "artifacts"
FIGURES = ROOT / "reports" / "figures"
RUNS = ROOT / "runs"
DOCS = ROOT / "docs"
TOOLS = ROOT / "tools"
DOLT_EXE = TOOLS / "dolt-windows-amd64" / "bin" / "dolt.exe"
DOLT_HOME = TOOLS / "dolt-home"

# convenciones que lee la auditoria de leakage
FEATURES_FILE = CONFIG / "features.json"
SPLIT_FILE = ARTIFACTS / "split.csv"
