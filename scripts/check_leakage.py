# Auditoria de leakage sobre el estado actual del repo, la corre el hook pre-commit
# Revisa lo que exista en ese momento (config de features, split, codigo) y sale con 1 si hay errores

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from opciones import data, leakage, paths  # noqa: E402

CODE_DIRS = ("src", "scripts")
# targets.py construye el target y mira el futuro a proposito (precio al vencimiento)
SHIFT_EXEMPT = ("leakage.py", "targets.py")


def audit_features_config() -> list[leakage.Issue]:
    cfg = data.load_feature_config()
    if cfg is None:
        return [leakage.Issue("features", "warning", "todavia no hay config/features.json")]
    return leakage.check_forbidden_features(cfg.features, target=cfg.target, allow=cfg.allow)


def audit_split() -> list[leakage.Issue]:
    try:
        split = data.load_split()
        dates = data.load_split_dates()
    except ValueError as e:
        return [leakage.Issue("split", "error", str(e))]
    if split is None:
        return [leakage.Issue("split", "warning", "todavia no hay artifacts/split.csv")]
    issues = []
    if dates is None:
        issues.append(leakage.Issue("split", "error", "hay split.csv pero falta config/split.json con el corte temporal"))
    dup = split["act_symbol"].duplicated()
    if dup.any():
        issues.append(leakage.Issue("split", "error", f"{dup.sum()} acciones repetidas en split.csv"))
    tr = split.loc[split["split"] == "train", "act_symbol"]
    te = split.loc[split["split"] == "test", "act_symbol"]
    issues += leakage.check_group_disjoint(tr, te)
    if "fold" in split.columns:
        trs = split[split["split"] == "train"]
        issues += leakage.check_folds_disjoint(trs["act_symbol"], trs["fold"])
    return issues


def audit_code() -> list[leakage.Issue]:
    issues = []
    for d in CODE_DIRS:
        for p in (paths.ROOT / d).rglob("*.py"):
            text = p.read_text(encoding="utf-8")
            rel = p.relative_to(paths.ROOT)
            if re.search(r"\.shift\(\s*-", text) and p.name not in SHIFT_EXEMPT:
                issues.append(leakage.Issue("codigo", "warning", f"{rel} usa shift negativo (informacion futura)"))
            if re.search(r"\b(bfill|backfill)\b", text) and p.name != "check_leakage.py":
                issues.append(leakage.Issue("codigo", "warning", f"{rel} rellena hacia atras (informacion futura)"))
    return issues


def main() -> int:
    issues = audit_features_config() + audit_split() + audit_code()
    errors = [i for i in issues if i.severity == "error"]
    for i in issues:
        print(i)
    print(f"auditoria de leakage {len(errors)} errores, {len(issues) - len(errors)} avisos")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
