# Auditoria de leakage sobre el estado actual del repo, la corre el hook pre-commit
# Revisa lo que exista en ese momento (config de features, split, codigo) y sale con 1 si hay errores

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from opciones import data, leakage, paths  # noqa: E402

CODE_DIRS = ("src", "scripts")
# targets.py construye el target y mira el futuro a proposito (precio al vencimiento)
SHIFT_EXEMPT = ("leakage.py", "targets.py")
# plazo maximo del universo de modelado, el hueco de la particion no puede ser menor
MAX_DTE = 60


def audit_features_config() -> list[leakage.Issue]:
    cfg = data.load_feature_config()
    if cfg is None:
        return [leakage.Issue("features", "warning", "todavia no hay config/features.json")]
    return leakage.check_forbidden_features(cfg.features, target=cfg.target, allow=cfg.allow)


def audit_final_features() -> list[leakage.Issue]:
    # las features del modelo final viven en config/modelo_final.json, features.json es la del baseline
    if not data.FINAL_CONFIG.exists():
        return [leakage.Issue("features", "warning", "todavia no hay config/modelo_final.json")]
    cfg = data.load_final_config()
    return leakage.check_forbidden_features(cfg["features"], target="y")


def audit_split() -> list[leakage.Issue]:
    # particion temporal, revisa la config y aplica data.fold_masks a los pares fecha y vencimiento del universo
    try:
        split = data.load_split()
    except (ValueError, TypeError) as e:
        return [leakage.Issue("split", "error", str(e))]
    if split is None:
        return [leakage.Issue("split", "warning", "todavia no hay config/split.json")]
    issues = []
    test = pd.Timestamp(split.test_start)
    prev_end = None
    for f in split.folds:
        s, e = pd.Timestamp(f.valid_start), pd.Timestamp(f.valid_end)
        if e < s or e >= test:
            issues.append(leakage.Issue("split", "error", f"fold {f.name} con fechas invalidas o dentro del test"))
        if prev_end is not None and s <= prev_end:
            issues.append(leakage.Issue("split", "error", f"fold {f.name} se superpone con el anterior"))
        prev_end = e
    if split.gap_days < MAX_DTE:
        issues.append(leakage.Issue("split", "error", f"gap_days {split.gap_days} menor al plazo maximo {MAX_DTE}"))
    pairs = data.load_date_expirations()
    if pairs is None:
        issues.append(leakage.Issue("split", "warning", "todavia no hay artifacts/fechas_vencimientos.csv"))
        return issues
    if (pairs["expiration"] - pairs["date"]).dt.days.max() > MAX_DTE:
        issues.append(leakage.Issue("split", "error", f"hay filas del universo con plazo mayor a {MAX_DTE} dias"))
    masks = data.fold_masks(pairs["date"], pairs["expiration"], split)
    starts = {f.name: f.valid_start for f in split.folds} | {"final": split.test_start}
    issues += leakage.check_fold_masks(pairs["date"], pairs["expiration"], masks, starts, split.gap_days,
                                       split.test_start)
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
    issues = audit_features_config() + audit_final_features() + audit_split() + audit_code()
    errors = [i for i in issues if i.severity == "error"]
    for i in issues:
        print(i)
    print(f"auditoria de leakage {len(errors)} errores, {len(issues) - len(errors)} avisos")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
