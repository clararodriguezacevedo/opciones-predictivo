# Reglas de escritura del repo, la usan los hooks
# Modo archivos, revisa que no haya em dash ni middle dot
# Modo --commit-msg, ademas exige una sola linea, sin punto final y sin coautoria

import re
import sys
from pathlib import Path

FORBIDDEN_CHARS = {"—": "em dash", "·": "middle dot"}
TEXT_SUFFIXES = {".py", ".md", ".txt", ".json", ".toml", ".cfg", ".ini", ".yml", ".yaml", ".csv", ".sh", ""}
COAUTHOR = re.compile(r"co-authored-by|claude|anthropic|generated with", re.IGNORECASE)


def check_text(text: str, where: str) -> list[str]:
    errors = []
    for n, line in enumerate(text.splitlines(), 1):
        for ch, name in FORBIDDEN_CHARS.items():
            if ch in line:
                errors.append(f"{where}:{n} tiene {name}")
    return errors


def check_files(files) -> list[str]:
    errors = []
    for f in files:
        p = Path(f)
        if not p.is_file() or p.suffix.lower() not in TEXT_SUFFIXES or p.name == "check_style.py":
            continue
        try:
            errors += check_text(p.read_text(encoding="utf-8"), f)
        except UnicodeDecodeError:
            continue
    return errors


def check_commit_msg(path: str) -> list[str]:
    raw = Path(path).read_text(encoding="utf-8")
    lines = [ln for ln in raw.splitlines() if ln.strip() and not ln.startswith("#")]
    errors = check_text("\n".join(lines), "mensaje")
    if len(lines) != 1:
        errors.append("el mensaje tiene que ser una sola linea, sin descripcion")
    if lines and lines[0].rstrip().endswith("."):
        errors.append("el mensaje no puede terminar en punto")
    if COAUTHOR.search(raw):
        errors.append("el mensaje menciona coautoria o a Claude")
    return errors


def main(argv) -> int:
    if argv and argv[0] == "--commit-msg":
        errors = check_commit_msg(argv[1])
    else:
        errors = check_files(argv)
    for e in errors:
        print(e)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
