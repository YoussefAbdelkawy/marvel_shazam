"""Fails on README problems a visitor would see: mojibake, broken relative links, numbers that
differ from docs/media/facts.json (the one place every visual reads its numbers from)."""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def problems(readme=ROOT / "README.md", facts=ROOT / "docs" / "media" / "facts.json"):
    text = readme.read_text(encoding="utf-8")
    out = [f"line {i}: mojibake" for i, l in enumerate(text.splitlines(), 1) if re.search("[âÃÂ][\x80-⃿]", l)]
    for target in re.findall(r"\]\(([^)#\s]+)[^)]*\)|src=\"([^\"]+)\"", text):
        t = next(x for x in target if x)
        if not re.match(r"https?:|mailto:", t) and not (readme.parent / t).exists():
            out.append(f"missing link target: {t}")
    for key, value in json.loads(facts.read_text(encoding="utf-8")).items():
        if value not in text:
            out.append(f"facts.json {key} = {value!r} not in README")
    return out


if __name__ == "__main__":
    p = problems()
    print("\n".join(p) or "README ok")
    sys.exit(1 if p else 0)
