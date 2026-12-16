"""Renders the README visuals from HTML scenes with headless Chrome. Numbers come from facts.json.

    python docs/media/make_media.py banner social phone gif
"""
import json, shutil, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FACTS = json.loads((HERE / "facts.json").read_text(encoding="utf-8"))
CHROME = next(p for p in [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                          r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                          shutil.which("chrome") or "", shutil.which("chromium") or ""] if p and Path(p).exists())


def render(scene, out, width, height, scale=2, extra=None):
    """Fill {{key}} from facts.json (+ extra), screenshot at width x height CSS px, scale x DPR."""
    html = (HERE / "scenes" / scene).read_text(encoding="utf-8")
    for k, v in {**FACTS, **(extra or {})}.items():
        html = html.replace("{{" + k + "}}", str(v))
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "scene.html"
        page.write_text(html, encoding="utf-8")
        for f in (HERE / "scenes").glob("*.png"):          # images a scene refers to by name
            shutil.copy(f, tmp)
        for f in (extra or {}).get("_files", []):
            shutil.copy(f, tmp)
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                        f"--force-device-scale-factor={scale}", f"--window-size={width},{height}",
                        "--virtual-time-budget=8000", f"--screenshot={out}", page.as_uri()],
                       check=True, capture_output=True)
    return Path(out)


def main(cmds):
    if "banner" in cmds:
        print(render("banner.html", HERE / "banner.png", 1600, 400))
    if "social" in cmds:
        print(render("social.html", HERE / "social-preview.png", 1280, 640, scale=1))


if __name__ == "__main__":
    main(sys.argv[1:] or ["banner", "social"])
