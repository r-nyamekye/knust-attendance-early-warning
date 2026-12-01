"""Release checklist helper: checksums, licence inventory and a scan for anything that must never ship.

Run: python 04_src/10_release_check.py              (check and write release/SHA256SUMS)
     python 04_src/10_release_check.py --clean-demo (delete demo outputs before the real run)
"""
import argparse
import hashlib
import re
import shutil

from common import ROOT, say, stop

BLOCKED_EXT = {".ade", ".adp", ".apk", ".appx", ".appxbundle", ".bat", ".cab", ".chm", ".cmd", ".com", ".cpl",
               ".diagcab", ".diagcfg", ".diagpkg", ".dll", ".dmg", ".ex", ".ex_", ".exe", ".hta", ".img", ".ins",
               ".iso", ".isp", ".jar", ".jnlp", ".js", ".jse", ".lib", ".lnk", ".mde", ".mjs", ".msc", ".msi",
               ".msix", ".msixbundle", ".msp", ".mst", ".nsh", ".pif", ".ps1", ".scr", ".sct", ".shb", ".sys",
               ".vb", ".vbe", ".vbs", ".vhd", ".vxd", ".wsc", ".wsf", ".wsh", ".xll"}  # Gmail blocks these, even inside zips
NEVER = ["00_admin", "02_data/raw", "02_data/interim", "02_data/processed", "02_data/synthetic"]
SECRET_PATTERNS = [re.compile(r"TABPFN_TOKEN\s*=\s*['\"]?[A-Za-z0-9_\-]{12,}"), re.compile(r"BEGIN [A-Z ]*PRIVATE KEY"),
                   re.compile(r"(api|secret)_key\s*=\s*['\"][A-Za-z0-9_\-]{12,}", re.I)]
DEMO_OUTPUTS = ["02_data/synthetic", "02_data/processed", "05_experiments/logs", "05_experiments/models",
                "06_results/tables", "06_results/figures"]


def files():
    for p in sorted(ROOT.rglob("*")):
        if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts:
            yield p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-demo", action="store_true")
    a = ap.parse_args()
    if a.clean_demo:
        for d in DEMO_OUTPUTS:
            for p in (ROOT / d).glob("*"):
                if p.name != ".gitkeep":
                    shutil.rmtree(p) if p.is_dir() else p.unlink()
        say("Demo outputs deleted. The folders stay, empty.")
        return
    problems = []
    for p in files():
        rel = p.relative_to(ROOT).as_posix()
        if p.suffix.lower() in BLOCKED_EXT:
            problems.append(f"blocked file type for email: {rel}")
        if any(rel.startswith(n + "/") for n in NEVER) and p.name not in (".gitkeep", "README.md"):
            problems.append(f"data or private file must not ship: {rel}")
        if p.suffix in {".py", ".yaml", ".md", ".txt", ".ipynb", ".ino", ".h", ".cpp"}:
            text = p.read_text(encoding="utf-8", errors="ignore")
            if p.name != "10_release_check.py" and any(rx.search(text) for rx in SECRET_PATTERNS):
                problems.append(f"possible secret in {rel}")
    sums = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT).as_posix()}" for p in files()
            if p.parent.name != "release"]
    (ROOT / "release" / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    say(f"Wrote release/SHA256SUMS for {len(sums)} files.")
    if problems:
        stop("Fix before release:\n  " + "\n  ".join(problems))
    say("Release check passed: no blocked file types, no data, no secrets found.")


if __name__ == "__main__":
    main()
