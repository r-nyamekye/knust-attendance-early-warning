"""Check the machine before any run. Prints Python, packages, RAM, disk, GPU and keys present (never values).

Run: python 04_src/00_check_env.py
"""
import importlib
import os
import platform
import shutil
import sys

from common import ROOT, next_step, say

NEEDED = ["numpy", "pandas", "scipy", "sklearn", "lightgbm", "yaml", "matplotlib"]
OPTIONAL = ["tabpfn", "torch"]


def main():
    say(f"Python {sys.version.split()[0]} on {platform.system()} {platform.machine()}")
    if sys.version_info < (3, 10):
        say("  Python 3.10 or later is needed. Install a newer Python first.")
    bad = []
    for name in NEEDED + OPTIONAL:
        try:
            m = importlib.import_module(name)
            say(f"  {name:12s} {getattr(m, '__version__', 'ok')}")
        except ImportError:
            say(f"  {name:12s} NOT INSTALLED" + ("  (optional)" if name in OPTIONAL else ""))
            if name in NEEDED:
                bad.append(name)
    try:
        import psutil  # optional
        say(f"  RAM {psutil.virtual_memory().total / 1e9:.1f} GB")
    except ImportError:
        say("  RAM: install psutil to see it (optional)")
    free = shutil.disk_usage(ROOT).free / 1e9
    say(f"  Free disk {free:.1f} GB (OULAD needs about 1 GB unzipped, VERIFY)")
    try:
        import torch
        say(f"  GPU available: {torch.cuda.is_available()}")
    except ImportError:
        say("  GPU check skipped (torch not installed). Only TabPFN needs a GPU")
    say(f"  TABPFN_TOKEN set: {'yes' if os.environ.get('TABPFN_TOKEN') else 'no'} (value never printed)")
    if bad:
        say(f"\nMissing: {', '.join(bad)}. Run: pip install -r requirements.txt")
        sys.exit(1)
    next_step("python run_demo.py   (demo)   or   python 04_src/01_get_data.py   (real study)")


if __name__ == "__main__":
    main()
