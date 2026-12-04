"""Fetch the evidence files listed in config/evidence.toml into ./evidence.

  uv run python scripts/pull_evidence.py

Run it after cloning, and again after changing anything in the config.
"""
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKOUT = ROOT / "evidence"
CONFIG = tomllib.loads((ROOT / "config/evidence.toml").read_text(encoding="utf-8"))


def git(*arguments: str) -> None:
    subprocess.run(["git", "-C", str(CHECKOUT), *arguments], check=True)


# Every step is safe to repeat, so a first run and an update are the same commands.
CHECKOUT.mkdir(exist_ok=True)
git("init", "--quiet")
git("config", "remote.origin.url", f"https://github.com/{CONFIG['repo']}.git")
# --no-cone takes files as well as folders, and brings nothing but the paths listed.
git("sparse-checkout", "set", "--no-cone", *(f"/{path}" for path in CONFIG["paths"]))
# blob:none leaves file contents on GitHub until the checkout asks for the ones it needs.
git("fetch", "--quiet", "--depth", "1", "--filter=blob:none", "origin", CONFIG["commit"])
git("checkout", "--quiet", "FETCH_HEAD")

# git does not complain about a path that matches nothing, so a misspelt one would pass unseen.
missing = [path for path in CONFIG["paths"] if not (CHECKOUT / path).exists()]
if missing:
    sys.exit(f"Not in {CONFIG['repo']} at {CONFIG['commit'][:12]}: {', '.join(missing)}")
print(f"evidence at {CONFIG['commit'][:12]}: {len(CONFIG['paths'])} paths")
