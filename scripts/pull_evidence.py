"""Fetch the evidence files listed in config/evidence.toml into ./evidence.

  uv run python scripts/pull_evidence.py

Run it after cloning, and again after changing anything in the config.
"""
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pull(name: str) -> None:
    """Fetch the paths of config/<name>.toml, at its commit, into ./<name>."""
    checkout = ROOT / name
    config = tomllib.loads((ROOT / "config" / f"{name}.toml").read_text(encoding="utf-8"))

    def git(*arguments: str) -> None:
        subprocess.run(["git", "-C", str(checkout), *arguments], check=True)

    # Every step is safe to repeat, so a first run and an update are the same commands.
    checkout.mkdir(exist_ok=True)
    git("init", "--quiet")
    git("config", "remote.origin.url", f"https://github.com/{config['repo']}.git")
    # --no-cone takes files as well as folders, and brings nothing but the paths listed.
    git("sparse-checkout", "set", "--no-cone", *(f"/{path}" for path in config["paths"]))
    # blob:none leaves file contents on GitHub until the checkout asks for the ones it needs.
    git("fetch", "--quiet", "--depth", "1", "--filter=blob:none", "origin", config["commit"])
    git("checkout", "--quiet", "FETCH_HEAD")

    # git does not complain about a path that matches nothing, so a misspelt one would pass unseen.
    missing = [path for path in config["paths"] if not (checkout / path).exists()]
    if missing:
        sys.exit(f"Not in {config['repo']} at {config['commit'][:12]}: {', '.join(missing)}")
    print(f"{name} at {config['commit'][:12]}: {len(config['paths'])} paths")


if __name__ == "__main__":
    pull("evidence")
