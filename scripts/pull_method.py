"""Fetch the method files listed in config/method.toml into ./method.

  uv run python scripts/pull_method.py

They hold what the opportunity classes need and the runtime does not copy: the poverty value of each
survey area and the income group of each country. Run it again after changing anything in the config.
"""
from pull_evidence import pull

if __name__ == "__main__":
    pull("method")
