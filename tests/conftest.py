"""Shared test helpers.

Tests that read the real curves need the evidence checkout (`uv run python scripts/pull_evidence.py`); without
it they are skipped, so the rest of the suite runs offline. CI fetches it before running the tests.
"""
import pytest

from nbs_runtime.recipes import RECIPES_ROOT

requires_evidence = pytest.mark.skipif(
    not RECIPES_ROOT.is_dir(), reason="no evidence checkout: run scripts/pull_evidence.py")
