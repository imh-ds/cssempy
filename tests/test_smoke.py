"""Smoke tests for the cssem package scaffold."""

import cssem


def test_version_defined() -> None:
    assert isinstance(cssem.__version__, str)
    assert cssem.__version__
