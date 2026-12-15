"""Configuración común de las pruebas."""

import pytest

from quantmgmt.data.sources import Source


@pytest.fixture(autouse=True)
def temporary_cache(tmp_path, monkeypatch):
    """Cada prueba usa una caché vacía y temporal, no la de data/cache/."""
    monkeypatch.setattr(Source, "cache_dir", tmp_path)
