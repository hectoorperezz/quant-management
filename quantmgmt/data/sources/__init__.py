"""Fuentes de precios. Añadir una es crear un fichero en esta carpeta."""

import importlib
import pkgutil

from quantmgmt.data.sources.base import KINDS, SOURCES, Source

# Importar cada módulo registra sus fuentes
for _module in pkgutil.iter_modules(__path__):
    importlib.import_module(f"{__name__}.{_module.name}")


def get_source(name: str, **kwargs) -> Source:
    """Fuente registrada con ese nombre."""
    if name not in SOURCES:
        raise ValueError(f"No hay ninguna fuente llamada {name!r}. Disponibles: {sorted(SOURCES)}")
    return SOURCES[name](**kwargs)


__all__ = ["KINDS", "SOURCES", "Source", "get_source"]
