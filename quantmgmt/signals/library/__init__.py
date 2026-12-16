"""Nuestras señales, una por fichero. Añadir una es crear un fichero en esta carpeta."""

import importlib
import pkgutil

# Importar cada módulo registra sus señales
for _module in pkgutil.iter_modules(__path__):
    importlib.import_module(f"{__name__}.{_module.name}")
