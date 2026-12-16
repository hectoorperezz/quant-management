"""Caché de precios: en data/cache/<fuente>/, un parquet por activo con sus tres precios
y un _meta.json con el intervalo pedido de cada uno."""

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd

CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "cache"
OVERLAP = pd.Timedelta(days=7)   # Días guardados que se vuelven a pedir para empalmar

# Descarga de una fuente: (tickers, desde, hasta) -> {tipo de precio: fechas × tickers}
Download = Callable[[list[str], pd.Timestamp, pd.Timestamp], dict[str, pd.DataFrame]]


def load_cached(
    folder: Path, download: Download, tickers: Sequence[str], start: str, end: str | None, kind: str
) -> pd.DataFrame:
    """Precios de start a end; a la fuente solo se le pide lo que no está guardado."""
    start, end = pd.Timestamp(start), _closed(end)
    _fill(folder, download, tickers, start, end)
    return pd.concat([_read(folder, t)[kind].rename(t) for t in tickers], axis=1, sort=True).loc[start:end]


def _fill(folder: Path, download: Download, tickers: Sequence[str], start: pd.Timestamp, end: pd.Timestamp) -> None:
    """Descarga y guarda lo que falta de cada activo entre start y end."""
    meta = _read_meta(folder)
    new = [t for t in tickers if t not in meta]
    before = [t for t in tickers if t in meta and start < meta[t]["start"]]
    after = [t for t in tickers if t in meta and end > meta[t]["end"]]
    if new:
        _complete(folder, meta, download, new, start, end)
    if before:
        _complete(folder, meta, download, before, start, max(meta[t]["start"] for t in before) + OVERLAP)
    if after:
        _complete(folder, meta, download, after, min(meta[t]["end"] for t in after) - OVERLAP, end)
    if new or before or after:
        _write_meta(folder, meta)


def update_cached(folder: Path, download: Download) -> None:
    """Trae las sesiones nuevas de todos los activos guardados."""
    meta = _read_meta(folder)
    if meta:
        start = max(m["start"] for m in meta.values())   # Sin pedir nada hacia atrás
        _fill(folder, download, list(meta), start, _closed(None))


def _complete(folder: Path, meta: dict, download: Download, tickers: list[str], since: pd.Timestamp, until: pd.Timestamp) -> None:
    """Descarga los tres precios de since a until y los junta con lo guardado."""
    fresh = download(tickers, since, until)
    now = pd.Timestamp.now().isoformat(timespec="seconds")
    folder.mkdir(parents=True, exist_ok=True)
    for t in tickers:
        prices = pd.DataFrame({kind: fresh[kind][t] for kind in fresh}).dropna(how="all")
        if t in meta:
            prices = _splice(_read(folder, t), prices)
        prices.to_parquet(folder / f"{t}.parquet")
        old = meta.get(t, {"start": since, "end": until, "downloaded": now})
        meta[t] = old | {"start": min(old["start"], since), "end": max(old["end"], until), "updated": now}


def _splice(cached: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Junta lo guardado y lo nuevo, que manda en los días comunes.

    Un dividendo o un split entre descargas cambia la base de los ajustados, así que lo nuevo
    se escala para coincidir con lo guardado en el día común más alejado de los días nuevos,
    el que menos puede haber revisado la fuente. El precio negociado no tiene base: no se escala.
    """
    forward = new.index.max() > cached.index.max()
    ratio = {}
    for kind in new.columns:
        common = cached[kind].dropna().index.intersection(new[kind].dropna().index)
        if kind == "close" or not len(common):
            ratio[kind] = 1.0
        else:
            anchor = common[0] if forward else common[-1]
            ratio[kind] = cached[kind][anchor] / new[kind][anchor]
    return (new * pd.Series(ratio)).combine_first(cached)


def _closed(end: str | None) -> pd.Timestamp:
    """Fecha final pedida, como mucho la de ayer en Nueva York: la sesión de hoy aún no ha cerrado."""
    yesterday = pd.Timestamp.now("America/New_York").normalize().tz_localize(None) - pd.Timedelta(days=1)
    return yesterday if end is None else min(pd.Timestamp(end), yesterday)


def _read(folder: Path, ticker: str) -> pd.DataFrame:
    return pd.read_parquet(folder / f"{ticker}.parquet")


def _read_meta(folder: Path) -> dict:
    path = folder / "_meta.json"
    if not path.exists():
        return {}
    tickers = json.loads(path.read_text())["tickers"]
    return {t: m | {"start": pd.Timestamp(m["start"]), "end": pd.Timestamp(m["end"])} for t, m in tickers.items()}


def _write_meta(folder: Path, meta: dict) -> None:
    tickers = {t: m | {"start": f"{m['start']:%Y-%m-%d}", "end": f"{m['end']:%Y-%m-%d}"} for t, m in meta.items()}
    content = {"source": folder.name, "tickers": tickers}
    (folder / "_meta.json").write_text(json.dumps(content, indent=1, ensure_ascii=False))
