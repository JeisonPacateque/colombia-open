"""Validaciones del dominio macroeconomía: TRM (Superintendencia Financiera)
y UVR (Banco de la República)."""

from __future__ import annotations

from datetime import date
from typing import Any

import polars as pl

from ._constants import (
    EXPECTED_MACROECONOMIA_TRM_MIN_COUNT,
    EXPECTED_MACROECONOMIA_UVR_MIN_COUNT,
    MACROECONOMIA_UVR_MAX_DAILY_CHANGE,
)
from ._helpers import duplicate_count, missing_columns
from .result import ValidationResult

_REQUIRED_COLUMNS = ["fecha", "vigente_hasta", "trm"]
_UVR_REQUIRED_COLUMNS = ["fecha", "uvr"]


def validate_macroeconomia_trm(
    df: pl.DataFrame,
    metadata: dict[str, Any] | None = None,
    *,
    references: dict[str, set[str]] | None = None,
) -> ValidationResult:
    # `references` no aplica (serie nacional, sin dimensión territorial) —
    # se acepta solo para que el dispatch genérico de core.py llame a todo
    # validador con la misma firma.
    del references
    errors: list[str] = []
    warnings: list[str] = []

    missing = missing_columns(df, _REQUIRED_COLUMNS)
    if missing:
        return ValidationResult(
            dataset="macroeconomia_trm",
            status="error",
            record_count=df.height,
            errors=[f"faltan columnas requeridas: {missing}"],
            warnings=[],
        )

    if df.height == 0:
        errors.append("dataset vacío")

    dupes = duplicate_count(df, "fecha")
    if dupes > 0:
        errors.append(f"fecha debe ser única, se encontraron {dupes} duplicados")

    null_trm = int(df["trm"].null_count())
    if null_trm > 0:
        errors.append(f"trm es nulo en {null_trm} filas")
    non_positive = int((df["trm"].fill_null(1) <= 0).sum())
    if non_positive > 0:
        errors.append(f"trm debe ser > 0, {non_positive} filas no cumplen")

    inverted = int((df["vigente_hasta"] < df["fecha"]).sum())
    if inverted > 0:
        errors.append(f"vigente_hasta es anterior a fecha en {inverted} filas")

    if (
        metadata
        and metadata.get("source_mode") == "live"
        and df.height < EXPECTED_MACROECONOMIA_TRM_MIN_COUNT
    ):
        errors.append(
            f"dataset en vivo luce incompleto: {df.height} filas, se esperaban "
            f"al menos {EXPECTED_MACROECONOMIA_TRM_MIN_COUNT}"
        )

    if metadata and metadata.get("source_mode") == "fallback":
        warnings.append("source_mode=fallback: cobertura limitada por diseño, no se publica")

    return ValidationResult(
        dataset="macroeconomia_trm",
        status="error" if errors else "ok",
        record_count=df.height,
        errors=errors,
        warnings=warnings,
    )


def validate_macroeconomia_uvr(
    df: pl.DataFrame,
    metadata: dict[str, Any] | None = None,
    *,
    references: dict[str, set[str]] | None = None,
) -> ValidationResult:
    # `references` no se usa (serie nacional): se acepta porque core.py llama a
    # todos los validadores con la misma firma.
    errors: list[str] = []
    warnings: list[str] = []

    missing = missing_columns(df, _UVR_REQUIRED_COLUMNS)
    if missing:
        return ValidationResult(
            dataset="macroeconomia_uvr",
            status="error",
            record_count=df.height,
            errors=[f"faltan columnas requeridas: {missing}"],
            warnings=[],
        )

    if df.height == 0:
        errors.append("dataset vacío")

    if df.schema["fecha"] != pl.Date or not df.schema["uvr"].is_numeric():
        errors.append(
            f"tipos inesperados: fecha={df.schema['fecha']} (se espera Date), "
            f"uvr={df.schema['uvr']} (se espera numérico)"
        )
        return ValidationResult(
            dataset="macroeconomia_uvr",
            status="error",
            record_count=df.height,
            errors=errors,
            warnings=[],
        )

    null_fecha = int(df["fecha"].null_count())
    if null_fecha > 0:
        errors.append(f"fecha es nula en {null_fecha} filas")

    dupes = duplicate_count(df, "fecha")
    if dupes > 0:
        errors.append(f"fecha debe ser única, se encontraron {dupes} duplicados")

    null_uvr = int(df["uvr"].null_count())
    if null_uvr > 0:
        errors.append(f"uvr es nulo en {null_uvr} filas")
    # NaN e infinito no cuentan como nulos ni fallan `<= 0`: se revisan aparte.
    not_finite = int((~df["uvr"].cast(pl.Float64).is_finite()).sum())
    if not_finite > 0:
        errors.append(f"uvr no es un número finito en {not_finite} filas")
    non_positive = int((df["uvr"].fill_null(1) <= 0).sum())
    if non_positive > 0:
        errors.append(f"uvr debe ser > 0, {non_positive} filas no cumplen")

    # Huecos y saltos son warning, no error: no invalidan las filas presentes,
    # pero la serie es de un valor por día calendario y varía muy poco a
    # diario. Una baja NO es un problema (ocurre con inflación mensual
    # negativa), ni lo es una fecha futura (la UVR se certifica por adelantado).
    if df.height > 1 and not errors:
        ordered = df.sort("fecha")
        steps = ordered["fecha"].diff().dt.total_days().drop_nulls()
        missing_days = int((steps - 1).sum())
        if missing_days > 0:
            warnings.append(
                f"a la serie diaria le faltan {missing_days} días, "
                f"en {int((steps > 1).sum())} huecos"
            )
        jumps = int((ordered["uvr"].pct_change().abs() > MACROECONOMIA_UVR_MAX_DAILY_CHANGE).sum())
        if jumps > 0:
            warnings.append(
                f"uvr varía más de {MACROECONOMIA_UVR_MAX_DAILY_CHANGE:.1%} entre fechas "
                f"consecutivas en {jumps} casos"
            )

    if (
        metadata
        and metadata.get("source_mode") == "live"
        and df.height < EXPECTED_MACROECONOMIA_UVR_MIN_COUNT
    ):
        errors.append(
            f"dataset en vivo luce incompleto: {df.height} filas, se esperaban "
            f"al menos {EXPECTED_MACROECONOMIA_UVR_MIN_COUNT}"
        )

    # El Banco publica por adelantado: una serie que ya terminó cuando se
    # descargó apunta a una fuente congelada.
    refreshed_at = str(metadata.get("refreshed_at_utc") or "")[:10] if metadata else ""
    last_date = df["fecha"].max()
    if (
        metadata
        and metadata.get("source_mode") == "live"
        and refreshed_at
        and isinstance(last_date, date)
        and last_date.isoformat() < refreshed_at
    ):
        warnings.append(
            f"la serie termina el {last_date}, antes de la descarga ({refreshed_at}): "
            "la fuente puede estar congelada"
        )

    if metadata and metadata.get("source_mode") == "fallback":
        warnings.append("source_mode=fallback: cobertura limitada por diseño, no se publica")

    return ValidationResult(
        dataset="macroeconomia_uvr",
        status="error" if errors else "ok",
        record_count=df.height,
        errors=errors,
        warnings=warnings,
    )
