"""Extractor de la Unidad de Valor Real (UVR), fuente Banco de la República.

Fuente primaria: API SDMX del Banco de la República, dataflow `DF_UVR` de la
agencia `BANREP.CIE`. Pública, sin registro ni token. Confirmado en vivo el
2026-12-29: 9877 filas, 2000-01-01 a 2027-01-15, un valor por día calendario,
sin huecos ni duplicados.

https://totoro.banrep.gov.co/sdmx/rest/data/BANREP.CIE,DF_UVR/COL.D.RVU.CRVU...../ALL/

Tres cosas que no son obvias de esta API:

- **La ruta vieja no sirve.** `/nsi-jax-ws/rest/...` (la que documenta la guía
  oficial de BanRep, v3.0 de agosto de 2025) responde HTTP 200 con una página
  HTML de "Sitio en Mantenimiento". Si la ruta actual llegara a hacer lo
  mismo, el cuerpo no parsea como JSON y el extractor cae a fallback.
- **El dataflow trae cinco series**, distinguidas por `UNIT_MEASURE`. Solo
  `CRVU` ("Colombian Peso per RVU") es el valor de la UVR; `APC`, `MPC`,
  `YTDPC` y `DPC` son variaciones porcentuales. La clave de la URL
  (`COL.D.RVU.CRVU.....`) pide solo esa, y `_check_series()` comprueba que la
  respuesta sea de verdad esa serie: publicar una variación como si fuera el
  valor en pesos sería un error silencioso. También comprueba que los valores
  vengan en pesos y no en miles (`UNIT_MULT`).
- **Sin `Accept: application/json` responde XML.** Los tipos SDMX con versión
  (`application/vnd.sdmx.data+json;version=1.0.0`) responden 406.

En SDMX-JSON las fechas y los valores vienen por separado, unidos por
posición: `observations["0"]` corresponde a la fecha en la posición 0 de la
dimensión `TIME_PERIOD`.

La serie incluye **fechas futuras** (hasta el fin del periodo 16-15 ya
certificado): el Banco publica la UVR por adelantado. No son proyecciones de este pipeline.

El host tiene protección anti-bot: pide todo en un solo request y no agregues
consultas exploratorias al build.

Se invoca siempre como módulo, nunca como script suelto:
`python -m src.extractors.macroeconomia_uvr_extractor` desde la raíz del
repo. Ver `.claude/rules/extractors.md` §6.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
from requests import RequestException

from src.extractors.base import (
    RAW_DIR,
    ROOT_DIR,
    STAGING_DIR,
    BaseExtractor,
    ExtractionResult,
    ReusePolicy,
    compute_sha256,
    ensure_staging_directories,
    write_raw_snapshot_atomic,
    write_staging_csv_atomic,
)
from src.extractors.http_utils import get_json

DATASET_NAME = "macroeconomia_uvr"
SOURCE_URL = (
    "https://totoro.banrep.gov.co/sdmx/rest/data/BANREP.CIE,DF_UVR/COL.D.RVU.CRVU...../ALL/"
)
SOURCE_NAME = "Banco de la República — Unidad de Valor Real (UVR), API SDMX"

FETCH_HEADERS = {"Accept": "application/json"}
# El histórico completo pesa ~2 MB y tardó ~11 s (2026-12-29).
FETCH_TIMEOUT_SECONDS = 90
EXPECTED_MIN_ROWS = 9_500

# Dimensiones que identifican la serie del valor en pesos dentro de DF_UVR.
EXPECTED_SERIES = {"REF_AREA": "COL", "FREQ": "D", "MEASURE": "RVU", "UNIT_MEASURE": "CRVU"}
# Multiplicador (potencia de 10) de los valores: 0 = pesos, 3 = miles de pesos.
# Si cambiara, toda la serie cambiaría de escala sin ningún salto entre días.
EXPECTED_UNIT_MULT = "0"

REUSE_POLICY = ReusePolicy(
    status="public-api-review-terms",
    license="Sin licencia abierta explícita — aviso legal del Banco de la República",
    license_url="https://www.banrep.gov.co/es/aviso-legal",
    attribution_required=True,
    redistribution_ok=True,
    summary=(
        "Dato estatal público de la API SDMX del Banco de la República. Su "
        "aviso legal, que cubre expresamente lo expuesto por SDMX, permite "
        "reproducir y divulgar libremente la información estadística siempre "
        "que no se altere su contenido, se indique la fuente y se mencione la "
        "fecha de consulta (ver refreshed_at_utc). No declara Creative "
        "Commons, y prohíbe el uso comercial o promocional de los contenidos "
        "del sitio sin autorización previa del Banco, sin aclarar si eso cubre "
        "la información estadística: confirmar con el Banco antes de un uso "
        "comercial. Ver docs/licenses/data_licenses.md."
    ),
)

# Qué cae a fallback: problemas de la FUENTE (red caída, HTTP 4xx/5xx tras
# reintentos, página HTML en vez de JSON, SDMX-JSON con forma inesperada —
# incluida una observación que apunta a una fecha inexistente, IndexError, o
# un valor que es una lista u objeto, ComputeError de Polars).
# Un bug de programación real debe reventar. Ver `.claude/rules/extractors.md` §1.
EXPECTED_FETCH_FAILURES: tuple[type[Exception], ...] = (
    RequestException,
    KeyError,
    IndexError,
    ValueError,
    TypeError,
    pl.exceptions.ComputeError,
)

# Fallback mínimo para desarrollo offline / CI sin red. NUNCA se publica.
# Filas reales observadas en la fuente (2026-12-29).
MACROECONOMIA_UVR_FALLBACK_DATA: list[dict[str, Any]] = [
    {"fecha": "2026-12-28", "uvr": "422.718"},
    {"fecha": "2026-12-29", "uvr": "422.7683"},
    {"fecha": "2026-12-30", "uvr": "422.8187"},
    {"fecha": "2026-12-31", "uvr": "422.8691"},
    {"fecha": "2027-01-01", "uvr": "422.9195"},
    {"fecha": "2027-01-02", "uvr": "422.9699"},
]


def _check_series(structure: dict[str, Any]) -> None:
    """Lanza ValueError si la respuesta no es la serie diaria de la UVR en
    pesos (`EXPECTED_SERIES`, `EXPECTED_UNIT_MULT`), organizada solo por fecha;
    KeyError/TypeError si a la estructura le falta una clave o cambió de forma."""
    dimensions = structure["dimensions"]
    found = {dim["id"]: [value["id"] for value in dim["values"]] for dim in dimensions["series"]}
    for dimension, expected in EXPECTED_SERIES.items():
        if found.get(dimension) != [expected]:
            raise ValueError(
                f"serie SDMX inesperada: {dimension}={found.get(dimension)}, "
                f"se esperaba solo '{expected}'"
            )

    attributes = structure["attributes"]["series"]
    unit_mult = [
        value["id"] for attr in attributes if attr["id"] == "UNIT_MULT" for value in attr["values"]
    ]
    if unit_mult != [EXPECTED_UNIT_MULT]:
        raise ValueError(
            f"escala SDMX inesperada: UNIT_MULT={unit_mult}, "
            f"se esperaba solo '{EXPECTED_UNIT_MULT}'"
        )

    observation_dimensions = [dim["id"] for dim in dimensions["observation"]]
    if observation_dimensions != ["TIME_PERIOD"]:
        raise ValueError(f"dimensiones de observación inesperadas: {observation_dimensions}")


def _extract_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Une fechas y valores del SDMX-JSON en una lista de filas.

    Lanza (KeyError/IndexError/ValueError/TypeError) si la respuesta no trae
    exactamente la serie esperada: no hay fila "aprovechable" si no se sabe
    qué serie es.
    """
    structure = payload["structure"]
    _check_series(structure)
    periods = [value["id"] for value in structure["dimensions"]["observation"][0]["values"]]

    # Lectura por clave a propósito: si `series` u `observations` dejan de ser
    # objetos, lanza TypeError (cae a fallback) y no AttributeError.
    (data_set,) = payload["dataSets"]
    (series_key,) = data_set["series"]
    observations = data_set["series"][series_key]["observations"]
    # Sin Polars en esta comprobación: el JSON es anidado y cada observación
    # mezcla tipos (["422.8", 0]). Las columnas se arman en `_normalize()`.
    rows: list[dict[str, Any]] = []
    for position in observations:
        observation = observations[position]
        # Si fuera un texto, `[0]` tomaría su primer carácter ("422.8" -> "4").
        if not isinstance(observation, list):
            raise TypeError(f"observación SDMX inesperada: {observation!r}")
        rows.append({"fecha": periods[int(position)], "uvr": observation[0]})
    return rows


def _normalize(rows: list[dict[str, Any]]) -> tuple[pl.DataFrame, int]:
    """Convierte las filas a `fecha` (Date) y `uvr` (Float64), y descarta,
    contándolas, las que no tienen fecha o valor, o no parsean. Trabaja por
    columnas: `strict=False` deja en nulo lo que no parsea, y `is_finite()`
    descarta NaN e infinito."""
    df = pl.DataFrame(rows, schema={"fecha": pl.String, "uvr": pl.String}).with_columns(
        pl.col("fecha").str.to_date("%Y-%m-%d", strict=False),
        pl.col("uvr").cast(pl.Float64, strict=False),
    )
    valid = df.filter(pl.col("fecha").is_not_null() & pl.col("uvr").is_finite())
    return valid.sort("fecha"), df.height - valid.height


def _fetch_payload() -> dict[str, Any]:
    payload: dict[str, Any] = get_json(
        SOURCE_URL, headers=FETCH_HEADERS, timeout=FETCH_TIMEOUT_SECONDS
    )
    return payload


class MacroeconomiaUvrExtractor(BaseExtractor):
    @property
    def dataset_name(self) -> str:
        return DATASET_NAME

    def fetch(self, **kwargs: Any) -> ExtractionResult:
        notes: list[str] = []
        try:
            payload = _fetch_payload()
            rows = _extract_rows(payload)
            if len(rows) < EXPECTED_MIN_ROWS:
                notes.append(
                    f"La fuente devolvió solo {len(rows)} filas, menos de las "
                    f"{EXPECTED_MIN_ROWS} esperadas como mínimo."
                )
            df, skipped = _normalize(rows)
            if skipped > 0:
                notes.append(
                    f"{skipped} filas se descartaron durante la normalización por "
                    "faltarles un campo indispensable o no parsear (fecha/valor)."
                )

            ensure_staging_directories()
            timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            raw_path = RAW_DIR / f"macroeconomia_uvr_{timestamp}.json"
            raw_bytes = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
            write_raw_snapshot_atomic(raw_path, raw_bytes)

            return ExtractionResult(
                dataset=DATASET_NAME,
                dataframe=df,
                source_name=SOURCE_NAME,
                source_url=SOURCE_URL,
                source_mode="live",
                source_detail=(
                    "API SDMX de BanRep (SDMX-JSON), dataflow BANREP.CIE,DF_UVR, "
                    "serie UNIT_MEASURE=CRVU, histórico completo en un solo request"
                ),
                reuse_policy=REUSE_POLICY,
                raw_snapshot_path=str(raw_path.relative_to(ROOT_DIR)),
                snapshot_hash=compute_sha256(raw_bytes),
                notes=notes,
            )
        except EXPECTED_FETCH_FAILURES as exc:
            df, _skipped = _normalize(MACROECONOMIA_UVR_FALLBACK_DATA)
            return ExtractionResult(
                dataset=DATASET_NAME,
                dataframe=df,
                source_name=SOURCE_NAME,
                source_url=SOURCE_URL,
                source_mode="fallback",
                source_detail=f"fallback embebido tras fallo de fetch en vivo: {exc!r}",
                reuse_policy=REUSE_POLICY,
                notes=[
                    "source_mode=fallback: dataset de muestra para desarrollo offline, "
                    "NO se publica."
                ],
            )

    def write_staging(self, result: ExtractionResult) -> Path:
        ensure_staging_directories()
        csv_path = STAGING_DIR / "macroeconomia_uvr.csv"
        metadata_path = STAGING_DIR / "macroeconomia_uvr.metadata.json"
        return write_staging_csv_atomic(
            result.dataframe, csv_path, metadata_path, result.to_staging_metadata()
        )


if __name__ == "__main__":
    extractor = MacroeconomiaUvrExtractor()
    outcome = extractor.run()
    print(f"[{DATASET_NAME}] source_mode={outcome.source_mode} rows={outcome.dataframe.height}")
