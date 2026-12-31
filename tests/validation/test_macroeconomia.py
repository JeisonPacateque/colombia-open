import datetime

import polars as pl
import pytest

from src.validation import validate_macroeconomia_trm, validate_macroeconomia_uvr
from src.validation._constants import EXPECTED_MACROECONOMIA_UVR_MIN_COUNT


def _trm_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "fecha": [
                datetime.date(2026, 10, 20),
                datetime.date(2026, 10, 21),
                datetime.date(2026, 10, 22),
            ],
            "vigente_hasta": [
                datetime.date(2026, 10, 20),
                datetime.date(2026, 10, 21),
                datetime.date(2026, 10, 22),
            ],
            "trm": [3156.32, 3163.76, 3191.47],
        }
    )


def test_validate_trm_ok():
    result = validate_macroeconomia_trm(_trm_df())
    assert result.status == "ok"
    assert result.record_count == 3
    assert result.errors == []
    assert result.warnings == []


def test_validate_trm_detects_duplicate_fecha():
    df = pl.concat([_trm_df(), _trm_df().head(1)])
    result = validate_macroeconomia_trm(df)
    assert result.status == "error"
    assert any("única" in e for e in result.errors)


def test_validate_trm_detects_non_positive_trm():
    df = _trm_df().with_columns(pl.Series("trm", [3156.32, 0.0, -1.0]))
    result = validate_macroeconomia_trm(df)
    assert result.status == "error"
    assert any("> 0" in e for e in result.errors)


def test_validate_trm_detects_inverted_vigencia_range():
    df = _trm_df().with_columns(
        pl.Series(
            "vigente_hasta",
            [datetime.date(2026, 10, 19), datetime.date(2026, 10, 21), datetime.date(2026, 10, 22)],
        )
    )
    result = validate_macroeconomia_trm(df)
    assert result.status == "error"
    assert any("anterior a fecha" in e for e in result.errors)


def test_validate_trm_empty_dataframe_is_error_not_traceback():
    result = validate_macroeconomia_trm(_trm_df().clear())
    assert result.status == "error"
    assert any("vacío" in e for e in result.errors)


def test_validate_trm_missing_columns_is_error_not_traceback():
    result = validate_macroeconomia_trm(pl.DataFrame({"fecha": []}))
    assert result.status == "error"
    assert any("faltan columnas" in e for e in result.errors)


def test_validate_trm_live_with_too_few_rows_is_error():
    result = validate_macroeconomia_trm(_trm_df(), {"source_mode": "live"})
    assert result.status == "error"
    assert any("incompleto" in e for e in result.errors)


def test_validate_trm_fallback_adds_warning():
    result = validate_macroeconomia_trm(_trm_df(), {"source_mode": "fallback"})
    assert result.status == "ok"
    assert any("fallback" in w for w in result.warnings)


def _uvr_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "fecha": [
                datetime.date(2026, 12, 31),
                datetime.date(2027, 1, 1),
                datetime.date(2027, 1, 2),
            ],
            "uvr": [422.8691, 422.9195, 422.9699],
        }
    )


def _daily_uvr_df(days: int) -> pl.DataFrame:
    start = datetime.date(2000, 1, 1)
    return pl.DataFrame(
        {
            "fecha": [start + datetime.timedelta(days=n) for n in range(days)],
            "uvr": [100.0 + n * 0.01 for n in range(days)],
        }
    )


def test_validate_uvr_ok():
    result = validate_macroeconomia_uvr(_uvr_df())
    assert result.status == "ok"
    assert result.dataset == "macroeconomia_uvr"
    assert result.record_count == 3
    assert result.errors == []
    assert result.warnings == []


def test_validate_uvr_accepts_future_dates_and_small_decreases():
    # La UVR se certifica por adelantado, y baja con inflación mensual negativa.
    df = pl.DataFrame(
        {
            "fecha": [datetime.date(2999, 1, 1), datetime.date(2999, 1, 2)],
            "uvr": [275.4344, 275.4005],
        }
    )
    result = validate_macroeconomia_uvr(df)
    assert result.status == "ok"
    assert result.warnings == []


def test_validate_uvr_detects_duplicate_fecha():
    df = pl.concat([_uvr_df(), _uvr_df().head(1)])
    result = validate_macroeconomia_uvr(df)
    assert result.status == "error"
    assert any("única" in e for e in result.errors)


def test_validate_uvr_detects_non_positive_and_null_values():
    result = validate_macroeconomia_uvr(
        pl.concat(
            [_uvr_df(), _uvr_df().tail(1).with_columns(fecha=datetime.date(2027, 1, 3))]
        ).with_columns(pl.Series("uvr", [422.8691, 0.0, -1.0, None]))
    )
    assert result.status == "error"
    assert any("> 0, 2 filas" in e for e in result.errors)
    assert any("uvr es nulo" in e for e in result.errors)


def test_validate_uvr_detects_null_fecha():
    df = _uvr_df().with_columns(
        pl.Series("fecha", [datetime.date(2026, 12, 31), datetime.date(2027, 1, 1), None])
    )
    result = validate_macroeconomia_uvr(df)
    assert result.status == "error"
    assert any("fecha es nula" in e for e in result.errors)


def test_validate_uvr_warns_about_gaps_in_the_daily_series():
    result = validate_macroeconomia_uvr(_uvr_df()[[0, 2]])
    assert result.status == "ok"
    assert any("faltan 1 días, en 1 huecos" in w for w in result.warnings)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_validate_uvr_detects_non_finite_values(value):
    df = _uvr_df().with_columns(pl.Series("uvr", [422.8691, value, 422.9699]))
    result = validate_macroeconomia_uvr(df)
    assert result.status == "error"
    assert any("finito" in e for e in result.errors)


@pytest.mark.parametrize("column", ["fecha", "uvr"])
def test_validate_uvr_wrong_types_is_error_not_traceback(column):
    result = validate_macroeconomia_uvr(_uvr_df().with_columns(pl.col(column).cast(pl.String)))
    assert result.status == "error"
    assert any("tipos inesperados" in e for e in result.errors)


def test_validate_uvr_warns_when_the_source_looks_frozen():
    def _warnings(refreshed: str) -> list[str]:
        metadata = {"source_mode": "live", "refreshed_at_utc": refreshed}
        return validate_macroeconomia_uvr(_uvr_df(), metadata).warnings

    assert any("congelada" in w for w in _warnings("2027-01-03T00:00:00+00:00"))
    assert not any("congelada" in w for w in _warnings("2027-01-02T00:00:00+00:00"))


def test_validate_uvr_warns_about_implausible_daily_jump():
    df = _uvr_df().with_columns(pl.Series("uvr", [422.8691, 42.29195, 422.9699]))
    result = validate_macroeconomia_uvr(df)
    assert result.status == "ok"
    assert any("varía más de" in w for w in result.warnings)


def test_validate_uvr_empty_dataframe_is_error_not_traceback():
    result = validate_macroeconomia_uvr(_uvr_df().clear())
    assert result.status == "error"
    assert any("vacío" in e for e in result.errors)


def test_validate_uvr_missing_columns_is_error_not_traceback():
    result = validate_macroeconomia_uvr(pl.DataFrame({"fecha": []}))
    assert result.status == "error"
    assert any("faltan columnas" in e for e in result.errors)


def test_validate_uvr_live_with_the_full_history_is_ok():
    # Tamaño real de la serie (2026-12-29), escrito a mano: si el mínimo
    # subiera por encima, este test debe fallar antes que el build.
    df = _daily_uvr_df(9_877)
    metadata = {"source_mode": "live", "refreshed_at_utc": "2026-12-29T00:00:00+00:00"}
    result = validate_macroeconomia_uvr(df, metadata)
    assert result.status == "ok"
    assert result.errors == []
    assert result.warnings == []


def test_validate_uvr_live_minimum_count_is_inclusive():
    metadata = {"source_mode": "live"}
    minimum = _daily_uvr_df(EXPECTED_MACROECONOMIA_UVR_MIN_COUNT)
    assert validate_macroeconomia_uvr(minimum, metadata).status == "ok"
    assert validate_macroeconomia_uvr(minimum.head(-1), metadata).status == "error"


def test_validate_uvr_live_with_too_few_rows_is_error():
    result = validate_macroeconomia_uvr(_uvr_df(), {"source_mode": "live"})
    assert result.status == "error"
    assert any("incompleto" in e for e in result.errors)


def test_validate_uvr_fallback_adds_warning():
    result = validate_macroeconomia_uvr(_uvr_df(), {"source_mode": "fallback"})
    assert result.status == "ok"
    assert any("fallback" in w for w in result.warnings)
