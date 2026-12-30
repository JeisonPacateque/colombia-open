import polars as pl
import pytest

from src.validation import validate_salud_talento_humano


def _df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "cod_dpto": ["05", "11", "76"],
            "nombre_dpto": ["Antioquia", "Bogotá, D.C.", "Valle del Cauca"],
            "cod_mpio": ["05001", "11001", "76001"],
            "nombre_mpio": ["Medellín", "Bogotá, D.C.", "Cali"],
            "tipo_programa": ["UNIVERSITARIA", "UNIVERSITARIA", "MAESTRÍA"],
            "cod_perfil": ["P07", "P07", "MA99"],
            "perfil_profesional": ["MEDICINA", "MEDICINA", "MAESTRÍA"],
            "anio": [2025, 2025, 2011],
            "numero_registros": [16475, 36755, 131],
        }
    )


def test_ok():
    result = validate_salud_talento_humano(_df())
    assert result.status == "ok"
    assert result.record_count == 3
    assert result.errors == []
    assert result.warnings == []


def test_detects_duplicate_primary_key():
    result = validate_salud_talento_humano(pl.concat([_df(), _df().head(1)]))
    assert result.status == "error"
    assert any("clave primaria" in e for e in result.errors)


@pytest.mark.parametrize(
    ("column", "values", "message"),
    [
        ("cod_dpto", ["5", "11", "76"], "cod_dpto debe tener 2 dígitos"),
        ("cod_mpio", ["5001", "11001", "76001"], "cod_mpio debe tener 5 dígitos"),
        ("cod_dpto", ["99", "11", "76"], "no empieza por su cod_dpto"),
        ("numero_registros", [16475, -1, 131], "no puede ser negativo"),
        ("numero_registros", [16475, None, 131], "es nulo en 1 filas"),
    ],
)
def test_detects_invalid_values(column, values, message):
    result = validate_salud_talento_humano(_df().with_columns(pl.Series(column, values)))
    assert result.status == "error"
    assert any(message in e for e in result.errors)


def test_zero_records_is_valid():
    df = _df().with_columns(pl.Series("numero_registros", [16475, 0, 131]))
    assert validate_salud_talento_humano(df).status == "ok"


@pytest.mark.parametrize("anio", [2010, 2026])
def test_warns_on_year_outside_known_series(anio):
    df = _df().with_columns(pl.Series("anio", [2025, 2025, anio]))
    result = validate_salud_talento_humano(df)
    assert result.status == "ok"
    assert any("1 filas con anio fuera de" in w for w in result.warnings)


def test_empty_dataframe_is_error_not_traceback():
    result = validate_salud_talento_humano(_df().clear())
    assert result.status == "error"
    assert any("vacío" in e for e in result.errors)


def test_missing_columns_is_error_not_traceback():
    result = validate_salud_talento_humano(pl.DataFrame({"cod_dpto": []}))
    assert result.status == "error"
    assert any("faltan columnas" in e for e in result.errors)


def test_live_with_too_few_rows_is_error():
    result = validate_salud_talento_humano(_df(), {"source_mode": "live"})
    assert result.status == "error"
    assert any("incompleto" in e for e in result.errors)


def test_fallback_adds_warning():
    result = validate_salud_talento_humano(_df(), {"source_mode": "fallback"})
    assert result.status == "ok"
    assert any("fallback" in w for w in result.warnings)


def test_reports_unknown_mpio_as_warning():
    result = validate_salud_talento_humano(_df(), references={"cod_mpio": {"05001", "11001"}})
    assert result.status == "ok"
    assert any("cod_mpio que no existe" in w for w in result.warnings)
