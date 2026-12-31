import copy
import datetime
import hashlib
import json
from typing import Any

import polars as pl
import pytest
import requests

import src.extractors.base as base_module
import src.extractors.macroeconomia_uvr_extractor as uvr_module
from src.extractors.macroeconomia_uvr_extractor import (
    MACROECONOMIA_UVR_FALLBACK_DATA,
    MacroeconomiaUvrExtractor,
    _extract_rows,
    _normalize,
)


def _payload() -> dict[str, Any]:
    """SDMX-JSON con la misma forma que devuelve BanRep (2026-12-29), recortado."""
    return copy.deepcopy(
        {
            "header": {"id": "test"},
            "dataSets": [
                {
                    "series": {
                        "0:0:0:0:0:0:0:0:0": {
                            "attributes": [0],
                            "observations": {
                                "0": ["422.8691", 0],
                                "1": ["422.9195", 0],
                                "2": ["422.9699", 0],
                            },
                        }
                    }
                }
            ],
            "structure": {
                "attributes": {"series": [{"id": "UNIT_MULT", "values": [{"id": "0"}]}]},
                "dimensions": {
                    "series": [
                        {"id": "REF_AREA", "values": [{"id": "COL"}]},
                        {"id": "FREQ", "values": [{"id": "D"}]},
                        {"id": "MEASURE", "values": [{"id": "RVU"}]},
                        {"id": "UNIT_MEASURE", "values": [{"id": "CRVU"}]},
                    ],
                    "observation": [
                        {
                            "id": "TIME_PERIOD",
                            "values": [
                                {"id": "2026-12-31"},
                                {"id": "2027-01-01"},
                                {"id": "2027-01-02"},
                            ],
                        }
                    ],
                },
            },
        }
    )


def test_extract_rows_joins_periods_and_values_by_position():
    assert _extract_rows(_payload()) == [
        {"fecha": "2026-12-31", "uvr": "422.8691"},
        {"fecha": "2027-01-01", "uvr": "422.9195"},
        {"fecha": "2027-01-02", "uvr": "422.9699"},
    ]


def test_extract_rows_uses_the_position_not_the_order_of_observations():
    payload = _payload()
    payload["dataSets"][0]["series"]["0:0:0:0:0:0:0:0:0"]["observations"] = {
        "2": ["422.9699", 0],
        "0": ["422.8691", 0],
    }
    assert _extract_rows(payload) == [
        {"fecha": "2027-01-02", "uvr": "422.9699"},
        {"fecha": "2026-12-31", "uvr": "422.8691"},
    ]


def test_extract_rows_rejects_a_percentage_change_series():
    # APC = variación porcentual anual: publicarla como `uvr` sería un error
    # silencioso, los números "parecen" válidos.
    payload = _payload()
    payload["structure"]["dimensions"]["series"][3]["values"] = [{"id": "APC"}]
    with pytest.raises(ValueError, match="UNIT_MEASURE"):
        _extract_rows(payload)


@pytest.mark.parametrize(
    "attributes",
    [
        [{"id": "UNIT_MULT", "values": [{"id": "3"}]}],  # miles de pesos
        [{"id": "DECIMALS", "values": [{"id": "4"}]}],  # sin UNIT_MULT
    ],
)
def test_extract_rows_rejects_an_unexpected_unit_multiplier(attributes):
    # El validador no lo notaría: toda la serie cambia de escala por igual.
    payload = _payload()
    payload["structure"]["attributes"]["series"] = attributes
    with pytest.raises(ValueError, match="UNIT_MULT"):
        _extract_rows(payload)


def test_extract_rows_rejects_unexpected_observation_dimensions():
    payload = _payload()
    payload["structure"]["dimensions"]["observation"][0]["id"] = "REF_AREA"
    with pytest.raises(ValueError, match="dimensiones de observación"):
        _extract_rows(payload)


@pytest.mark.parametrize("observation", ["422.8691", {"0": "422.8691"}])
def test_extract_rows_rejects_an_observation_that_is_not_a_list(observation):
    # "422.8691"[0] es "4": sin este control se publicaría 4.0 como UVR.
    payload = _payload()
    payload["dataSets"][0]["series"]["0:0:0:0:0:0:0:0:0"]["observations"]["0"] = observation
    with pytest.raises(TypeError, match="observación SDMX inesperada"):
        _extract_rows(payload)


def test_extract_rows_rejects_more_than_one_series():
    payload = _payload()
    series = payload["dataSets"][0]["series"]
    series["0:0:0:1:0:0:0:0:0"] = series["0:0:0:0:0:0:0:0:0"]
    with pytest.raises(ValueError):
        _extract_rows(payload)


def test_normalize_parses_types_and_sorts_by_fecha():
    df, skipped = _normalize(list(reversed(_extract_rows(_payload()))))
    assert skipped == 0
    assert df.schema == {"fecha": pl.Date, "uvr": pl.Float64}
    assert df.row(0) == (datetime.date(2026, 12, 31), 422.8691)
    assert df["fecha"].is_sorted()


def test_normalize_fallback_rows_parse_correctly():
    df, skipped = _normalize(MACROECONOMIA_UVR_FALLBACK_DATA)
    assert skipped == 0
    assert df.height == len(MACROECONOMIA_UVR_FALLBACK_DATA)
    assert df["fecha"].n_unique() == df.height
    assert df["uvr"].null_count() == 0


@pytest.mark.parametrize(
    "bad_row",
    [
        {"uvr": "422.8691"},
        {"fecha": "2026-12-31", "uvr": None},
        {"fecha": "2026-12-31", "uvr": ""},
        {"fecha": "2026-12-31", "uvr": "NaN"},
        {"fecha": "2026-12-31", "uvr": "inf"},
        {"fecha": "2026-13", "uvr": "422.8691"},
    ],
)
def test_normalize_skips_bad_rows_instead_of_raising(bad_row):
    df, skipped = _normalize([{"fecha": "2026-12-30", "uvr": "422.8187"}, bad_row])
    assert skipped == 1
    assert df.height == 1


def test_normalize_empty_input_returns_empty_frame_with_schema():
    df, skipped = _normalize([])
    assert df.height == 0
    assert skipped == 0
    assert df.schema["uvr"] == pl.Float64


def _isolate_paths(tmp_path, monkeypatch):
    for module in (base_module, uvr_module):
        monkeypatch.setattr(module, "RAW_DIR", tmp_path / "raw")
        monkeypatch.setattr(module, "STAGING_DIR", tmp_path / "staging")
    monkeypatch.setattr(uvr_module, "ROOT_DIR", tmp_path)


def test_extractor_dry_run_never_writes_staging(tmp_path, monkeypatch):
    _isolate_paths(tmp_path, monkeypatch)
    monkeypatch.setattr(uvr_module, "_fetch_payload", _payload)

    result = MacroeconomiaUvrExtractor().run(dry_run=True)

    assert result.dataset == "macroeconomia_uvr"
    assert result.source_mode == "live"
    assert result.dataframe.height == 3
    assert not (tmp_path / "staging" / "macroeconomia_uvr.csv").exists()
    assert not (tmp_path / "staging" / "macroeconomia_uvr.metadata.json").exists()


def test_fetch_writes_the_raw_snapshot_with_its_hash(tmp_path, monkeypatch):
    _isolate_paths(tmp_path, monkeypatch)
    monkeypatch.setattr(uvr_module, "_fetch_payload", _payload)

    result = MacroeconomiaUvrExtractor().fetch()

    assert result.raw_snapshot_path is not None
    raw_bytes = (tmp_path / result.raw_snapshot_path).read_bytes()
    assert json.loads(raw_bytes) == _payload()
    assert result.snapshot_hash == hashlib.sha256(raw_bytes).hexdigest()


def test_fetch_notes_report_few_rows_and_skipped_rows(tmp_path, monkeypatch):
    _isolate_paths(tmp_path, monkeypatch)
    payload = _payload()
    series = payload["dataSets"][0]["series"]["0:0:0:0:0:0:0:0:0"]
    series["observations"]["1"] = ["NaN", 0]
    monkeypatch.setattr(uvr_module, "_fetch_payload", lambda: payload)

    result = MacroeconomiaUvrExtractor().fetch()

    assert result.source_mode == "live"
    assert result.dataframe.height == 2
    assert any("solo 3 filas" in note for note in result.notes)
    assert any("1 filas se descartaron" in note for note in result.notes)


def test_fetch_asks_for_json_explicitly(tmp_path, monkeypatch):
    # Sin este header la API responde XML.
    _isolate_paths(tmp_path, monkeypatch)
    captured: dict[str, Any] = {}

    def _fake_get_json(url: str, **kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs, url=url)
        return _payload()

    monkeypatch.setattr(uvr_module, "get_json", _fake_get_json)
    assert MacroeconomiaUvrExtractor().fetch().source_mode == "live"
    assert captured["headers"] == {"Accept": "application/json"}
    assert captured["url"] == uvr_module.SOURCE_URL


@pytest.mark.parametrize(
    "error",
    [
        # Página HTML de mantenimiento con HTTP 200: el cuerpo no es JSON.
        requests.exceptions.JSONDecodeError("Expecting value", "<html>", 0),
        requests.ConnectionError("caída"),
        ValueError("JSON con forma inesperada"),
    ],
)
def test_fetch_falls_back_on_expected_source_failure(monkeypatch, error):
    def _fail() -> None:
        raise error

    monkeypatch.setattr(uvr_module, "_fetch_payload", _fail)
    result = MacroeconomiaUvrExtractor().fetch()
    assert result.source_mode == "fallback"
    assert result.dataframe.height > 0


def test_fetch_falls_back_when_an_observation_has_no_period(tmp_path, monkeypatch):
    _isolate_paths(tmp_path, monkeypatch)
    payload = _payload()
    payload["structure"]["dimensions"]["observation"][0]["values"].pop()
    monkeypatch.setattr(uvr_module, "_fetch_payload", lambda: payload)
    assert MacroeconomiaUvrExtractor().fetch().source_mode == "fallback"


@pytest.mark.parametrize("value", [["422.9195"], {"valor": "422.9195"}])
def test_fetch_falls_back_when_a_value_is_not_a_scalar(tmp_path, monkeypatch, value):
    _isolate_paths(tmp_path, monkeypatch)
    payload = _payload()
    series = payload["dataSets"][0]["series"]["0:0:0:0:0:0:0:0:0"]
    series["observations"]["1"] = [value, 0]
    monkeypatch.setattr(uvr_module, "_fetch_payload", lambda: payload)
    assert MacroeconomiaUvrExtractor().fetch().source_mode == "fallback"


@pytest.mark.parametrize(
    "series",
    [
        None,
        [{"observations": {"0": ["422.8691", 0]}}],
        {"0:0:0:0:0:0:0:0:0": {"observations": [["422.8691", 0]]}},
    ],
)
def test_fetch_falls_back_when_the_series_changes_shape(tmp_path, monkeypatch, series):
    # Con `.values()`/`.items()` esto sería un AttributeError, que no cae a fallback.
    _isolate_paths(tmp_path, monkeypatch)
    payload = _payload()
    payload["dataSets"][0]["series"] = series
    monkeypatch.setattr(uvr_module, "_fetch_payload", lambda: payload)
    assert MacroeconomiaUvrExtractor().fetch().source_mode == "fallback"


def test_fetch_propagates_unexpected_bugs_instead_of_hiding_as_fallback(monkeypatch):
    def _broken() -> None:
        raise AttributeError("bug de programación simulado, no una falla de red")

    monkeypatch.setattr(uvr_module, "_fetch_payload", _broken)
    with pytest.raises(AttributeError):
        MacroeconomiaUvrExtractor().fetch()
