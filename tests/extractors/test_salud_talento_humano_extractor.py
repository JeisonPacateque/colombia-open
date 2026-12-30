import json
from typing import Any

import polars as pl
import pytest

import src.extractors.base as base_module
import src.extractors.salud_talento_humano_extractor as module
from src.extractors.salud_talento_humano_extractor import (
    FALLBACK_DATA,
    SaludTalentoHumanoExtractor,
    _normalize,
)


def _row(**overrides: str) -> dict[str, str]:
    row = {
        "ano_inscripcion": "2020",
        "tipo_programa": "AUXILIAR",
        "perfil_profesional": "AUXILIAR EN ENFERMERÍA",
        "codigo_perfil": "A02",
        "codigo_divipola_municipio": "5120",
        "departamentoresidencia": "Antioquia",
        "municipioresidencia": "Cáceres",
        "numeroregistros": "53",
    }
    row.update(overrides)
    return row


@pytest.fixture
def data_dirs(tmp_path, monkeypatch):
    for target in (base_module, module):
        monkeypatch.setattr(target, "RAW_DIR", tmp_path / "raw")
        monkeypatch.setattr(target, "STAGING_DIR", tmp_path / "staging")
    monkeypatch.setattr(module, "ROOT_DIR", tmp_path)
    return tmp_path


def _serve(monkeypatch, payload: Any) -> None:
    monkeypatch.setattr(module, "get_json", lambda *args, **kwargs: payload)


def test_normalize_restores_leading_zero_and_derives_department():
    df, skipped = _normalize([_row()])
    assert skipped == 0
    assert df.row(0, named=True) == {
        "cod_dpto": "05",
        "nombre_dpto": "Antioquia",
        "cod_mpio": "05120",
        "nombre_mpio": "Cáceres",
        "tipo_programa": "AUXILIAR",
        "cod_perfil": "A02",
        "perfil_profesional": "AUXILIAR EN ENFERMERÍA",
        "anio": 2020,
        "numero_registros": 53,
    }


def test_normalize_keeps_rows_with_zero_records():
    df, skipped = _normalize([_row(numeroregistros="0")])
    assert skipped == 0
    assert df["numero_registros"].to_list() == [0]


@pytest.mark.parametrize(
    "bad",
    [
        {"codigo_divipola_municipio": "SIN INFORMACION"},
        # No se rellena con ceros hasta parecer un municipio válido.
        {"codigo_divipola_municipio": "5"},
        {"codigo_divipola_municipio": "051200"},
        {"ano_inscripcion": "s/f"},
        {"numeroregistros": "muchos"},
    ],
)
def test_normalize_skips_rows_that_do_not_parse(bad):
    df, skipped = _normalize([_row(), _row(**bad)])
    assert df.height == 1
    assert skipped == 1


def test_normalize_skips_rows_missing_a_field():
    incomplete = _row()
    del incomplete["codigo_perfil"]
    df, skipped = _normalize([_row(), incomplete])
    assert df.height == 1
    assert skipped == 1


def test_normalize_empty_input_returns_empty_frame_with_schema():
    df, skipped = _normalize([])
    assert df.height == 0
    assert skipped == 0
    assert df.schema["cod_mpio"] == pl.Utf8
    assert df.schema["numero_registros"] == pl.Int64


def test_fallback_sample_is_valid():
    df, skipped = _normalize(FALLBACK_DATA)
    assert skipped == 0
    assert df["cod_dpto"].str.len_chars().eq(2).all()
    assert df["cod_mpio"].str.len_chars().eq(5).all()
    key = ["cod_mpio", "tipo_programa", "cod_perfil", "anio"]
    assert df.select(key).unique().height == df.height


def test_fetch_requests_every_page_in_stable_order(data_dirs, monkeypatch):
    source = [_row(ano_inscripcion=str(year)) for year in range(2011, 2016)]
    calls: list[dict[str, Any]] = []

    def fake_get_json(url: str, *, params: dict[str, Any], timeout: int) -> list[dict[str, str]]:
        calls.append(params)
        return source[params["$offset"] : params["$offset"] + params["$limit"]]

    monkeypatch.setattr(module, "PAGE_SIZE", 2)
    monkeypatch.setattr(module, "get_json", fake_get_json)

    result = SaludTalentoHumanoExtractor().fetch()

    assert result.source_mode == "live"
    assert result.dataframe["anio"].to_list() == [2011, 2012, 2013, 2014, 2015]
    assert [call["$offset"] for call in calls] == [0, 2, 4]
    assert all(call["$order"] == ":id" for call in calls)


def test_fetch_live_writes_raw_snapshot_with_its_hash(data_dirs, monkeypatch):
    _serve(monkeypatch, [_row()])
    result = SaludTalentoHumanoExtractor().fetch()
    assert result.source_mode == "live"
    assert result.raw_snapshot_path is not None
    raw = (data_dirs / result.raw_snapshot_path).read_bytes()
    assert json.loads(raw) == [_row()]
    assert result.snapshot_hash == base_module.compute_sha256(raw)


def test_fetch_rejects_schema_change_and_keeps_the_evidence(data_dirs, monkeypatch):
    # La estructura que tenía esta misma fuente hasta 2026-12-29.
    old_row = {
        "origentitulo": "1 - LOCAL",
        "tipoinstitucion": "1 - EDUCACIÓN SUPERIOR",
        "tipoprograma": "UNIVERSITARIA",
        "perfilprofesional": "P07 - MEDICINA",
        "a_oactoadministrativo": "2016",
        "departamentoresidencia": "05 - ANTIOQUIA",
        "municipioresidencia": "05001 - MEDELLÍN",
        "numeroregistros": "1",
    }
    _serve(monkeypatch, [old_row])

    result = SaludTalentoHumanoExtractor().fetch()

    assert result.source_mode == "fallback"
    assert "faltan columnas: ano_inscripcion, tipo_programa" in result.source_detail
    assert result.raw_snapshot_path is None
    [snapshot] = (data_dirs / "raw").glob("*.json")
    assert json.loads(snapshot.read_text(encoding="utf-8")) == [old_row]
    assert any(snapshot.name in note for note in result.notes)


def test_fetch_rejects_format_change_with_same_columns(data_dirs, monkeypatch):
    _serve(monkeypatch, [_row(codigo_divipola_municipio="05120 - CÁCERES")] * 3)
    result = SaludTalentoHumanoExtractor().fetch()
    assert result.source_mode == "fallback"
    assert "3 de 3 filas no parsean" in result.source_detail


def test_fetch_tolerates_and_reports_a_few_bad_rows(data_dirs, monkeypatch):
    _serve(monkeypatch, [_row() for _ in range(199)] + [_row(numeroregistros="x")])
    result = SaludTalentoHumanoExtractor().fetch()
    assert result.source_mode == "live"
    assert result.dataframe.height == 199
    assert any("1 filas se descartaron" in note for note in result.notes)


@pytest.mark.parametrize("payload", [[], {"message": "error"}, [None]])
def test_fetch_falls_back_on_malformed_payload(data_dirs, monkeypatch, payload):
    _serve(monkeypatch, payload)
    result = SaludTalentoHumanoExtractor().fetch()
    assert result.source_mode == "fallback"
    assert result.dataframe.height == len(FALLBACK_DATA)


def test_fetch_propagates_unexpected_bugs_instead_of_hiding_as_fallback(monkeypatch):
    def broken() -> None:
        raise AttributeError("bug de programación simulado, no una falla de red")

    monkeypatch.setattr(module, "_fetch_all_rows", broken)
    with pytest.raises(AttributeError):
        SaludTalentoHumanoExtractor().fetch()


def test_extractor_dry_run_never_writes_staging(data_dirs, monkeypatch):
    _serve(monkeypatch, FALLBACK_DATA)
    result = SaludTalentoHumanoExtractor().run(dry_run=True)
    assert result.dataset == "salud_talento_humano"
    assert result.source_mode == "live"
    assert not (data_dirs / "staging" / "salud_talento_humano.csv").exists()
    assert not (data_dirs / "staging" / "salud_talento_humano.metadata.json").exists()
