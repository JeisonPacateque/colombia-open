"""Orquestador: tabla de fuentes, `--only` y conservación del catálogo.

Sin red: los extractores son dobles que devuelven un DataFrame fijo.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from src import build_pipeline
from src.build_pipeline import SOURCES, BuildError, Output, Source, build, main
from src.builders import catalog
from src.builders.catalog import merge_catalog_entries
from src.extractors.base import BaseExtractor, ExtractionResult, ReusePolicy
from src.registry import load_registry
from src.validation import ValidationResult

_POLICY = ReusePolicy("open-attribution", "CC BY 4.0", "https://example.org", True, True, "")


def _extractor(
    name: str, df: pl.DataFrame, calls: list[tuple[str, dict[str, Any]]]
) -> type[BaseExtractor]:
    class Fake(BaseExtractor):
        @property
        def dataset_name(self) -> str:
            return name

        def fetch(self, **kwargs: Any) -> ExtractionResult:
            raise NotImplementedError

        def write_staging(self, result: ExtractionResult) -> Path:
            raise NotImplementedError

        def run(self, dry_run: bool = False, **kwargs: Any) -> ExtractionResult:
            calls.append((name, kwargs))
            return ExtractionResult(name, df, name, "https://example.org", "live", _POLICY)

    return Fake


@pytest.fixture
def pipeline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[tuple[str, dict[str, Any]]]:
    """Tres fuentes: municipios, geometría (valida contra municipios) y POI
    (además recibe la geometría). Devuelve el registro de extracciones."""
    calls: list[tuple[str, dict[str, Any]]] = []
    df = pl.DataFrame({"cod_mpio": ["05001"]})
    refs = {"cod_mpio": "municipios"}

    def validate(
        df: pl.DataFrame, metadata: Any = None, *, references: dict[str, set[str]] | None = None
    ) -> ValidationResult:
        valid = (references or {}).get("cod_mpio")
        orphans = [] if valid is None else [c for c in df["cod_mpio"] if c not in valid]
        return ValidationResult(
            "x", "error" if orphans else "ok", df.height, [f"huérfano {c}" for c in orphans]
        )

    names = ("municipios", "municipios_geometria", "infraestructura_poi")
    monkeypatch.setattr(
        build_pipeline,
        "SOURCES",
        (
            Source(_extractor(names[0], df, calls), (Output(names[0]),)),
            Source(_extractor(names[1], df, calls), (Output(names[1], references=refs),)),
            Source(
                _extractor(names[2], df, calls),
                (Output(names[2], references=refs),),
                inputs=(names[1],),
            ),
        ),
    )
    monkeypatch.setattr(build_pipeline, "VALIDATORS", dict.fromkeys(names, validate))
    monkeypatch.setattr(build_pipeline, "NORMALIZED_DIR", tmp_path)
    monkeypatch.setattr(catalog, "CATALOG_PATH", tmp_path / "dataset_catalog.json")
    return calls


def _catalog(tmp_path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads((tmp_path / "dataset_catalog.json").read_text("utf-8"))
    return {entry["dataset"]: entry for entry in data["datasets"]}


def test_sources_cover_the_registry_exactly_once() -> None:
    datasets = [output.dataset for source in SOURCES for output in source.outputs]
    assert len(datasets) == len(set(datasets))
    assert set(datasets) == set(load_registry())


def test_sources_run_after_their_dependencies() -> None:
    built: set[str] = set()
    for source in SOURCES:
        assert source.dependencies() <= built, source.extractor.__name__
        built |= {output.dataset for output in source.outputs}


def test_full_build_runs_every_source(pipeline: list[Any], tmp_path: Path) -> None:
    entries = build()
    order = ["municipios", "municipios_geometria", "infraestructura_poi"]
    assert [name for name, _ in pipeline] == order
    assert [entry["dataset"] for entry in entries] == order
    assert list(_catalog(tmp_path)) == order
    assert list(pipeline[2][1]) == ["municipios_geometria"]


def test_only_updates_its_entry_and_keeps_the_rest(pipeline: list[Any], tmp_path: Path) -> None:
    build()
    before = _catalog(tmp_path)
    pipeline.clear()

    entries = build(only="municipios_geometria")

    after = _catalog(tmp_path)
    assert [name for name, _ in pipeline] == ["municipios_geometria"]
    assert [entry["dataset"] for entry in entries] == ["municipios_geometria"]
    assert list(after) == list(before)
    assert after["municipios"] == before["municipios"]
    assert after["infraestructura_poi"] == before["infraestructura_poi"]
    refreshed = "refreshed_at_utc"
    assert after["municipios_geometria"][refreshed] != before["municipios_geometria"][refreshed]


def test_only_passes_inputs_from_normalized(pipeline: list[Any]) -> None:
    build()
    pipeline.clear()
    build(only="infraestructura_poi")
    [(name, kwargs)] = pipeline
    assert name == "infraestructura_poi"
    assert kwargs["municipios_geometria"]["cod_mpio"].to_list() == ["05001"]


def test_only_validates_against_normalized_references(pipeline: list[Any], tmp_path: Path) -> None:
    build()
    pl.DataFrame({"cod_mpio": ["11001"]}).write_parquet(tmp_path / "municipios.parquet")
    [entry] = build(only="municipios_geometria")
    assert entry["errors"] == ["huérfano 05001"]


def test_only_without_dependencies_works_from_scratch(pipeline: list[Any], tmp_path: Path) -> None:
    build(only="municipios")
    assert list(_catalog(tmp_path)) == ["municipios"]


def test_only_fails_before_extracting_if_a_dependency_is_missing(
    pipeline: list[Any], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--only", "infraestructura_poi"]) == 2
    err = capsys.readouterr().err
    assert "--only municipios\n" in err
    assert "--only municipios_geometria\n" in err
    assert pipeline == []


def test_only_rejects_an_unknown_dataset(pipeline: list[Any]) -> None:
    with pytest.raises(BuildError, match=r"No existe el dataset 'nope'.*municipios"):
        build(only="nope")
    assert pipeline == []


def test_only_fails_if_the_dataset_does_not_validate(pipeline: list[Any], tmp_path: Path) -> None:
    build()
    pl.DataFrame({"cod_mpio": ["11001"]}).write_parquet(tmp_path / "municipios.parquet")
    assert main(["--only", "municipios_geometria"]) == 1


def test_merge_replaces_in_place_and_appends_new() -> None:
    current = [{"dataset": "a", "v": 1}, {"dataset": "b", "v": 1}]
    updated = [{"dataset": "a", "v": 2}, {"dataset": "c", "v": 2}]
    assert [(e["dataset"], e["v"]) for e in merge_catalog_entries(current, updated)] == [
        ("a", 2),
        ("b", 1),
        ("c", 2),
    ]
