"""Orquestador del pipeline: extract -> derive -> validate -> write -> catalog.

Uso, desde la raíz del repo (siempre como módulo, nunca como script suelto,
así `src` se resuelve como paquete sin manipular `sys.path`):

    python -m src.build_pipeline                # todo (== `make build`)
    python -m src.build_pipeline --only macroeconomia_trm  # una fuente (== `make build ONLY=...`)

`--only` es para trabajar en una fuente sin volver a descargar las demás:
conserva sus entradas del catálogo y lee de `data/normalized/` los datasets
de los que depende. En un clon nuevo, donde esa carpeta no existe, parte del
bundle del último release. Lo que se publica sale siempre del build completo.

Para agregar una fuente nueva al pipeline: importa su extractor y agrega un
`Source` a `SOURCES`. El validador se toma de `src.validation.VALIDATORS`.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl

from colombia_open.data_manager import download_and_cache_bundle
from colombia_open.exceptions import ColombiaOpenCacheError
from src.builders._shared import CATALOG_PATH, NORMALIZED_DIR
from src.builders.catalog import (
    build_catalog_entry,
    merge_catalog_entries,
    read_dataset_catalog,
    write_dataset_catalog,
)
from src.builders.datasets import derive_agro_eva, derive_departamentos, derive_municipios
from src.builders.formats import write_json_atomic, write_parquet_atomic
from src.extractors.agro_eva_extractor import AgroEvaExtractor
from src.extractors.base import BaseExtractor
from src.extractors.calidad_aire_extractor import CalidadAireExtractor
from src.extractors.delincuencia_delitos_sexuales_extractor import (
    DelincuenciaDelitosSexualesExtractor,
)
from src.extractors.delincuencia_extorsion_extractor import DelincuenciaExtorsionExtractor
from src.extractors.delincuencia_homicidios_extractor import DelincuenciaHomicidiosExtractor
from src.extractors.delincuencia_homicidios_transito_extractor import (
    DelincuenciaHomicidiosTransitoExtractor,
)
from src.extractors.delincuencia_hurto_modalidades_extractor import (
    DelincuenciaHurtoModalidadesExtractor,
)
from src.extractors.delincuencia_hurto_personas_extractor import (
    DelincuenciaHurtoPersonasExtractor,
)
from src.extractors.delincuencia_lesiones_personales_extractor import (
    DelincuenciaLesionesPersonalesExtractor,
)
from src.extractors.delincuencia_secuestro_extractor import DelincuenciaSecuestroExtractor
from src.extractors.delincuencia_violencia_intrafamiliar_extractor import (
    DelincuenciaViolenciaIntrafamiliarExtractor,
)
from src.extractors.demografia_extractor import DemografiaExtractor
from src.extractors.divipola_extractor import DivipolaExtractor
from src.extractors.educacion_establecimientos_extractor import (
    EducacionEstablecimientosExtractor,
)
from src.extractors.educacion_saber11_extractor import EducacionSaber11Extractor
from src.extractors.infraestructura_poi_extractor import InfraestructuraPoiExtractor
from src.extractors.macroeconomia_trm_extractor import MacroeconomiaTrmExtractor
from src.extractors.municipios_geometria_extractor import MunicipiosGeometriaExtractor
from src.extractors.rethus_extractor import RethusExtractor
from src.registry import load_registry
from src.validation import VALIDATORS


class BuildError(Exception):
    """El build no puede empezar: dataset desconocido o faltan los datos de partida."""


@dataclass(frozen=True)
class Output:
    """Un dataset normalizado que produce una fuente."""

    dataset: str
    derive: Callable[[pl.DataFrame], pl.DataFrame] | None = None
    # columna -> dataset que define sus valores válidos (integridad referencial)
    references: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Source:
    """Un extractor y los datasets que salen de él."""

    extractor: type[BaseExtractor]
    outputs: tuple[Output, ...]
    # datasets normalizados que el extractor recibe como kwargs de `run()`
    inputs: tuple[str, ...] = ()

    def dependencies(self) -> set[str]:
        """Datasets de otras fuentes que esta necesita ya construidos."""
        needed = {*self.inputs, *(d for o in self.outputs for d in o.references.values())}
        return needed - {o.dataset for o in self.outputs}


def _by_municipio(dataset: str) -> Output:
    return Output(dataset, references={"cod_mpio": "municipios"})


# En orden de ejecución: cada fuente va después de las que necesita. También
# es el orden de los datasets en el catálogo.
SOURCES: tuple[Source, ...] = (
    Source(
        DivipolaExtractor,
        (
            Output("departamentos", derive=derive_departamentos),
            Output(
                "municipios", derive=derive_municipios, references={"cod_dpto": "departamentos"}
            ),
        ),
    ),
    Source(DemografiaExtractor, (_by_municipio("demografia"),)),
    Source(EducacionEstablecimientosExtractor, (_by_municipio("educacion_establecimientos"),)),
    Source(EducacionSaber11Extractor, (_by_municipio("educacion_saber11"),)),
    Source(DelincuenciaHurtoPersonasExtractor, (_by_municipio("delincuencia_hurto_personas"),)),
    Source(
        DelincuenciaLesionesPersonalesExtractor,
        (_by_municipio("delincuencia_lesiones_personales"),),
    ),
    Source(
        DelincuenciaHurtoModalidadesExtractor, (_by_municipio("delincuencia_hurto_modalidades"),)
    ),
    Source(DelincuenciaHomicidiosExtractor, (_by_municipio("delincuencia_homicidios"),)),
    Source(
        DelincuenciaHomicidiosTransitoExtractor,
        (_by_municipio("delincuencia_homicidios_transito"),),
    ),
    Source(DelincuenciaDelitosSexualesExtractor, (_by_municipio("delincuencia_delitos_sexuales"),)),
    Source(
        DelincuenciaViolenciaIntrafamiliarExtractor,
        (_by_municipio("delincuencia_violencia_intrafamiliar"),),
    ),
    Source(DelincuenciaExtorsionExtractor, (_by_municipio("delincuencia_extorsion"),)),
    Source(DelincuenciaSecuestroExtractor, (_by_municipio("delincuencia_secuestro"),)),
    Source(MunicipiosGeometriaExtractor, (_by_municipio("municipios_geometria"),)),
    # Se geocodifica contra los polígonos de municipios_geometria.
    Source(
        InfraestructuraPoiExtractor,
        (_by_municipio("infraestructura_poi"),),
        inputs=("municipios_geometria",),
    ),
    # Serie nacional, sin dimensión territorial.
    Source(MacroeconomiaTrmExtractor, (Output("macroeconomia_trm"),)),
    Source(CalidadAireExtractor, (_by_municipio("calidad_aire"),)),
    Source(RethusExtractor, (_by_municipio("rethus"),)),
    Source(
        AgroEvaExtractor,
        (Output("agro_eva", derive=derive_agro_eva, references={"cod_mpio": "municipios"}),),
    ),
)


def _parquet_path(dataset: str) -> Path:
    return NORMALIZED_DIR / f"{dataset}.parquet"


def _select_source(dataset: str) -> Source:
    for source in SOURCES:
        if any(output.dataset == dataset for output in source.outputs):
            return source
    available = ", ".join(output.dataset for source in SOURCES for output in source.outputs)
    raise BuildError(f"No existe el dataset '{dataset}'. Disponibles: {available}")


def _seed_from_release() -> None:
    """Llena `data/normalized/` con el último release si aún no tiene catálogo.

    El catálogo se copia al final: si la copia se interrumpe, la próxima
    corrida empieza de nuevo en vez de dar por buenos unos datos a medias.
    """
    if CATALOG_PATH.exists():
        return
    print("No hay catálogo local: se parte del bundle del último release.")
    try:
        bundle = download_and_cache_bundle()
    except ColombiaOpenCacheError as exc:
        raise BuildError(f"No se pudo obtener el bundle del último release. {exc}") from exc
    NORMALIZED_DIR.mkdir(parents=True, exist_ok=True)
    for pattern in ("*.parquet", "*.json"):
        for path in bundle.glob(pattern):
            if path.name != CATALOG_PATH.name and not path.name.startswith("_"):
                shutil.copyfile(path, NORMALIZED_DIR / path.name)
    shutil.copyfile(bundle / CATALOG_PATH.name, CATALOG_PATH)


def _load_dependencies(source: Source) -> dict[str, pl.DataFrame]:
    """Lee de `data/normalized/` lo que `source` necesita de otras fuentes."""
    dependencies = sorted(source.dependencies())
    missing = [name for name in dependencies if not _parquet_path(name).exists()]
    if missing:
        commands = "\n".join(f"    python -m src.build_pipeline --only {name}" for name in missing)
        raise BuildError(f"Falta construir antes: {', '.join(missing)}. Corre:\n{commands}")
    return {name: pl.read_parquet(_parquet_path(name)) for name in dependencies}


def _build_source(
    source: Source, available: dict[str, pl.DataFrame]
) -> tuple[list[dict[str, Any]], dict[str, pl.DataFrame]]:
    """Extrae, valida y escribe una fuente. `available` trae sus dependencias.

    Devuelve las entradas del catálogo y los DataFrames construidos.
    """
    registry = load_registry()
    inputs: dict[str, Any] = {name: available[name] for name in source.inputs}
    extraction = source.extractor().run(**inputs)
    metadata = extraction.to_staging_metadata()

    entries: list[dict[str, Any]] = []
    built: dict[str, pl.DataFrame] = {}
    for output in source.outputs:
        df = output.derive(extraction.dataframe) if output.derive else extraction.dataframe
        built[output.dataset] = df
        frames = {**available, **built}
        references = {
            column: set(frames[dataset][column].to_list())
            for column, dataset in output.references.items()
        }
        validation = VALIDATORS[output.dataset](df, metadata, references=references or None)
        write_parquet_atomic(df, _parquet_path(output.dataset))
        write_json_atomic(df, NORMALIZED_DIR / f"{output.dataset}.json")
        entries.append(
            build_catalog_entry(
                spec=registry[output.dataset],
                extraction_metadata=metadata,
                validation_result=validation,
            )
        )
    return entries, built


def build(only: str | None = None) -> list[dict[str, Any]]:
    """Construye todo el catálogo, o solo la fuente que produce `only`.

    Devuelve las entradas construidas en esta corrida.
    """
    if only is not None:
        source = _select_source(only)
        _seed_from_release()
        dependencies = _load_dependencies(source)
        entries, _ = _build_source(source, dependencies)
        write_dataset_catalog(merge_catalog_entries(read_dataset_catalog(), entries))
        return entries

    # Solo se retienen en memoria los datasets que otra fuente necesita.
    needed = {name for source in SOURCES for name in source.dependencies()}
    available: dict[str, pl.DataFrame] = {}
    catalog_entries: list[dict[str, Any]] = []
    for source in SOURCES:
        entries, built = _build_source(source, available)
        catalog_entries.extend(entries)
        available.update({name: df for name, df in built.items() if name in needed})
    write_dataset_catalog(catalog_entries)
    return catalog_entries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.build_pipeline")
    parser.add_argument(
        "--only",
        metavar="DATASET",
        help="Construye solo la fuente de este dataset y conserva el resto del catálogo",
    )
    args = parser.parse_args(argv)
    try:
        entries = build(only=args.only)
    except BuildError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    had_errors = False
    for entry in entries:
        status = entry["validation_status"]
        marker = "OK " if status == "ok" else "ERROR"
        print(
            f"[{marker}] {entry['dataset']}: {entry['record_count']} filas ({entry['source_mode']})"
        )
        if entry["errors"]:
            for error in entry["errors"]:
                print(f"    error: {error}")
        if entry["warnings"]:
            for warning in entry["warnings"]:
                print(f"    warning: {warning}")
        if status != "ok":
            had_errors = True
    return 1 if had_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
