# macroeconomia_uvr

Unidad de Valor Real (UVR): la unidad de cuenta, ajustada por inflación, en
la que se expresan en Colombia los créditos de vivienda indexados y parte de
la deuda pública (TES UVR). El dataset trae su valor diario en pesos
colombianos, del 2000-01-01 a la fecha — e incluye los días que el Banco de
la República ya certificó por adelantado.

- **Fuente**: Banco de la República — API SDMX, dataflow `DF_UVR` de la
  agencia `BANREP.CIE`, serie `UNIT_MEASURE=CRVU` ("Colombian Peso
  per RVU"). Pública, sin registro:
  <https://totoro.banrep.gov.co/sdmx/rest/data/BANREP.CIE,DF_UVR/COL.D.RVU.CRVU...../ALL/>.
- **Licencia**: sin licencia abierta explícita; reproducción libre según el
  [aviso legal](https://www.banrep.gov.co/es/aviso-legal) del Banco, citando
  la fuente y la fecha de consulta y sin alterar el contenido. El mismo aviso
  prohíbe el uso comercial o promocional de los contenidos del sitio sin
  autorización previa, y **no aclara si eso cubre las estadísticas**: confírmalo
  con el Banco antes de un uso comercial. Ver `docs/licenses/data_licenses.md`.
- **Extractor**: `src/extractors/macroeconomia_uvr_extractor.py`.
- **Filas esperadas**: 9877 (confirmado en vivo el 2026-12-29), 2000-01-01 a
  2027-01-15, sin huecos ni duplicados. Crece una fila por día.

## Granularidad

**Un valor por día calendario**, incluidos fines de semana y festivos. Es
distinto de `macroeconomia_trm`, que trae un valor por publicación con un
rango de vigencia. Para cruzarlos hay que expandir primero la TRM (ver Uso).

## Fechas futuras: son valores certificados, no proyecciones

El Banco publica la UVR por periodos que van del día 16 de un mes al 15 del
siguiente. Por eso el dataset suele terminar **después de la fecha en que se
descargó**: el 2026-12-29 la última fila era del 2027-01-15. Si calculas "el
valor de hoy" con la última fila, obtienes un valor futuro: filtra por fecha.

Dentro de cada periodo 16-15 la UVR crece a una tasa diaria constante
(comprobado en toda la serie); el cambio de ritmo ocurre los días 16.

## Esquema

| Columna | Tipo | Descripción |
|---|---|---|
| `fecha` | date | Día calendario (`TIME_PERIOD` en la fuente) — clave primaria, única. Puede ser futura. |
| `uvr` | float | Pesos colombianos (COP) por una UVR, hasta 4 decimales (`OBS_VALUE`). Siempre > 0. |

## Uso

```python
import datetime

import polars as pl
from colombia_open import ColombiaOpen

hub = ColombiaOpen()
uvr = hub.load_polars("macroeconomia_uvr")

# Valor vigente hoy (no uses la última fila sin filtrar: puede ser una fecha
# futura). Si tu bundle no llega hasta hoy, devuelve el último día disponible.
uvr.sort("fecha").filter(pl.col("fecha") <= datetime.date.today()).tail(1)

# Variación anual, a 31 de diciembre
(
    uvr.sort("fecha")
    .filter((pl.col("fecha").dt.month() == 12) & (pl.col("fecha").dt.day() == 31))
    .with_columns((pl.col("uvr").pct_change() * 100).round(2).alias("variacion_pct"))
)

# Cruce diario con la TRM
trm_diaria = (
    hub.load_polars("macroeconomia_trm")
    .select(pl.date_ranges("fecha", "vigente_hasta").alias("fecha"), "trm")
    .explode("fecha")
)
uvr.join(trm_diaria, on="fecha", how="inner")
```

## Limitaciones conocidas

- **Las últimas filas pueden ser futuras** — ver arriba.
- **La variación anual de la UVR no es la inflación de ese año.** La UVR
  incorpora la inflación con rezago, así que su variación a 31 de diciembre
  no coincide con la del IPC del mismo año.
- **Puede bajar.** Ocurre en 1041 de los 9876 cambios diarios de la serie
  (p. ej. entre julio y agosto de 2020). No es un error.
- **Solo se publica el valor en pesos.** El dataflow trae otras cuatro series
  (variaciones porcentuales anual, mensual, año corrido y diaria: `APC`,
  `MPC`, `YTDPC`, `DPC`); se pueden derivar de `uvr`.
- **La serie empieza el 2000-01-01.** No incluye la UPAC, su antecesora.
- **Serie nacional**, sin `cod_mpio` ni `cod_dpto`.

## Notas sobre la fuente

- La ruta `/nsi-jax-ws/rest/...`, que todavía aparece en la guía oficial de la
  API (v3.0, agosto de 2025), responde HTTP 200 con una página HTML de "Sitio
  en Mantenimiento" (verificado el 2026-12-29). La ruta vigente es
  `/sdmx/rest/...`.
- Hay que pedir `Accept: application/json`; sin ese header responde XML. El
  extractor comprueba que la respuesta sea la serie en pesos, sin
  multiplicador (`UNIT_MULT=0`), antes de usarla.
- El host tiene protección anti-bot y puede bloquear a clientes automáticos.
  No se ha comprobado que responda desde los runners de GitHub Actions. Si los
  bloquea, el dataset queda en `source_mode="fallback"` y
  `verify_pipeline.py --require-live` **frena el release completo**, no solo
  este dataset; también falla el chequeo diario. El CI de un PR no usa
  `--require-live`, así que puede quedar en verde con la fuente bloqueada:
  hay que buscar `macroeconomia_uvr: status=ok source_mode=live` en su log.
- En datos.gov.co, `mtic-nvgq` es solo un enlace a banrep.gov.co, no una tabla.
