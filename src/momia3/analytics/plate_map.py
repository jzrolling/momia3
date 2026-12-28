"""Flexible, user-configurable filename parser and 96/384-well plate-map joiner.

Supports real-world microscopy naming conventions observed across Nikon,
Molecular Devices, Opera Phenix/Harmony, and custom ``momia2``/``momia3``
acquisition layouts:

1. **Canonical well normalization** (:func:`normalize_well_id`): converts
   ``"A1"``, ``"a01"``, ``"Well-A01"``, ``"r02c05"``, or ``("B", 5)`` into
   canonical zero-padded ``"A01"``–``"P24"`` plus ``(row_letter, col_index)``.
2. **User-customizable filename / path rules** (:class:`FilenameRule`,
   :func:`parse_filename_metadata`):
   - Built-in presets (``"auto"``, ``"momia_well_pos"``, ``"opera_harmony"``,
     ``"plate_well_site"``);
   - Human-friendly token templates with **no regex required**, e.g.
     ``"{batch}_{plate}_{well}_Pos{pos}"`` or ``"{condition}/{well}_s{site}"``;
   - Full custom named-group regex for power users.
3. **Multi-format plate layouts** (:func:`load_plate_map`):
   - Tidy CSV / TSV / Parquet / Excel tables (``well`` or ``row`` + ``col``);
   - 2D 96/384-well plate matrices (rows ``A..H``/``A..P``, cols ``1..12``/``1..24``),
     including multi-attribute dict/Excel sheet stacks;
   - Programmatic JSON/dict range rules (e.g. ``{"rows": "A-D", "cols": "1-6", "compound": "RIF"}``).
4. **Validated FOV join** (:func:`map_fovs_to_plate`): joins parsed FOV metadata
   against the plate map and returns explicit coverage & unmatched diagnostics.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import polars as pl
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

__all__ = [
    "FILENAME_PRESETS",
    "FilenameRule",
    "PlateRangeRule",
    "build_plate_map_from_ranges",
    "compile_token_template",
    "load_plate_map",
    "map_fovs_to_plate",
    "melt_plate_matrix",
    "normalize_well_id",
    "parse_filename_metadata",
    "parse_zeiss_ht_well",
]

_WELL_ALPHA_RE = re.compile(r"^(?:well[-_\s]*|w)?([A-Pa-p])[-_\s]*0*(\d{1,2})$", re.IGNORECASE)
_OPERA_RC_RE = re.compile(r"^[Rr]0*(\d{1,2})[Cc]0*(\d{1,2})$")
_ZEISS_LOCAL_WELL_RE = re.compile(r"^([A-Da-d])0*([1-8])$")
_ZEISS_BLOCK_OFFSETS: dict[str, int] = {
    "row1-4": 0,
    "rowa-d": 0,
    "1-4": 0,
    "a-d": 0,
    "row5-8": 4,
    "5-8": 4,
    "row9-12": 8,
    "9-12": 8,
}
_PLATE_DIR_RE = re.compile(r"(?:^|/)(#\d+)(?:/|$)")

# Built-in named-group regex presets covering common HT microscopy naming styles
FILENAME_PRESETS: dict[str, str] = {
    "zeiss_ht_block_well": (
        r"(?:(?P<plate>[Pp]late\d+)_)?"
        r"(?P<scan_block>row(?:1-4|5-8|9-12|[Aa]-[Dd]))"
        r"[^/\\]*?_S(?P<site_id>\d+)"
        r"\(P(?P<fov_in_well>\d+)-(?P<local_well>[A-Da-d][1-8])\)"
        r"(?:_C(?P<channel_index>\d+)\((?P<channel>[^)]+)\))?"
    ),
    "momia_well_pos": (
        r"(?:Well[-_]?(?P<well>[A-Pa-p]\d{1,2}))"
        r"(?:.*?(?:Pos|Site|FOV|s|p)[-_]?(?P<pos>\d+))?"
    ),
    "opera_harmony": (
        r"[rR](?P<row>\d{2})[cC](?P<col>\d{2})"
        r"(?:[fF](?P<pos>\d{2}))?(?:[pP](?P<plane>\d{2}))?(?:-ch(?P<channel>\d+))?"
    ),
    "plate_well_site": (
        r"(?:(?P<plate>Plate[^_/\\\-\s]*)[_/\\\-]+)?"
        r"(?:^|[_/\\\-])(?:Well[-_]?)?(?P<well>[A-Pa-p]\d{1,2})"
        r"(?:[_/\\\-](?:s|site|pos|fov|p)[-_]?(?P<pos>\d+))?"
    ),
    "generic_well": (
        r"(?:^|[^A-Za-z0-9])(?:Well[-_]?)?(?P<well>[A-Pa-p](?:0?[1-9]|1[0-9]|2[0-4]))"
        r"(?:[^A-Za-z0-9]|$)"
    ),
}

# Smart default regex patterns for human-friendly `{token}` templates
_TOKEN_PATTERNS: dict[str, str] = {
    "well": r"[A-Pa-p]\d{1,2}",
    "row": r"[A-Pa-p]|\d{1,2}",
    "col": r"\d{1,2}",
    "pos": r"\d+",
    "site": r"\d+",
    "fov": r"\d+",
    "time": r"\d+",
    "t": r"\d+",
    "z": r"\d+",
    "date": r"\d{6,8}",
}


def normalize_well_id(
    value: Any,
    *,
    col: int | str | None = None,
) -> str | None:
    """Normalize any well representation into canonical zero-padded ``A01``–``P24``.

    Accepts ``"A1"``, ``"a01"``, ``"Well-B4"``, ``"r02c05"``, or ``(row, col)``.
    Returns ``None`` if the input cannot be parsed as a valid 96/384-well ID.
    """
    if value is None:
        return None
    if col is not None:
        row_s = str(value).strip()
        try:
            col_i = int(str(col).strip())
        except ValueError:
            return None
        if row_s.isdigit():
            row_i = int(row_s)
            if not (1 <= row_i <= 16):
                return None
            row_ch = chr(ord("A") + row_i - 1)
        elif len(row_s) == 1 and "A" <= row_s.upper() <= "P":
            row_ch = row_s.upper()
        else:
            return None
        if not (1 <= col_i <= 24):
            return None
        return f"{row_ch}{col_i:02d}"

    s = str(value).strip()
    if not s:
        return None
    m = _WELL_ALPHA_RE.match(s)
    if m:
        row_ch = m.group(1).upper()
        col_i = int(m.group(2))
        if 1 <= col_i <= 24:
            return f"{row_ch}{col_i:02d}"
        return None
    m_rc = _OPERA_RC_RE.match(s)
    if m_rc:
        row_i = int(m_rc.group(1))
        col_i = int(m_rc.group(2))
        if 1 <= row_i <= 16 and 1 <= col_i <= 24:
            return f"{chr(ord('A') + row_i - 1)}{col_i:02d}"
    return None


def parse_zeiss_ht_well(scan_block: str, local_well: str) -> tuple[str, str, int]:
    """Map a Zeiss HT transposed 4x8 sub-scan ``(scan_block, local_well)`` to 96-well ``(well_id, row, col)``.

    Zeiss HT acquisitions split a 96-well plate (rows ``A..H``, cols ``1..12``) into
    three transposed sub-scans covering 4 columns × 8 rows each:

    - ``row1-4`` / ``rowA-D`` -> column offset ``0``  (physical cols ``1..4``)
    - ``row5-8``              -> column offset ``+4`` (physical cols ``5..8``)
    - ``row9-12``             -> column offset ``+8`` (physical cols ``9..12``)

    Inside each sub-scan, ``local_well`` has local letter ``A..D`` (1..4 along the
    4-column block) and local digit ``1..8`` (mapping to physical rows ``A..H``).
    For example, ``("row5-8", "B3")`` maps to ``("C06", "C", 6)``.
    """
    blk_key = str(scan_block).strip().lower()
    if blk_key not in _ZEISS_BLOCK_OFFSETS:
        raise ValueError(
            f"Unsupported Zeiss HT scan_block {scan_block!r}; "
            "expected one of 'row1-4', 'rowA-D', 'row5-8', 'row9-12'"
        )
    m = _ZEISS_LOCAL_WELL_RE.match(str(local_well).strip())
    if not m:
        raise ValueError(
            f"Invalid Zeiss HT local_well {local_well!r}; expected [A-D][1-8] (e.g. 'B3')"
        )
    col_offset = _ZEISS_BLOCK_OFFSETS[blk_key]
    local_letter_idx = ord(m.group(1).upper()) - ord("A") + 1  # 1..4
    local_num = int(m.group(2))  # 1..8 -> physical rows A..H
    well_row = chr(ord("A") + local_num - 1)
    well_col = local_letter_idx + col_offset
    well_id = f"{well_row}{well_col:02d}"
    return well_id, well_row, well_col


def compile_token_template(template: str) -> re.Pattern[str]:
    """Compile a user-friendly ``{token}`` pattern into a named-group regex.

    Example
    -------
    ``"{batch}_{plate}_{well}_Pos{pos}"`` compiles into a regex capturing
    ``batch``, ``plate``, ``well``, and ``pos``. Literal separators (``_``,
    ``-``, ``/``, ``.``) are escaped automatically.
    """
    parts: list[str] = []
    pos = 0
    seen: set[str] = set()
    for m in re.finditer(r"\{([A-Za-z_][A-Za-z0-9_]*)(?::([^}]+))?\}", template):
        if m.start() > pos:
            parts.append(re.escape(template[pos : m.start()]))
        name = m.group(1)
        custom_pat = m.group(2)
        pat = custom_pat if custom_pat else _TOKEN_PATTERNS.get(name.lower(), r"[^_/\\\-.]+")
        if name in seen:
            parts.append(f"(?P={name})")
        else:
            parts.append(f"(?P<{name}>{pat})")
            seen.add(name)
        pos = m.end()
    if pos < len(template):
        parts.append(re.escape(template[pos:]))
    return re.compile("".join(parts))


class FilenameRule(BaseModel):
    """User-configurable rule for extracting plate/well/condition metadata from paths."""

    mode: Literal["auto", "preset", "template", "regex"] = Field(
        "auto",
        description="Extraction mode: 'auto' tries built-in presets; 'preset' uses preset_name; "
        "'template' uses '{batch}_{well}_Pos{pos}' tokens; 'regex' uses raw named-group regex",
    )
    preset_name: Literal[
        "zeiss_ht_block_well",
        "momia_well_pos",
        "opera_harmony",
        "plate_well_site",
        "generic_well",
    ] = Field(
        "momia_well_pos", description="Built-in preset used when mode='preset'"
    )
    template: str = Field(
        "",
        description="Human-friendly token template for mode='template', e.g. '{batch}_{plate}_{well}_Pos{pos}'",
    )
    regex: str = Field(
        "",
        description="Custom Python named-group regex for mode='regex'",
    )
    use_relative_path: bool = Field(
        True,
        description="Match against relative path (includes parent folder names like Batch/Plate/) instead of basename only",
    )
    strip_extension: bool = Field(
        True, description="Strip .ome.tif / .tif / .nd2 / .zarr extension before matching"
    )
    field_renames: dict[str, str] = Field(
        default_factory=dict,
        description="Optional rename mapping for extracted group names (e.g. {'site': 'pos'})",
    )


def _strip_microscopy_ext(path_str: str) -> str:
    s = path_str.replace("\\", "/")
    for ext in (".ome.tif", ".ome.tiff", ".ome.zarr", ".tiff", ".tif", ".nd2", ".czi", ".lif", ".zarr"):
        if s.lower().endswith(ext):
            return s[: -len(ext)]
    return s


def parse_filename_metadata(
    paths: Sequence[str | Path],
    rule: FilenameRule | None = None,
) -> pl.DataFrame:
    """Parse structured metadata (``well``, ``pos``, ``plate``, ``batch``, ...) from filenames/paths."""
    rule = rule or FilenameRule()
    patterns: list[re.Pattern[str]] = []
    if rule.mode == "template":
        if not rule.template.strip():
            raise ValueError("FilenameRule(mode='template') requires a non-empty template")
        patterns = [compile_token_template(rule.template.strip())]
    elif rule.mode == "regex":
        if not rule.regex.strip():
            raise ValueError("FilenameRule(mode='regex') requires a non-empty regex")
        patterns = [re.compile(rule.regex.strip())]
    elif rule.mode == "preset":
        patterns = [re.compile(FILENAME_PRESETS[rule.preset_name])]
    else:  # auto cascade
        patterns = [
            re.compile(FILENAME_PRESETS["zeiss_ht_block_well"]),
            re.compile(FILENAME_PRESETS["opera_harmony"]),
            re.compile(FILENAME_PRESETS["momia_well_pos"]),
            re.compile(FILENAME_PRESETS["plate_well_site"]),
            re.compile(FILENAME_PRESETS["generic_well"]),
        ]

    records: list[dict[str, Any]] = []
    for raw_p in paths:
        p_str = str(raw_p)
        norm_rel = p_str.replace("\\", "/")
        target = norm_rel if rule.use_relative_path else Path(p_str).name
        if rule.strip_extension:
            target = _strip_microscopy_ext(target)

        extracted: dict[str, Any] = {}
        for pat in patterns:
            m = pat.search(target)
            if m:
                extracted = {k: v for k, v in m.groupdict().items() if v is not None}
                break

        # Apply optional renames
        if rule.field_renames:
            extracted = {rule.field_renames.get(k, k): v for k, v in extracted.items()}

        # Zeiss HT transposed sub-scan resolution (preserves scan_block & local_well)
        well_norm: str | None = None
        if "scan_block" in extracted and "local_well" in extracted:
            local_well_clean = str(extracted["local_well"]).strip().upper()
            extracted["local_well"] = local_well_clean
            well_id, well_row, well_col = parse_zeiss_ht_well(
                extracted["scan_block"], local_well_clean
            )
            well_norm = well_id
            extracted["well"] = well_id
            extracted["well_id"] = well_id
            extracted["well_row"] = well_row
            extracted["well_col"] = well_col
            extracted["plate_format"] = "96-well"
            m_pdir = _PLATE_DIR_RE.search(norm_rel)
            if m_pdir and "plate_dir" not in extracted:
                extracted["plate_dir"] = m_pdir.group(1)
            if "plate" in extracted:
                extracted["filename_plate"] = str(extracted["plate"])
            if "plate_id" not in extracted:
                if "plate_dir" in extracted and re.fullmatch(r"#\d+", str(extracted["plate_dir"])):
                    # Physical plate directory '#N' is authoritative over occasional filename typos
                    # (e.g. '#5' containing sub-scans misnamed 'plate4').
                    extracted["plate_id"] = f"plate{str(extracted['plate_dir']).lstrip('#')}"
                elif "plate" in extracted:
                    extracted["plate_id"] = str(extracted["plate"])
        elif "well" in extracted:
            well_norm = normalize_well_id(extracted["well"])
        elif "row" in extracted and "col" in extracted:
            well_norm = normalize_well_id(extracted["row"], col=extracted["col"])

        if well_norm is not None:
            extracted["well"] = well_norm
            extracted.setdefault("well_id", well_norm)
            extracted["well_row"] = well_norm[0]
            extracted["well_col"] = int(well_norm[1:])

        for int_key in ("pos", "site", "site_id", "fov", "fov_in_well", "channel_index", "time", "plane"):
            if int_key in extracted and str(extracted[int_key]).isdigit():
                extracted[int_key] = int(extracted[int_key])

        records.append(extracted)

    if not records:
        return pl.DataFrame({"well": pl.Series([], dtype=pl.Utf8)})

    all_keys: list[str] = []
    for rec in records:
        for k in rec:
            if k not in all_keys:
                all_keys.append(k)
    if "well" not in all_keys:
        all_keys.insert(0, "well")

    cols = {k: [rec.get(k, None) for rec in records] for k in all_keys}
    return pl.DataFrame(cols)


# ---------------------------------------------------------------------------
# Multi-Format Plate Map Loaders (Tidy, 2D Matrix, Programmatic Ranges)
# ---------------------------------------------------------------------------


def melt_plate_matrix(
    matrix_df: pl.DataFrame,
    *,
    value_name: str = "condition",
    row_col: str | None = None,
) -> pl.DataFrame:
    """Melt a 2D 96/384-well plate matrix (rows A..P x cols 1..24) into tidy ``(well, value_name)``."""
    cols = list(matrix_df.columns)
    if not cols:
        raise ValueError("Empty plate matrix")
    r_col = row_col or cols[0]
    val_cols = [c for c in cols if c != r_col]
    rows_out: list[dict[str, Any]] = []
    for row_dict in matrix_df.iter_rows(named=True):
        row_label = row_dict[r_col]
        for vc in val_cols:
            # Column header might be "1", "01", "Col1", "C01"
            col_digits = re.sub(r"[^0-9]", "", str(vc))
            if not col_digits:
                continue
            well = normalize_well_id(row_label, col=int(col_digits))
            if well is None:
                continue
            val = row_dict[vc]
            if val is None or (isinstance(val, str) and not val.strip()):
                continue
            rows_out.append({"well": well, value_name: val})
    if not rows_out:
        return pl.DataFrame({"well": pl.Series([], dtype=pl.Utf8), value_name: pl.Series([], dtype=pl.Utf8)})
    return pl.DataFrame(rows_out)


class PlateRangeRule(BaseModel):
    """Declarative range assignment for a 96/384-well plate (no Excel required)."""

    rows: str = Field("A-H", description="Row selector: e.g. 'A-H', 'A,C,E', or 'B'")
    cols: str = Field("1-12", description="Column selector: e.g. '1-12', '1,2,3', or '12'")
    plate: str | None = Field(None, description="Optional plate identifier")
    values: dict[str, Any] = Field(
        default_factory=dict,
        description="Metadata key-value pairs assigned to every well in this range",
    )


def _expand_rows(spec: str) -> list[str]:
    out: list[str] = []
    for tok in spec.split(","):
        tok = tok.strip().upper()
        if not tok:
            continue
        if "-" in tok:
            a, b = [x.strip() for x in tok.split("-", 1)]
            for code in range(ord(a[0]), ord(b[0]) + 1):
                out.append(chr(code))
        else:
            out.append(tok[0])
    return out


def _expand_cols(spec: str) -> list[int]:
    out: list[int] = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = [int(x.strip()) for x in tok.split("-", 1)]
            out.extend(range(a, b + 1))
        else:
            out.append(int(tok))
    return out


def build_plate_map_from_ranges(
    rules: Sequence[PlateRangeRule | Mapping[str, Any]],
) -> pl.DataFrame:
    """Build a tidy plate-map DataFrame from declarative row/column range rules.

    Later rules override earlier rules on overlapping wells (useful for setting a
    plate-wide default first, then overriding control columns like DMSO in col 12).
    """
    well_records: dict[tuple[str | None, str], dict[str, Any]] = {}
    has_plate = False
    for raw_r in rules:
        r = raw_r if isinstance(raw_r, PlateRangeRule) else PlateRangeRule.model_validate(raw_r)
        if r.plate is not None:
            has_plate = True
        for row_ch in _expand_rows(r.rows):
            for col_i in _expand_cols(r.cols):
                well = normalize_well_id(row_ch, col=col_i)
                if well is None:
                    continue
                key = (r.plate, well)
                rec = well_records.setdefault(key, {"well": well})
                if r.plate is not None:
                    rec["plate"] = r.plate
                rec.update(r.values)

    if not well_records:
        return pl.DataFrame({"well": pl.Series([], dtype=pl.Utf8)})

    all_keys: list[str] = ["plate", "well"] if has_plate else ["well"]
    for rec in well_records.values():
        for k in rec:
            if k not in all_keys:
                all_keys.append(k)
    cols = {k: [rec.get(k, None) for rec in well_records.values()] for k in all_keys}
    return pl.DataFrame(cols)


def _read_table_file(path: Path, sheet_name: str | int | None = None) -> pl.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pl.read_csv(path)
    if suffix == ".tsv":
        return pl.read_csv(path, separator="\t")
    if suffix == ".parquet":
        return pl.read_parquet(path)
    if suffix in (".xlsx", ".xls"):
        try:
            kwargs = {"sheet_name": sheet_name} if sheet_name is not None else {}
            return pl.read_excel(path, **kwargs)
        except Exception:
            import pandas as pd

            kwargs = {"sheet_name": sheet_name} if sheet_name is not None else {}
            return pl.from_pandas(pd.read_excel(path, **kwargs))
    raise ValueError(f"Unsupported plate map file format: {path.suffix}")


def load_plate_map(
    source: pl.DataFrame | str | Path | Mapping[str, Any] | Sequence[PlateRangeRule | Mapping[str, Any]],
    *,
    layout: Literal["auto", "tidy", "matrix", "ranges"] = "auto",
    well_col: str | None = None,
    row_col: str | None = None,
    col_col: str | None = None,
    matrix_value_name: str = "condition",
    sheet_name: str | int | None = None,
) -> pl.DataFrame:
    """Load and normalize a plate map from CSV/XLSX/Parquet, 2D matrix, dict, or range rules."""
    if layout == "ranges" or (isinstance(source, Sequence) and not isinstance(source, (str, bytes, Path))):
        return build_plate_map_from_ranges(source)  # type: ignore[arg-type]

    if isinstance(source, Mapping):
        # Either {attr_name: matrix_df} or {well_id: {attr: val}}
        first_val = next(iter(source.values()), None)
        if isinstance(first_val, pl.DataFrame):
            merged: pl.DataFrame | None = None
            for attr_name, mat_df in source.items():
                melted = melt_plate_matrix(mat_df, value_name=str(attr_name))
                merged = melted if merged is None else merged.join(melted, on="well", how="full", coalesce=True)
            return merged if merged is not None else pl.DataFrame({"well": pl.Series([], dtype=pl.Utf8)})
        rows: list[dict[str, Any]] = []
        for k, v in source.items():
            well = normalize_well_id(k)
            if well is None:
                continue
            rec = {"well": well}
            if isinstance(v, Mapping):
                rec.update(v)
            else:
                rec[matrix_value_name] = v
            rows.append(rec)
        return pl.DataFrame(rows) if rows else pl.DataFrame({"well": pl.Series([], dtype=pl.Utf8)})

    df = _read_table_file(Path(source).expanduser().resolve(), sheet_name=sheet_name) if isinstance(source, (str, Path)) else source

    # Auto-detect 2D plate matrix: >= 6 numeric column headers (1..12 or 1..24) and row letters A..P
    if layout == "auto":
        num_headers = sum(1 for c in df.columns[1:] if re.sub(r"[^0-9]", "", str(c)).isdigit())
        first_vals = [str(x).strip().upper() for x in df[df.columns[0]].to_list()[:8] if x is not None]
        looks_like_rows = bool(first_vals) and all(len(v) == 1 and "A" <= v <= "P" for v in first_vals)
        if num_headers >= 6 and looks_like_rows:
            layout = "matrix"
        else:
            layout = "tidy"

    if layout == "matrix":
        return melt_plate_matrix(df, value_name=matrix_value_name, row_col=row_col)

    # Tidy format: normalize well column
    cols_lower = {c.lower(): c for c in df.columns}
    w_col = well_col or cols_lower.get("well") or cols_lower.get("well_id") or cols_lower.get("wellid")
    if w_col is not None:
        norm_wells = [normalize_well_id(v) for v in df[w_col].to_list()]
        out = df.with_columns(pl.Series("well", norm_wells, dtype=pl.Utf8))
        if w_col != "well":
            out = out.drop(w_col)
        return out

    r_c = row_col or cols_lower.get("row") or cols_lower.get("well_row")
    c_c = col_col or cols_lower.get("col") or cols_lower.get("column") or cols_lower.get("well_col")
    if r_c is not None and c_c is not None:
        norm_wells = [
            normalize_well_id(rv, col=cv)
            for rv, cv in zip(df[r_c].to_list(), df[c_c].to_list())
        ]
        return df.with_columns(pl.Series("well", norm_wells, dtype=pl.Utf8))

    raise ValueError(
        f"Could not locate well column (or row+col columns) in plate map columns: {df.columns}"
    )


def map_fovs_to_plate(
    fovs_df: pl.DataFrame,
    plate_map: pl.DataFrame,
    *,
    filename_rule: FilenameRule | None = None,
    path_col: str = "rel_path",
    join_on: Sequence[str] | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Parse FOV filenames with ``filename_rule`` and left-join onto ``plate_map``.

    Returns ``(joined_fovs, report)`` with explicit match coverage and unmatched
    FOV/well diagnostics so users can immediately verify their plate mapping.
    """
    if path_col not in fovs_df.columns:
        fallback = "file_path" if "file_path" in fovs_df.columns else fovs_df.columns[0]
        path_col = fallback

    parsed = parse_filename_metadata(fovs_df[path_col].to_list(), rule=filename_rule)
    # Merge parsed columns into fovs_df without duplicating existing columns
    keep_new = [c for c in parsed.columns if c not in fovs_df.columns]
    # Always refresh 'well' if parsed found non-null wells
    base = fovs_df
    if "well" in parsed.columns and parsed["well"].null_count() < parsed.height:
        if "well" in base.columns:
            base = base.drop("well")
        if "well" not in keep_new:
            keep_new = ["well"] + keep_new
    enriched = base.hstack(parsed.select(keep_new)) if keep_new else base

    if join_on is None:
        keys = ["plate", "well"] if ("plate" in enriched.columns and "plate" in plate_map.columns) else ["well"]
    else:
        keys = list(join_on)

    # Drop colliding non-key metadata columns from enriched before left-joining fresh plate_map
    drop_cols = [c for c in plate_map.columns if c in enriched.columns and c not in keys]
    if drop_cols:
        enriched = enriched.drop(drop_cols)

    # Track matched rows using a sentinel column on plate_map
    pm_tagged = plate_map.with_columns(pl.lit(True).alias("__pm_matched"))
    joined = enriched.join(pm_tagged, on=keys, how="left", coalesce=True)
    matched_mask = joined["__pm_matched"].fill_null(False).to_list()
    joined = joined.drop("__pm_matched")

    n_total = joined.height
    n_matched = sum(1 for m in matched_mask if m)
    unmatched_paths = [
        str(p) for p, m in zip(joined[path_col].to_list(), matched_mask) if not m
    ]
    fov_wells = {w for w in joined["well"].to_list() if w is not None} if "well" in joined.columns else set()
    map_wells = {w for w in plate_map["well"].to_list() if w is not None} if "well" in plate_map.columns else set()

    report: dict[str, Any] = {
        "n_fovs": n_total,
        "n_matched": n_matched,
        "n_unmatched": n_total - n_matched,
        "coverage": float(n_matched / max(n_total, 1)),
        "join_keys": keys,
        "unmatched_paths_preview": unmatched_paths[:20],
        "wells_in_fovs_missing_from_map": sorted(fov_wells - map_wells),
        "wells_in_map_missing_from_fovs": sorted(map_wells - fov_wells),
    }
    return joined, report
