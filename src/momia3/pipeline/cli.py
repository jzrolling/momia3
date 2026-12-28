"""``momia3`` command line interface (ARCHITECTURE.md §3.1).

Commands
--------
``momia3 gui [PATH]``
    Launch the unified momia3 MainShell workstation GUI.
``momia3 list-ops``
    List every registered operation (name, version, shard, description).
``momia3 describe OP``
    Print the JSON schema of one operation.
``momia3 validate PIPELINE.json``
    Static pipeline validation (dry-run; exit code 1 on errors).
``momia3 run PIPELINE.json [--workers N] [--no-cache] [--workspace DIR]``
    Execute a pipeline.
``momia3 query PARQUET "SQL"``
    Run a DuckDB SQL query against a parquet artifact (the file is exposed
    as table ``t``). DuckDB is an optional dependency; a clean error is
    printed when it is missing.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import typer

from momia3.pipeline import engine as _engine
from momia3.pipeline import registry as _registry

logger = logging.getLogger(__name__)

app = typer.Typer(
    name="momia3",
    help="momia3 — bacterial timelapse microscopy analysis pipeline.",
    no_args_is_help=True,
    add_completion=False,
)

project_app = typer.Typer(
    name="project",
    help="Create, inspect, verify, and run momia3 Projects.",
    no_args_is_help=True,
    add_completion=False,
)
app.add_typer(project_app, name="project")

models_app = typer.Typer(
    name="models",
    help="List and download pretrained segmentation weights (Omnipose-Lite).",
    no_args_is_help=True,
    add_completion=False,
)
app.add_typer(models_app, name="models")


@models_app.command("list")
def models_list_cmd() -> None:
    """List known Omnipose pretrained models and their local cache status."""
    from momia3.models.omnipose_lite.weights import list_omnipose_models

    for row in list_omnipose_models():
        status = f"installed ({row['path']})" if row["installed"] else "not downloaded"
        typer.echo(f"{row['model']:26s}  [{status}]  {row['description']}")


@models_app.command("download")
def models_download_cmd(
    model: str = typer.Argument(
        "bact_phase_omnitorch_0",
        help="Model name or alias (e.g. bact_phase_omnitorch_0, bact_phase_omni, bact_fluor_omni).",
    ),
    dest: Path | None = typer.Option(
        None, "--dest", "-d", help="Destination directory (default: ~/.cellpose/models)."
    ),
    url: str | None = typer.Option(
        None, "--url", help="Optional explicit mirror URL override."
    ),
    force: bool = typer.Option(
        False, "--force", "-f", help="Re-download even if weights already exist."
    ),
) -> None:
    """Download pretrained Omnipose weights atomically with mirror fallback."""
    from momia3.models.omnipose_lite.weights import download_omnipose_weights

    last_pct = [-1]

    def _progress(done: int, total: int | None) -> None:
        if total and total > 0:
            pct = int(done * 100 / total)
            if pct >= last_pct[0] + 10 or pct == 100:
                last_pct[0] = pct
                typer.echo(f"  {pct:3d}% ({done / 1_048_576:.1f} / {total / 1_048_576:.1f} MB)")

    try:
        out = download_omnipose_weights(
            model,
            dest_dir=dest,
            urls=[url] if url else None,
            force=force,
            progress_cb=_progress,
        )
        typer.secho(f"Ready: {out}", fg=typer.colors.GREEN)
    except Exception as exc:
        typer.secho(f"Download failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)


@app.command("gui")
def gui_cmd(
    path: Path | None = typer.Argument(
        None,
        help="Optional image file, image folder, or .momia3 Project directory to open.",
    ),
) -> None:
    """Launch the unified momia3 MainShell workstation GUI."""
    from momia3.gui.shell import launch_shell

    launch_shell(path, exec_app=True)


@app.command("list-ops")
def list_ops_cmd() -> None:
    """List all registered operations."""
    for spec in _registry.list_ops():
        shard = spec.shard or "-"
        typer.echo(f"{spec.name:40s} v{spec.version:8s} shard={shard:5s} {spec.description}")
    typer.echo(f"\n{len(_registry.REGISTRY)} operation(s) registered.")


@app.command("describe")
def describe_cmd(op: str = typer.Argument(..., help="Registered operation name.")) -> None:
    """Print the JSON schema of one operation."""
    try:
        description = _registry.describe(op)
    except KeyError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from None
    typer.echo(json.dumps(description, indent=2))


@app.command("validate")
def validate_cmd(
    pipeline: Path = typer.Argument(..., help="Pipeline JSON file.", exists=True),
) -> None:
    """Statically validate a pipeline (no execution)."""
    try:
        data = _engine.load_pipeline(pipeline)
    except _engine.PipelineError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from None
    errors = _engine.validate(data)
    if errors:
        typer.secho(f"{pipeline}: {len(errors)} validation error(s):", fg=typer.colors.RED, err=True)
        for error in errors:
            typer.secho(f"  - {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    typer.secho(
        f"{pipeline}: valid ({len(data['steps'])} step(s)).", fg=typer.colors.GREEN
    )


@app.command("run")
def run_cmd(
    pipeline: Path = typer.Argument(..., help="Pipeline JSON file.", exists=True),
    workers: int = typer.Option(1, "--workers", "-n", min=1, help="Worker processes for sharded steps."),
    no_cache: bool = typer.Option(False, "--no-cache", help="Bypass the content cache entirely."),
    workspace: Path | None = typer.Option(
        None, "--workspace", "-w", help="Artifact root (overrides the pipeline's workspace key)."
    ),
) -> None:
    """Execute a pipeline."""
    try:
        result = _engine.run(
            pipeline, workspace=workspace, n_workers=workers, use_cache=not no_cache
        )
    except _engine.PipelineError as exc:
        typer.secho("pipeline failed:", fg=typer.colors.RED, err=True)
        for error in exc.errors:
            typer.secho(f"  - {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from None
    typer.secho(f"pipeline {result.name!r} finished -> {result.workspace}", fg=typer.colors.GREEN)
    for record in result.steps:
        typer.echo(
            f"  {record.step_id:16s} {record.op:24s} {record.status:8s} "
            f"{record.duration_s:6.2f}s  key={record.cache_key[:12]}"
        )
        for out_name, rel in record.outputs.items():
            typer.echo(f"      {out_name}: {rel}")
    typer.echo(
        f"stats: {result.stats['computed']} computed, {result.stats['cached']} cached"
    )


@app.command("query")
def query_cmd(
    parquet: Path = typer.Argument(..., help="Parquet artifact to query.", exists=True),
    sql: str = typer.Argument(..., help="SQL query; the parquet file is exposed as table 't'."),
) -> None:
    """Run a DuckDB SQL query against a parquet artifact."""
    try:
        import duckdb
    except ImportError:
        typer.secho(
            "duckdb is not installed — `momia3 query` requires the optional "
            "duckdb package (pip install duckdb).",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=2) from None
    connection = duckdb.connect(database=":memory:")
    try:
        connection.execute(
            "CREATE VIEW t AS SELECT * FROM read_parquet(?)", [str(parquet)]
        )
        arrow = connection.execute(sql).arrow()
    except Exception as exc:
        typer.secho(f"query failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from None
    import polars as pl

    frame = pl.from_arrow(arrow)
    typer.echo(frame)


# ---------------------------------------------------------------------------
# momia3 project subcommands (P0)
# ---------------------------------------------------------------------------


@project_app.command("create")
def project_create_cmd(
    project_dir: Path = typer.Argument(..., help="Target .momia3 project directory."),
    name: str | None = typer.Option(None, "--name", help="Human-readable project name."),
    raw_dir: Path | None = typer.Option(
        None, "--raw-dir", "-r", help="Read-only raw microscopy folder to link and scan."
    ),
    raw_root: str = typer.Option(
        "raw0", "--raw-root", help="Logical root alias for --raw-dir."
    ),
    metadata: Path | None = typer.Option(
        None, "--metadata", "-m", help="Optional CSV/TSV/XLSX metadata table to attach."
    ),
    join_on: str = typer.Option(
        "well", "--join-on", help="Column name used when joining --metadata."
    ),
    pixel_microns: float = typer.Option(
        0.065, "--pixel-microns", min=1e-6, help="Physical pixel size (um/px)."
    ),
    time_interval_s: float = typer.Option(
        60.0, "--time-interval-s", min=1e-6, help="Frame interval (seconds)."
    ),
    overwrite: bool = typer.Option(
        False, "--overwrite", help="Overwrite an existing project directory."
    ),
) -> None:
    """Create a new momia3 Project and optionally link a read-only raw folder."""
    from momia3.project import Project

    try:
        proj = Project.create(
            project_dir,
            name=name,
            pixel_microns=pixel_microns,
            time_interval_s=time_interval_s,
            overwrite=overwrite,
        )
        n_added = 0
        if raw_dir is not None:
            proj.register_raw_root(raw_root, raw_dir)
            added = proj.register_fovs(raw_dir, root_name=raw_root)
            n_added = int(added.height)
        if metadata is not None:
            proj.attach_metadata(metadata, on=join_on)
    except Exception as exc:
        typer.secho(f"project create failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from None
    typer.secho(
        f"Created project {proj.name!r} at {proj.root} (FOVs registered: {n_added})",
        fg=typer.colors.GREEN,
    )


@project_app.command("info")
def project_info_cmd(
    project_dir: Path = typer.Argument(..., help="Path to .momia3 project directory.", exists=True),
    as_json: bool = typer.Option(False, "--json", help="Print machine-readable JSON summary."),
) -> None:
    """Display summary information for a momia3 Project."""
    from momia3.project import Project

    try:
        proj = Project.open(project_dir, read_only=True)
        info = proj.summary()
    except Exception as exc:
        typer.secho(f"project info failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from None
    if as_json:
        typer.echo(json.dumps(info, indent=2))
        return
    typer.secho(f"Project: {info['name']} ({info['root']})", fg=typer.colors.CYAN, bold=True)
    typer.echo(
        f"  FOVs: {info['n_fovs']} registered, {info['n_labeled_fovs']} labeled | "
        f"channels: {info['channels']} | {info['pixel_microns']} um/px"
    )
    typer.echo(f"  Raw roots: {info['raw_roots']}")
    typer.echo(f"  Calibrations: {info['calibrations']}")
    typer.echo(f"  Table shards: {info['table_shards']}")
    typer.echo(f"  Pipelines: {info['pipelines']}")


@project_app.command("verify")
def project_verify_cmd(
    project_dir: Path = typer.Argument(..., help="Path to .momia3 project directory.", exists=True),
) -> None:
    """Verify raw links, registered FOV files, calibrations, and derived artifacts."""
    from momia3.project import Project

    try:
        proj = Project.open(project_dir, read_only=True)
    except Exception as exc:
        typer.secho(f"cannot open project: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from None

    issues: list[str] = []
    for alias, root_path in proj.raw_roots.items():
        if not root_path.exists():
            issues.append(f"raw root {alias!r} missing: {root_path}")

    fov_df = proj.fovs
    missing_files = 0
    for row in fov_df.select(["fov_id", "source_uri"]).iter_rows(named=True):
        try:
            resolved = proj.resolve_source_uri(str(row["source_uri"]))
            if not resolved.exists():
                missing_files += 1
        except Exception as exc:
            issues.append(f"fov {row['fov_id']}: cannot resolve URI ({exc})")
    if missing_files:
        issues.append(f"{missing_files} registered FOV raw file(s) not found on disk")

    info = proj.summary()
    if issues:
        typer.secho(f"Verification FAILED ({len(issues)} issue(s)):", fg=typer.colors.RED, err=True)
        for msg in issues:
            typer.secho(f"  - {msg}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    typer.secho(
        f"OK: {info['n_fovs']} FOV(s) verified, {info['n_labeled_fovs']} labeled, "
        f"shards={info['table_shards']}",
        fg=typer.colors.GREEN,
    )


@project_app.command("run")
def project_run_cmd(
    project_dir: Path = typer.Argument(..., help="Path to .momia3 project directory.", exists=True),
    pipeline: Path = typer.Argument(..., help="Pipeline JSON file.", exists=True),
    workers: int = typer.Option(1, "--workers", "-n", min=1, help="Worker processes."),
    cpu_workers: int = typer.Option(
        8,
        "--cpu-workers",
        min=1,
        help="CPU worker processes for decoupled CellSift-first segmentation & measurement.",
    ),
    no_cellsift_first: bool = typer.Option(
        False,
        "--no-cellsift-first",
        help="Disable CellSift-first gating, early-exit, and GPU/CPU decoupling.",
    ),
    cellsift_channels: str | None = typer.Option(
        None,
        "--cellsift-channels",
        help="Explicit CellSift channel mapping (e.g. 'bright=Phase,nilered=AF594,dapi=None' or JSON).",
    ),
    no_cache: bool = typer.Option(False, "--no-cache", help="Bypass the content cache."),
    resume: bool = typer.Option(False, "--resume", help="Skip already-completed FOVs when resuming a DAG batch."),
    chunk_size: int = typer.Option(32, "--chunk-size", min=1, help="FOVs per streaming table/metadata flush."),
    prefetch: int = typer.Option(4, "--prefetch", min=1, help="Async I/O threads for TIF prefetching."),
) -> None:
    """Execute a pipeline JSON directly against a momia3 Project."""
    try:
        result = _engine.run(
            pipeline,
            project=project_dir,
            n_workers=workers,
            cpu_workers=cpu_workers,
            cellsift_first=not no_cellsift_first,
            cellsift_channel_map=cellsift_channels,
            use_cache=not no_cache,
            resume=resume,
            chunk_size=chunk_size,
            prefetch_workers=prefetch,
        )
    except _engine.PipelineError as exc:
        typer.secho("project pipeline failed:", fg=typer.colors.RED, err=True)
        for error in exc.errors:
            typer.secho(f"  - {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from None
    typer.secho(
        f"project pipeline {result.name!r} finished -> {result.workspace}",
        fg=typer.colors.GREEN,
    )
    for record in result.steps:
        typer.echo(
            f"  {record.step_id:16s} {record.op:26s} {record.status:8s} "
            f"{record.duration_s:6.2f}s  key={record.cache_key[:12]}"
        )
    typer.echo(
        f"stats: {result.stats['computed']} computed, {result.stats['cached']} cached"
    )


@app.command("mcp")
def mcp_cmd(
    project: Path | None = typer.Option(
        None, "--project", "-p", help="Optional .momia3 Project directory to open."
    ),
    image: Path | None = typer.Option(
        None, "--image", "-i", help="Optional raw microscopy image (.tif, .ome.tif, .zarr) to open."
    ),
    fov: int = typer.Option(0, "--fov", min=0, help="Initial FOV index when opening a Project."),
    frame: int = typer.Option(0, "--frame", min=0, help="Initial time frame index."),
    bounds: str | None = typer.Option(
        None, "--bounds", help="Optional initial ROI bounds 'y0,y1,x0,x1'."
    ),
    pixel_microns: float | None = typer.Option(
        None, "--pixel-microns", min=1e-6, help="Optional pixel size override (um/px)."
    ),
    toolsets: str = typer.Option(
        "workspace,image_dag", "--toolsets", help="Comma-separated Harness toolsets to expose."
    ),
    auto_confirm: bool = typer.Option(
        False, "--auto-confirm", help="Allow compile_project_pipeline writes without confirmation."
    ),
    read_only: bool = typer.Option(
        False, "--read-only", help="Open Project in read-only mode."
    ),
) -> None:
    """Start the headless momia3 MCP stdio server (JSON-RPC 2.0)."""
    from momia3.agent.controller import HeadlessController
    from momia3.agent.mcp_server import serve_stdio

    parsed_bounds: tuple[int, int, int, int] | None = None
    if bounds:
        parts = [int(x.strip()) for x in bounds.split(",")]
        if len(parts) != 4:
            typer.secho("--bounds must be 'y0,y1,x0,x1'", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=2)
        parsed_bounds = (parts[0], parts[1], parts[2], parts[3])

    if project is not None and image is not None:
        typer.secho("Pass either --project or --image, not both.", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)

    try:
        if project is not None:
            ctrl = HeadlessController.from_project(
                project,
                fov_id=fov,
                frame=frame,
                read_only=read_only,
                auto_confirm=auto_confirm,
            )
            if parsed_bounds is not None:
                ctrl.set_bounds(parsed_bounds)
        elif image is not None:
            ctrl = HeadlessController.from_image(
                image,
                frame=frame,
                bounds=parsed_bounds,
                pixel_microns=pixel_microns,
                auto_confirm=auto_confirm,
            )
        else:
            ctrl = HeadlessController(
                bounds=parsed_bounds,
                pixel_microns=pixel_microns,
                auto_confirm=auto_confirm,
            )
    except Exception as exc:
        typer.secho(f"mcp init failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from None

    selected_toolsets = tuple(t.strip() for t in toolsets.split(",") if t.strip()) or None
    serve_stdio(ctrl, toolsets=selected_toolsets)


def main() -> None:
    """Console-script entry point."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    app()


if __name__ == "__main__":
    main()
