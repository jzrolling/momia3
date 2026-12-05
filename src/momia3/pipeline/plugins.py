"""Hot-pluggable JSON-declared external operator framework (P2).

Discovers and loads pure-Python operators from:
1. User-global plugins directory: ``~/.momia3/plugins/<name>/`` (or ``$MOMIA3_PLUGINS_DIR``)
2. Project-local plugins directory: ``<project>/plugins/<name>/`` (overrides user-global on name collision)

Each plugin directory contains:
- ``plugin.json`` — declarative manifest (``op``, ``version``, ``entrypoint``,
  ``shard``, ``inputs``, ``outputs``, JSON-Schema ``params``, ``description``)
- ``<entrypoint>.py`` — pure-Python runner ``run(inputs, params, ctx) -> dict``

JSON-Schema ``params`` are dynamically synthesized into Pydantic v2 models so
external operators share identical DAG forms, cache hashing, ``to_mcp()``
schemas, and ``ProcessPoolExecutor`` sharding with built-in ops.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from pydantic import BaseModel, Field, create_model

from momia3.pipeline.registry import REGISTRY, Shard, StepContext, register

logger = logging.getLogger(__name__)

__all__ = [
    "EXTERNAL_PLUGINS",
    "ExternalPluginManifest",
    "ExternalPluginRecord",
    "compute_plugin_sha256",
    "load_external_plugin",
    "load_external_plugins",
    "stamp_external_plugins",
    "synthesize_params_model",
    "user_plugins_dir",
    "verify_external_plugins_lock",
]

PLUGIN_MANIFEST_FILENAME = "plugin.json"


class ExternalPluginManifest(BaseModel):
    """Validated schema for a ``plugin.json`` operator manifest."""

    op: str = Field(..., min_length=3, pattern=r"^[a-zA-Z0-9_]+\.[a-zA-Z0-9_.-]+$")
    version: str = Field("0.1.0", min_length=1)
    description: str = Field("", description="Human/agent-readable operator summary")
    entrypoint: str = Field("runner.py:run", description="Relative 'file.py:func_name' entrypoint")
    shard: Shard | None = Field(None, description="Optional sharding hint: 'frame', 'fov', or null")
    inputs: dict[str, str] = Field(default_factory=dict)
    outputs: dict[str, str] = Field(default_factory=dict)
    params: dict[str, Any] = Field(default_factory=dict, description="JSON-Schema object for parameters")
    category: str | None = Field(None, description="Optional DAG category hint")


@dataclass(frozen=True)
class ExternalPluginRecord:
    """Metadata and content hash for one loaded external plugin."""

    op: str
    version: str
    sha256: str
    plugin_dir: Path
    entrypoint: str
    scope: Literal["user", "project", "custom"]


EXTERNAL_PLUGINS: dict[str, ExternalPluginRecord] = {}


def user_plugins_dir() -> Path:
    """Return user-global external plugins directory (overridable via ``MOMIA3_PLUGINS_DIR``)."""
    override = os.environ.get("MOMIA3_PLUGINS_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return (Path.home() / ".momia3" / "plugins").resolve()


def compute_plugin_sha256(plugin_dir: Path) -> str:
    """Compute deterministic SHA-256 over ``plugin.json`` and all ``*.py`` files in ``plugin_dir``."""
    h = hashlib.sha256()
    root = Path(plugin_dir).resolve()
    files: list[Path] = []
    manifest = root / PLUGIN_MANIFEST_FILENAME
    if manifest.is_file():
        files.append(manifest)
    files.extend(sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts))
    for fp in files:
        rel = fp.relative_to(root).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(fp.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def _json_schema_field_type(prop: Mapping[str, Any]) -> Any:
    if "enum" in prop and isinstance(prop["enum"], list) and prop["enum"]:
        choices = tuple(prop["enum"])
        return Literal.__getitem__(choices)  # type: ignore[misc]
    jtype = prop.get("type", "string")
    if isinstance(jtype, list):
        non_null = [t for t in jtype if t != "null"]
        base = _json_schema_field_type({**prop, "type": non_null[0] if non_null else "string"})
        return base | None if "null" in jtype else base
    if jtype == "integer":
        return int
    if jtype == "number":
        return float
    if jtype == "boolean":
        return bool
    if jtype == "array":
        items = prop.get("items")
        if isinstance(items, Mapping):
            inner = _json_schema_field_type(items)
            return list[inner]  # type: ignore[valid-type]
        return list[Any]
    if jtype == "object":
        return dict[str, Any]
    return str


def synthesize_params_model(
    op_name: str,
    params_schema: Mapping[str, Any] | None,
) -> type[BaseModel]:
    """Dynamically synthesize a Pydantic v2 ``BaseModel`` from JSON-Schema ``params``."""
    schema = dict(params_schema or {})
    props = schema.get("properties") or {}
    required_set = set(schema.get("required") or [])
    fields: dict[str, tuple[Any, Any]] = {}

    for fname, raw_prop in props.items():
        if not isinstance(raw_prop, Mapping):
            continue
        ftype = _json_schema_field_type(raw_prop)
        field_kwargs: dict[str, Any] = {}
        if "description" in raw_prop:
            field_kwargs["description"] = str(raw_prop["description"])
        if "minimum" in raw_prop:
            field_kwargs["ge"] = raw_prop["minimum"]
        if "exclusiveMinimum" in raw_prop:
            field_kwargs["gt"] = raw_prop["exclusiveMinimum"]
        if "maximum" in raw_prop:
            field_kwargs["le"] = raw_prop["maximum"]
        if "exclusiveMaximum" in raw_prop:
            field_kwargs["lt"] = raw_prop["exclusiveMaximum"]
        if "minLength" in raw_prop:
            field_kwargs["min_length"] = int(raw_prop["minLength"])
        if "maxLength" in raw_prop:
            field_kwargs["max_length"] = int(raw_prop["maxLength"])

        if "default" in raw_prop:
            default_val = raw_prop["default"]
        elif fname in required_set:
            default_val = ...
        else:
            default_val = None
            ftype = ftype | None

        fields[str(fname)] = (ftype, Field(default_val, **field_kwargs))

    model_name = "".join(part.capitalize() for part in op_name.replace("-", "_").split(".")) + "Params"
    return create_model(model_name, **fields)  # type: ignore[call-overload]


def _parse_entrypoint(entrypoint: str) -> tuple[str, str]:
    if ":" in entrypoint:
        rel_file, _, func_name = entrypoint.partition(":")
        return rel_file.strip(), (func_name.strip() or "run")
    return entrypoint.strip(), "run"


def _load_entrypoint_callable(plugin_dir: Path, entrypoint: str, op_name: str):
    rel_file, func_name = _parse_entrypoint(entrypoint)
    script_path = (plugin_dir / rel_file).resolve()
    if not str(script_path).startswith(str(plugin_dir.resolve())):
        raise ValueError(f"Plugin {op_name!r}: entrypoint {rel_file!r} escapes plugin directory")
    if not script_path.is_file():
        raise FileNotFoundError(f"Plugin {op_name!r}: entrypoint file not found: {script_path}")

    mod_name = f"momia3_ext_plugin_{hashlib.sha1(str(script_path).encode()).hexdigest()[:12]}"
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load plugin module from {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, func_name, None)
    if not callable(fn):
        raise AttributeError(f"Plugin {op_name!r}: {script_path} has no callable {func_name!r}")
    return fn


class _ExternalPluginRunner:
    """Picklable runner wrapper enabling ``ProcessPoolExecutor`` sharding for external plugins."""

    def __init__(self, plugin_dir: Path, entrypoint: str, op_name: str) -> None:
        self.plugin_dir = Path(plugin_dir).resolve()
        self.entrypoint = entrypoint
        self.op_name = op_name
        self._fn = None

    def _resolve(self):
        if self._fn is None:
            self._fn = _load_entrypoint_callable(self.plugin_dir, self.entrypoint, self.op_name)
        return self._fn

    def __call__(self, inputs: dict[str, Any], params: BaseModel, ctx: StepContext) -> dict[str, Any]:
        fn = self._resolve()
        return fn(inputs, params, ctx)


def load_external_plugin(
    plugin_dir: str | Path,
    *,
    scope: Literal["user", "project", "custom"] = "custom",
) -> ExternalPluginRecord:
    """Load and register one external operator from ``plugin_dir/plugin.json``."""
    pdir = Path(plugin_dir).expanduser().resolve()
    manifest_path = pdir / PLUGIN_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing {PLUGIN_MANIFEST_FILENAME} in {pdir}")

    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = ExternalPluginManifest.model_validate(raw_manifest)
    sha256 = compute_plugin_sha256(pdir)

    existing = EXTERNAL_PLUGINS.get(manifest.op)
    if existing is not None and manifest.op in REGISTRY:
        if existing.sha256 == sha256 and existing.plugin_dir == pdir:
            return existing
        # Hot-reload updated external plugin or project-local override
        REGISTRY.pop(manifest.op, None)

    params_model = synthesize_params_model(manifest.op, manifest.params)

    # Validate entrypoint eagerly so broken plugins surface immediately
    _load_entrypoint_callable(pdir, manifest.entrypoint, manifest.op)
    runner = _ExternalPluginRunner(pdir, manifest.entrypoint, manifest.op)

    provenance = {
        "external_plugin": "true",
        "plugin_sha256": sha256,
        "plugin_dir": str(pdir),
        "scope": scope,
        **({"category": manifest.category} if manifest.category else {}),
    }

    register(
        manifest.op,
        version=manifest.version,
        params_model=params_model,
        inputs=dict(manifest.inputs),
        outputs=dict(manifest.outputs),
        shard=manifest.shard,
        description=manifest.description or f"External plugin {manifest.op}",
        provenance=provenance,
    )(runner)

    rec = ExternalPluginRecord(
        op=manifest.op,
        version=manifest.version,
        sha256=sha256,
        plugin_dir=pdir,
        entrypoint=manifest.entrypoint,
        scope=scope,
    )
    EXTERNAL_PLUGINS[manifest.op] = rec
    logger.info("Loaded external plugin %r v%s (%s, %s)", rec.op, rec.version, scope, sha256[:12])
    return rec


def _scan_plugins_root(root: Path, scope: Literal["user", "project", "custom"]) -> list[ExternalPluginRecord]:
    if not root.is_dir():
        return []
    loaded: list[ExternalPluginRecord] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        if not (child / PLUGIN_MANIFEST_FILENAME).is_file():
            continue
        loaded.append(load_external_plugin(child, scope=scope))
    return loaded


def load_external_plugins(
    project_dir: str | Path | None = None,
    *,
    include_user: bool = True,
    extra_dirs: Sequence[str | Path] = (),
) -> list[ExternalPluginRecord]:
    """Discover and register external plugins from user, project, and extra roots."""
    records: list[ExternalPluginRecord] = []
    if include_user:
        records.extend(_scan_plugins_root(user_plugins_dir(), "user"))
    if project_dir is not None:
        proj_plugins = Path(project_dir).expanduser().resolve() / "plugins"
        records.extend(_scan_plugins_root(proj_plugins, "project"))
    for d in extra_dirs:
        p = Path(d).expanduser().resolve()
        if (p / PLUGIN_MANIFEST_FILENAME).is_file():
            records.append(load_external_plugin(p, scope="custom"))
        else:
            records.extend(_scan_plugins_root(p, "custom"))
    return records


def stamp_external_plugins(
    pipeline: Mapping[str, Any],
) -> dict[str, Any]:
    """Return a copy of ``pipeline`` with ``external_plugins`` hashes recorded for any used plugin ops."""
    out = dict(pipeline)
    steps = out.get("steps") or []
    used_ext: dict[str, dict[str, str]] = {}
    for step in steps:
        if not isinstance(step, Mapping):
            continue
        op_name = str(step.get("op", ""))
        rec = EXTERNAL_PLUGINS.get(op_name)
        if rec is not None:
            used_ext[op_name] = {
                "version": rec.version,
                "sha256": rec.sha256,
                "scope": rec.scope,
            }
    if used_ext:
        out["external_plugins"] = used_ext
    return out


def verify_external_plugins_lock(pipeline: Mapping[str, Any]) -> list[str]:
    """Verify ``pipeline['external_plugins']`` hashes against currently loaded plugins."""
    pinned = pipeline.get("external_plugins")
    if not pinned:
        return []
    if not isinstance(pinned, Mapping):
        return ["'external_plugins' must be a JSON object"]

    errors: list[str] = []
    for op_name, meta in pinned.items():
        if op_name not in REGISTRY:
            errors.append(f"external plugin {op_name!r} required by pipeline is not loaded")
            continue
        expected_sha = meta.get("sha256") if isinstance(meta, Mapping) else None
        spec = REGISTRY[op_name]
        actual_sha = spec.provenance.get("plugin_sha256")
        if expected_sha and actual_sha and expected_sha != actual_sha:
            errors.append(
                f"external plugin {op_name!r} hash mismatch: pipeline pinned {expected_sha[:12]}, "
                f"loaded {actual_sha[:12]}"
            )
    return errors
