"""Tiered L0/L1 context builders, explicit QC telemetry, and visual window pruning.

Designed for lightweight VLM / MoE models:
- Keeps per-turn L0 prompt context compact (~250–350 tokens) with explicit
  quantitative QC flags so small models do not have to guess cell counts or
  area ratios visually.
- Uses a pluggable :data:`CONTEXT_PROVIDERS` registry instead of hardcoded
  domain switches so future modules (Batch/Plate, Tile Scan, Analysis &
  Plotting) inject their own summaries dynamically.
- Prunes stale images from conversation history into 1-line text summaries.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import polars as pl
from pydantic import BaseModel
from scipy import ndimage as ndi

from momia3.pipeline.dag import (
    DagExecutionResult,
    DagOpDescriptor,
    DagWorkflow,
)

__all__ = [
    "CONTEXT_PROVIDERS",
    "ContextProvider",
    "QcTelemetry",
    "build_node_l0_context",
    "build_roi_l0_context",
    "compact_param_hints",
    "compute_cells_qc_flags",
    "prune_conversation_images",
    "register_context_provider",
]

ContextProvider = Callable[[Mapping[str, Any]], dict[str, Any] | None]
CONTEXT_PROVIDERS: dict[str, ContextProvider] = {}


def register_context_provider(name: str, provider: ContextProvider) -> None:
    """Register an extension L0 context provider for future modules."""
    CONTEXT_PROVIDERS[str(name)] = provider


@dataclass
class QcTelemetry:
    """Compact rule-based QC summary computed deterministically on the host."""

    n_objects: int = 0
    fg_fraction: float | None = None
    area_p10: float | None = None
    area_p50: float | None = None
    area_p90: float | None = None
    pixel_microns: float | None = None
    large_clump_count: int = 0
    small_debris_count: int = 0
    touching_edge_ratio: float | None = None
    branched_ratio: float | None = None
    failed_midline_count: int = 0
    length_p50_um: float | None = None
    largest_anomaly_yx: tuple[float, float] | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "n_objects": self.n_objects,
            "warnings": list(self.warnings),
        }
        if self.fg_fraction is not None:
            payload["fg_fraction"] = round(self.fg_fraction, 4)
        if self.area_p50 is not None:
            payload["area_px"] = {
                "p10": round(self.area_p10 or 0.0, 1),
                "p50": round(self.area_p50, 1),
                "p90": round(self.area_p90 or 0.0, 1),
            }
            if self.pixel_microns is not None and self.pixel_microns > 0:
                px2 = float(self.pixel_microns) ** 2
                payload["area_um2"] = {
                    "p10": round((self.area_p10 or 0.0) * px2, 3),
                    "p50": round(self.area_p50 * px2, 3),
                    "p90": round((self.area_p90 or 0.0) * px2, 3),
                }
        if self.large_clump_count:
            payload["large_clump_count"] = self.large_clump_count
        if self.small_debris_count:
            payload["small_debris_count"] = self.small_debris_count
        if self.touching_edge_ratio is not None:
            payload["touching_edge_ratio"] = round(self.touching_edge_ratio, 3)
        if self.branched_ratio is not None:
            payload["branched_ratio"] = round(self.branched_ratio, 3)
        if self.failed_midline_count:
            payload["failed_midline_count"] = self.failed_midline_count
        if self.length_p50_um is not None:
            payload["length_p50_um"] = round(self.length_p50_um, 3)
        if self.largest_anomaly_yx is not None:
            payload["largest_anomaly_yx"] = [
                round(self.largest_anomaly_yx[0], 1),
                round(self.largest_anomaly_yx[1], 1),
            ]
        return payload


def compute_cells_qc_flags(
    cells_df: pl.DataFrame | None = None,
    label_stack: np.ndarray | None = None,
    *,
    mask: np.ndarray | None = None,
    min_area_px: float = 15.0,
    clump_factor: float = 2.4,
    pixel_microns: float | None = None,
) -> QcTelemetry:
    """Compute deterministic QC metrics and warning flags from labels/mask/cells."""
    qc = QcTelemetry(
        pixel_microns=(
            float(pixel_microns)
            if pixel_microns is not None and float(pixel_microns) > 0
            else None
        )
    )

    lbl = np.asarray(label_stack) if label_stack is not None else None
    if lbl is not None and lbl.ndim == 2 and lbl.size > 0:
        fg = lbl > 0
        qc.fg_fraction = float(np.count_nonzero(fg)) / float(lbl.size)
        uids = np.unique(lbl)
        uids = uids[uids > 0]
        qc.n_objects = int(len(uids))
        if uids.size > 0:
            areas = ndi.sum_labels(np.ones(lbl.shape, dtype=np.float64), lbl, index=uids)
            areas = np.asarray(areas, dtype=np.float64)
            qc.area_p10, qc.area_p50, qc.area_p90 = [
                float(v) for v in np.percentile(areas, [10.0, 50.0, 90.0])
            ]
            qc.small_debris_count = int(np.count_nonzero(areas < float(min_area_px)))
            if qc.n_objects >= 3 and qc.area_p50 > 0:
                clump_thresh = float(clump_factor) * qc.area_p50
                clump_idx = np.flatnonzero(areas > clump_thresh)
                qc.large_clump_count = int(len(clump_idx))
                if clump_idx.size > 0:
                    target_lid = int(uids[clump_idx[int(np.argmax(areas[clump_idx]))]])
                    cy, cx = ndi.center_of_mass(lbl == target_lid)
                    if np.isfinite(cy) and np.isfinite(cx):
                        qc.largest_anomaly_yx = (float(cy), float(cx))
            if qc.largest_anomaly_yx is None and areas.size > 0:
                max_lid = int(uids[int(np.argmax(areas))])
                cy, cx = ndi.center_of_mass(lbl == max_lid)
                if np.isfinite(cy) and np.isfinite(cx):
                    qc.largest_anomaly_yx = (float(cy), float(cx))

            border_mask = np.zeros(lbl.shape, dtype=bool)
            border_mask[0, :] = True
            border_mask[-1, :] = True
            border_mask[:, 0] = True
            border_mask[:, -1] = True
            border_ids = set(np.unique(lbl[border_mask]).tolist()) - {0}
            qc.touching_edge_ratio = float(len(border_ids)) / float(len(uids))
    elif mask is not None and np.asarray(mask).size > 0:
        m = np.asarray(mask) != 0
        qc.fg_fraction = float(np.count_nonzero(m)) / float(m.size)
        labeled, n_cc = ndi.label(m)
        qc.n_objects = int(n_cc)
        if n_cc > 0:
            qc = compute_cells_qc_flags(
                cells_df,
                labeled,
                min_area_px=min_area_px,
                clump_factor=clump_factor,
                pixel_microns=pixel_microns,
            )
            return qc

    if cells_df is not None and not cells_df.is_empty():
        if qc.n_objects == 0:
            qc.n_objects = int(cells_df.height)
        if "area" in cells_df.columns and qc.area_p50 is None:
            areas = cells_df["area"].drop_nulls().to_numpy()
            if areas.size > 0:
                qc.area_p10, qc.area_p50, qc.area_p90 = [
                    float(v) for v in np.percentile(areas, [10.0, 50.0, 90.0])
                ]
                qc.small_debris_count = int(np.count_nonzero(areas < float(min_area_px)))
                if len(areas) >= 3 and qc.area_p50 > 0:
                    qc.large_clump_count = int(np.count_nonzero(areas > float(clump_factor) * qc.area_p50))
        if "touching_edge" in cells_df.columns and qc.touching_edge_ratio is None:
            qc.touching_edge_ratio = float(cells_df["touching_edge"].cast(pl.Float64).mean() or 0.0)
        if "branched" in cells_df.columns:
            qc.branched_ratio = float(cells_df["branched"].cast(pl.Float64).mean() or 0.0)
        if "length_um" in cells_df.columns:
            lengths = cells_df["length_um"].drop_nulls().to_numpy()
            if lengths.size > 0:
                qc.failed_midline_count = int(cells_df.height - len(lengths))
                qc.length_p50_um = float(np.median(lengths))

    # Build crisp warning labels
    over_segmented_noise = False
    if qc.fg_fraction is not None:
        if qc.fg_fraction == 0.0 or qc.n_objects == 0:
            qc.warnings.append("EMPTY_FOREGROUND: 0 objects detected")
        elif qc.fg_fraction > 0.60:
            over_segmented_noise = True
            qc.warnings.append(
                f"OVER_SEGMENTED: foreground covers {qc.fg_fraction * 100:.1f}% of ROI (possible polarity flip)"
            )
        elif qc.fg_fraction > 0.40 and qc.n_objects >= 20:
            over_segmented_noise = True
            qc.warnings.append(
                f"OVER_SEGMENTED_NOISE: foreground covers {qc.fg_fraction * 100:.1f}% across {qc.n_objects} objects (check intensity normalization, threshold offset, or polarity)"
            )
    if qc.area_p50 is not None and qc.pixel_microns is not None and qc.n_objects >= 10:
        area_p50_um2 = qc.area_p50 * (qc.pixel_microns ** 2)
        if area_p50_um2 < 0.45:
            qc.warnings.append(
                f"FRAGMENTATION: median object area {area_p50_um2:.2f} um^2 ({qc.area_p50:.0f} px) across {qc.n_objects} objects (check normalization, threshold, or declump)"
            )
    if qc.large_clump_count > 0 and not over_segmented_noise:
        qc.warnings.append(
            f"CLUMPS: {qc.large_clump_count} object(s) > {clump_factor:.1f}x median area (consider tuning declump/threshold)"
        )
    if qc.n_objects > 0 and qc.small_debris_count / float(qc.n_objects) >= 0.25:
        qc.warnings.append(
            f"DEBRIS: {qc.small_debris_count}/{qc.n_objects} objects < {min_area_px:g} px"
        )
    if qc.touching_edge_ratio is not None and qc.touching_edge_ratio >= 0.40 and qc.n_objects >= 4:
        qc.warnings.append(
            f"HIGH_BORDER_TOUCH: {qc.touching_edge_ratio * 100:.0f}% touch ROI border"
        )
    if qc.failed_midline_count > 0:
        qc.warnings.append(f"MIDLINE_FAILS: {qc.failed_midline_count} cell(s) lack midline")
    if qc.branched_ratio is not None and qc.branched_ratio >= 0.25 and qc.n_objects >= 4:
        qc.warnings.append(f"HIGH_BRANCHED: {qc.branched_ratio * 100:.0f}% branched")

    return qc


def _extract_field_constraint(field_info: Any) -> dict[str, Any]:
    """Extract compact scalar bounds/choices from a Pydantic v2 FieldInfo."""
    hint: dict[str, Any] = {}
    ann = getattr(field_info, "annotation", None)
    origin = getattr(ann, "__origin__", None)
    if str(origin).endswith("Literal"):
        args = getattr(ann, "__args__", ())
        hint["choices"] = list(args)
    for meta in getattr(field_info, "metadata", ()):
        for attr in ("ge", "gt", "le", "lt"):
            if hasattr(meta, attr):
                val = getattr(meta, attr)
                if val is not None:
                    hint[attr] = val
    desc = getattr(field_info, "description", None)
    if desc:
        hint["desc"] = str(desc)[:72]
    return hint


def compact_param_hints(
    params_model: type[BaseModel],
    current_params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a concise parameter dictionary with values and tight bounds/choices."""
    vals = dict(current_params or {})
    out: dict[str, Any] = {}
    for name, finfo in params_model.model_fields.items():
        entry: dict[str, Any] = {"value": vals.get(name, finfo.default)}
        entry.update(_extract_field_constraint(finfo))
        out[name] = entry
    return out


def _collect_extension_context(state: Mapping[str, Any]) -> dict[str, Any]:
    extra: dict[str, Any] = {}
    for name, provider in CONTEXT_PROVIDERS.items():
        try:
            res = provider(state)
            if res:
                extra[name] = res
        except Exception:
            continue
    return extra


def build_roi_l0_context(
    *,
    bounds: tuple[int, int, int, int],
    channel_stats: Sequence[Any] = (),
    pixel_microns: float | None = None,
    workflow: DagWorkflow | None = None,
    last_result: DagExecutionResult | None = None,
    project_summary: Mapping[str, Any] | None = None,
    state_for_providers: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build compact L0 context (~250–350 tokens) for initial ROI perception."""
    ctx: dict[str, Any] = {
        "bounds_yxyx": list(bounds),
        "roi_size_hw": [int(bounds[1] - bounds[0]), int(bounds[3] - bounds[2])],
        "pixel_microns": pixel_microns,
        "channels": [
            {
                "name": getattr(c, "name", c.get("name") if isinstance(c, Mapping) else str(c)),
                "polarity": getattr(c, "polarity_hint", c.get("polarity_hint") if isinstance(c, Mapping) else None),
                "snr": getattr(c, "snr_est", c.get("snr_est") if isinstance(c, Mapping) else None),
            }
            for c in channel_stats
        ],
    }
    if project_summary:
        ctx["project"] = {
            k: project_summary[k]
            for k in ("name", "n_fovs", "channels", "calibrations", "labeled_fovs")
            if k in project_summary
        }
    if workflow is not None:
        ctx["workflow"] = {
            "name": workflow.name,
            "active_node": workflow.active_node,
            "nodes": [
                {"id": n.id, "op": n.op, "bypass": n.bypass}
                for n in workflow.nodes
            ],
        }
    if last_result is not None:
        focus = last_result.focused_node_id
        fout = last_result.node_outputs.get(focus) if focus else None
        lbl_arr = fout.data if (fout is not None and fout.kind == "labels") else None
        mask_arr = fout.data if (fout is not None and fout.kind == "mask") else None
        qc = compute_cells_qc_flags(
            last_result.cells_table,
            lbl_arr,
            mask=mask_arr,
            pixel_microns=pixel_microns,
        )
        ctx["qc"] = qc.to_dict()

    if state_for_providers:
        extra = _collect_extension_context(state_for_providers)
        if extra:
            ctx["extensions"] = extra
    return ctx


def build_node_l0_context(
    node_id: str,
    workflow: DagWorkflow,
    catalog: Mapping[str, DagOpDescriptor],
    last_result: DagExecutionResult | None = None,
    *,
    max_hops: int = 1,
    pixel_microns: float | None = None,
    state_for_providers: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build focused L0 node context with compact param hints, 1-hop lineage, and QC."""
    nmap = workflow.node_map()
    node = nmap.get(node_id)
    if node is None:
        raise KeyError(f"Node {node_id!r} not found in workflow.")

    desc = catalog.get(node.op)
    params_hint = (
        compact_param_hints(desc.params_model, node.params)
        if desc is not None
        else {"raw": dict(node.params)}
    )

    # Collect 1..max_hops upstream and downstream neighbors
    up_adj: dict[str, list[tuple[str, str]]] = {nid: [] for nid in nmap}
    dn_adj: dict[str, list[tuple[str, str]]] = {nid: [] for nid in nmap}
    for e in workflow.edges:
        if e.src_node in nmap and e.dst_node in nmap:
            up_adj[e.dst_node].append((e.src_node, f"{e.src_port}->{e.dst_port}"))
            dn_adj[e.src_node].append((e.dst_node, f"{e.src_port}->{e.dst_port}"))

    def _neighborhood(adj: dict[str, list[tuple[str, str]]]) -> list[dict[str, Any]]:
        seen: set[str] = {node_id}
        frontier = list(adj.get(node_id, []))
        items: list[dict[str, Any]] = []
        hop = 1
        while frontier and hop <= max_hops:
            next_frontier: list[tuple[str, str]] = []
            for nid, wire in frontier:
                if nid in seen:
                    continue
                seen.add(nid)
                nb = nmap[nid]
                nb_out = last_result.node_outputs.get(nid) if last_result else None
                items.append(
                    {
                        "id": nid,
                        "op": nb.op,
                        "hop": hop,
                        "wire": wire,
                        "params": dict(nb.params),
                        "summary": nb_out.summary if nb_out else None,
                    }
                )
                next_frontier.extend(adj.get(nid, []))
            frontier = next_frontier
            hop += 1
        return items

    out_rec = last_result.node_outputs.get(node_id) if last_result else None
    lbl_arr = out_rec.data if (out_rec is not None and out_rec.kind == "labels") else None
    mask_arr = out_rec.data if (out_rec is not None and out_rec.kind == "mask") else None
    cells_tbl = (
        out_rec.cells_table
        if (out_rec is not None and out_rec.cells_table is not None)
        else (last_result.cells_table if last_result else None)
    )
    qc = compute_cells_qc_flags(
        cells_tbl,
        lbl_arr,
        mask=mask_arr,
        pixel_microns=pixel_microns,
    )

    ctx: dict[str, Any] = {
        "node": {
            "id": node.id,
            "op": node.op,
            "title": node.title,
            "bypass": node.bypass,
            "description": desc.description if desc else "",
            "inputs": [p.name for p in desc.inputs] if desc else [],
            "outputs": [p.name for p in desc.outputs] if desc else [],
            "params": params_hint,
        },
        "upstream": _neighborhood(up_adj),
        "downstream": _neighborhood(dn_adj),
        "execution": {
            "summary": out_rec.summary if out_rec else "not_executed",
            "elapsed_ms": round(out_rec.elapsed_ms, 2) if out_rec else None,
            "cached": out_rec.cached if out_rec else False,
        },
        "qc": qc.to_dict(),
    }
    if state_for_providers:
        extra = _collect_extension_context(state_for_providers)
        if extra:
            ctx["extensions"] = extra
    return ctx


def prune_conversation_images(
    messages: Sequence[Mapping[str, Any]],
    *,
    keep_recent_turns: int = 1,
) -> list[dict[str, Any]]:
    """Strip image payloads from older turns, replacing them with 1-line text notes.

    Supports both OpenAI-style multimodal ``content`` part lists
    (``{"type": "image_url", ...}``) and internal ``attachments`` lists.
    """
    keep_n = max(0, int(keep_recent_turns))
    has_img_indices: list[int] = []
    copied: list[dict[str, Any]] = [copy.deepcopy(dict(m)) for m in messages]

    for idx, msg in enumerate(copied):
        content = msg.get("content")
        atts = msg.get("attachments")
        has_part = isinstance(content, list) and any(
            isinstance(p, Mapping) and p.get("type") in ("image_url", "image", "input_image")
            for p in content
        )
        has_att = isinstance(atts, list) and len(atts) > 0
        if has_part or has_att:
            has_img_indices.append(idx)

    prune_indices = set(has_img_indices[:-keep_n]) if keep_n > 0 else set(has_img_indices)

    for idx in prune_indices:
        msg = copied[idx]
        content = msg.get("content")
        if isinstance(content, list):
            new_parts: list[Any] = []
            for part in content:
                if isinstance(part, Mapping) and part.get("type") in ("image_url", "image", "input_image"):
                    cap = str(part.get("caption") or part.get("alt") or "visual snapshot")
                    new_parts.append({"type": "text", "text": f"[Image pruned: {cap}]"})
                else:
                    new_parts.append(part)
            msg["content"] = new_parts
        atts = msg.get("attachments")
        if isinstance(atts, list) and atts:
            captions = [
                str(a.get("caption") if isinstance(a, Mapping) else getattr(a, "caption", "snapshot"))
                for a in atts
            ]
            note = " | ".join(f"[Image pruned: {c}]" for c in captions)
            existing = msg.get("content")
            if isinstance(existing, str):
                msg["content"] = f"{existing}\n{note}".strip()
            msg["attachments"] = []
    return copied
