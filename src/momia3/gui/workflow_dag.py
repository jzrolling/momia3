"""ComfyUI-style interactive DAG node canvas for momia3.

Nodes stay ultra-compact (title, category color bar, typed ports, and an ROI
micro-thumbnail + timing readout — no stacked parameter widgets). Left- or
right-clicking a node focuses its output in napari and opens its dedicated
parameter inspector, while the underlying Workflow JSON remains tucked away in
an on-demand modal for advanced users.
"""

from __future__ import annotations

import copy
import json
import uuid
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from napari.layers import Image, Labels, Points, Shapes
from qtpy.QtCore import QEvent, QPointF, QRectF, QSize, Qt, QThreadPool, QTimer, Signal
from qtpy.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPainterPath, QPen
from qtpy.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsObject,
    QGraphicsPathItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)
from skimage.measure import label as cc_label

from momia3.ops.segment import compute_dist

from .dag_engine import (
    MAX_LIVE_DAG_PIXELS,
    OP_GROUP_ORDER,
    PORT_COLORS,
    BoundedDagCache,
    DagEdgeSpec,
    DagExecutionResult,
    DagNodeOutput,
    DagNodeSpec,
    DagOpDescriptor,
    DagPort,
    DagWorker,
    DagWorkflow,
    build_dag_catalog,
    build_dag_template,
    dag_ports_compatible,
    topological_sort_dag,
)
from .icons import line_icon
from .node_inspector import NodeParamInspector, WorkflowJsonDialog
from .theme import DARK, Palette, Tokens, build_stylesheet

__all__ = [
    "DagGraphicsView",
    "DagNodeItem",
    "DagWireItem",
    "OperatorSearchDialog",
    "WorkflowDagPanel",
]

DAG_PREVIEW_LAYER = "dag:preview"
DAG_RESULT_LAYER = "dag:result"
NODE_W = 164.0
NODE_H = 104.0
HEADER_H = 24.0
SOCKET_R = 5.5

_CAT_ACCENTS: dict[str, tuple[str, str]] = {
    "source": ("op-calibrate", "#9ca3af"),
    "calibration": ("op-calibrate", "#9e9e9e"),
    "enhance": ("op-enhance", "#63e0e0"),
    "segment": ("op-segment", "#2196f3"),
    "geometry": ("op-geometry", "#4caf50"),
    "measure": ("op-measure", "#b388ff"),
    "characterize": ("op-characterize", "#ffb300"),
}


def _auto_clims(arr: np.ndarray) -> tuple[float, float]:
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return (0.0, 1.0)
    lo, hi = float(np.percentile(finite, 1.0)), float(np.percentile(finite, 99.5))
    if hi <= lo:
        lo, hi = float(finite.min()), float(finite.max())
    if hi <= lo:
        hi = lo + 1.0
    return (lo, hi)


class _DagSocketItem(QGraphicsEllipseItem):
    """Typed circular input or output socket anchored on a ``DagNodeItem``."""

    def __init__(
        self,
        node_id: str,
        port: DagPort,
        is_output: bool,
        parent: DagNodeItem,
    ) -> None:
        super().__init__(-SOCKET_R, -SOCKET_R, SOCKET_R * 2, SOCKET_R * 2, parent)
        self.node_id = node_id
        self.port = port
        self.is_output = is_output
        color = QColor(PORT_COLORS.get(port.kind, "#9e9e9e"))
        self.setBrush(QBrush(color))
        self.setPen(QPen(QColor("#111318"), 1.3))
        self.setAcceptHoverEvents(True)
        self.setToolTip(f"{'OUT' if is_output else 'IN'} · {port.name} ({port.kind})")
        self.setZValue(3)

    def hoverEnterEvent(self, event) -> None:
        self.setScale(1.3)
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event) -> None:
        self.setScale(1.0)
        super().hoverLeaveEvent(event)


class DagWireItem(QGraphicsPathItem):
    """Cubic Bézier connection colored by source port type."""

    def __init__(self, edge: DagEdgeSpec, kind: str = "image") -> None:
        super().__init__()
        self.edge = edge
        self.kind = kind
        self._highlighted = False
        self.setZValue(1)
        self.setFlag(QGraphicsItem.ItemIsSelectable, True)
        self.set_highlighted(False)

    def set_highlighted(self, highlighted: bool) -> None:
        self._highlighted = highlighted
        color = QColor(PORT_COLORS.get(self.kind, "#8ea4b8"))  # type: ignore[arg-type]
        if not highlighted:
            color.setAlpha(185)
        pen = QPen(color, 2.8 if highlighted else 1.9)
        pen.setCapStyle(Qt.RoundCap)
        self.setPen(pen)

    def update_endpoints(self, p1: QPointF, p2: QPointF) -> None:
        span_x = p2.x() - p1.x()
        span_y = p2.y() - p1.y()
        chord = float(np.hypot(span_x, span_y))
        path = QPainterPath(p1)

        if chord < 1e-3:
            self.setPath(path)
            return

        if span_x >= 0.0:
            # Keep horizontal handles strictly <= span_x / 2 so c1.x <= c2.x
            # and close-range connections never fold back or form a kink.
            dx = min(96.0, span_x * 0.5)
            path.cubicTo(p1.x() + dx, p1.y(), p2.x() - dx, p2.y(), p2.x(), p2.y())
        else:
            # Backward connection: sweep smoothly around instead of kinking on itself.
            dx = min(100.0, max(26.0, chord * 0.42))
            lift = (26.0 if span_y >= 0.0 else -26.0) if abs(span_y) < 36.0 else 0.0
            path.cubicTo(
                p1.x() + dx,
                p1.y() + lift,
                p2.x() - dx,
                p2.y() - lift,
                p2.x(),
                p2.y(),
            )
        self.setPath(path)


class DagNodeItem(QGraphicsObject):
    """Compact ComfyUI-style node card with micro-thumbnail and zero stacked params."""

    clicked = Signal(str)
    agent_requested = Signal(str)
    context_requested = Signal(str, QPointF)
    moved = Signal(str, float, float)
    wire_drag_started = Signal(str, str, str, bool, QPointF)

    def __init__(
        self,
        spec: DagNodeSpec,
        desc: DagOpDescriptor | None,
        palette: Palette = DARK,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.desc = desc
        self.node_id = spec.id
        self._palette = palette
        self._hovered = False
        self.is_focused = False
        self.thumbnail: QImage | None = None
        self.node_h = NODE_H
        self._thumb_draw_size: tuple[float, float] = (NODE_W - 32.0, 52.0)
        self.summary_text = spec.op.split(".")[-1]
        self.time_text = "—"
        self.input_sockets: dict[str, _DagSocketItem] = {}
        self.output_sockets: dict[str, _DagSocketItem] = {}

        self.setPos(spec.x, spec.y)
        self.setZValue(2)
        self.setFlags(
            QGraphicsItem.ItemIsMovable
            | QGraphicsItem.ItemIsSelectable
            | QGraphicsItem.ItemSendsGeometryChanges
        )
        self.setAcceptHoverEvents(True)
        self._build_sockets()

    def set_palette(self, palette: Palette) -> None:
        self._palette = palette
        self.update()

    def hoverEnterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().hoverLeaveEvent(event)

    def _build_sockets(self) -> None:
        if self.desc is None:
            return
        in_ports = self.desc.inputs
        out_ports = self.desc.outputs
        for i, port in enumerate(in_ports):
            sock = _DagSocketItem(self.node_id, port, False, self)
            y_pos = HEADER_H + 14.0 + i * 16.0
            sock.setPos(0.0, min(NODE_H - 12.0, y_pos))
            self.input_sockets[port.name] = sock
        for i, port in enumerate(out_ports):
            sock = _DagSocketItem(self.node_id, port, True, self)
            y_pos = HEADER_H + 22.0 + i * 16.0
            sock.setPos(NODE_W, min(NODE_H - 12.0, y_pos))
            self.output_sockets[port.name] = sock

    def socket_scene_pos(self, port_name: str, is_output: bool) -> QPointF:
        sock = self.output_sockets.get(port_name) if is_output else self.input_sockets.get(port_name)
        if sock is not None:
            return sock.scenePos()
        return self.scenePos() + QPointF(NODE_W if is_output else 0.0, HEADER_H + 22.0)

    def update_output(self, out: DagNodeOutput | None) -> None:
        avail_w = NODE_W - 32.0
        max_h = 84.0
        min_h = 34.0
        if out is None:
            self.thumbnail = None
            self._thumb_draw_size = (avail_w, 52.0)
            self.time_text = "—"
            self.summary_text = self.spec.op.split(".")[-1]
            new_h = NODE_H
        else:
            self.thumbnail = out.thumbnail
            self.time_text = "⚡ cached" if out.cached else f"{out.elapsed_ms:.1f}ms"
            self.summary_text = out.summary
            self.setToolTip(out.summary if out.summary.startswith("err:") else "")
            if self.thumbnail is not None and not self.thumbnail.isNull():
                iw = max(1, int(self.thumbnail.width()))
                ih = max(1, int(self.thumbnail.height()))
                scale = min(avail_w / iw, max_h / ih)
                draw_w = max(24.0, float(iw) * scale)
                draw_h = max(min_h, float(ih) * scale)
                self._thumb_draw_size = (draw_w, draw_h)
                new_h = max(84.0, HEADER_H + 6.0 + draw_h + 22.0)
            else:
                self._thumb_draw_size = (avail_w, 52.0)
                new_h = NODE_H

        if abs(new_h - self.node_h) > 0.5:
            self.prepareGeometryChange()
            self.node_h = new_h
            for i, sock in enumerate(self.input_sockets.values()):
                sock.setPos(0.0, min(self.node_h - 12.0, HEADER_H + 14.0 + i * 16.0))
            for i, sock in enumerate(self.output_sockets.values()):
                sock.setPos(NODE_W, min(self.node_h - 12.0, HEADER_H + 22.0 + i * 16.0))
            self.moved.emit(self.node_id, self.spec.x, self.spec.y)
        self.update()

    def boundingRect(self) -> QRectF:
        return QRectF(-8.0, -4.0, NODE_W + 16.0, self.node_h + 8.0)

    def paint(self, painter: QPainter, _option: Any, _widget: Any = None) -> None:
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setOpacity(0.60 if self.spec.bypass else 1.0)

        p = self._palette
        is_err = self.summary_text.startswith("err:")
        rect = QRectF(0.0, 0.0, NODE_W, self.node_h)
        bg = QColor(p.dag_node)
        hdr_bg = QColor(p.dag_header)
        border_color = QColor(
            p.danger
            if is_err
            else (
                p.accent
                if self.is_focused
                else ("#a855f7" if self.spec.bypass else p.dag_node_border)
            )
        )
        pen = QPen(border_color, 2.0 if (self.is_focused or is_err) else 1.1)
        if self.spec.bypass:
            pen.setStyle(Qt.DashLine)

        painter.setBrush(bg)
        painter.setPen(pen)
        painter.drawRoundedRect(rect, 7.0, 7.0)

        # Header fill
        hdr_path = QPainterPath()
        hdr_path.addRoundedRect(QRectF(0.0, 0.0, NODE_W, HEADER_H), 7.0, 7.0)
        painter.fillPath(hdr_path, hdr_bg)
        painter.setPen(QPen(QColor(p.dag_node_border), 1.0))
        painter.drawLine(QPointF(1.0, HEADER_H), QPointF(NODE_W - 1.0, HEADER_H))

        cat = self.desc.category if self.desc else "enhance"
        _, cat_hex = _CAT_ACCENTS.get(cat, ("op-enhance", "#63e0e0"))
        painter.setBrush(QColor(cat_hex))
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(QPointF(11.0, HEADER_H / 2.0), 4.0, 4.0)

        # Title + Copilot ✦ button + eye badge
        painter.setPen(QColor(p.text))
        font = QFont()
        font.setPointSize(9)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(
            QRectF(20.0, 2.0, NODE_W - 62.0, HEADER_H - 4.0),
            Qt.AlignVCenter | Qt.AlignLeft,
            self.spec.title[:16],
        )

        # Micro ✦ Agent trigger button on node header
        agent_rect = self._agent_btn_rect()
        if self._hovered or self.is_focused:
            painter.setBrush(QColor(p.dag_node))
            painter.setPen(QPen(QColor(p.accent), 0.9))
            painter.drawRoundedRect(agent_rect, 3.0, 3.0)
        painter.setPen(QColor(p.accent if (self._hovered or self.is_focused) else p.text_dim))
        afont = QFont()
        afont.setPointSize(9)
        painter.setFont(afont)
        painter.drawText(agent_rect, Qt.AlignCenter, "✦")

        badge_color = (
            p.accent
            if self.is_focused
            else ("#c084fc" if self.spec.bypass else p.text_dim)
        )
        painter.setPen(QColor(badge_color))
        font.setPointSize(8)
        font.setBold(False)
        painter.setFont(font)
        badge_txt = "⊘" if self.spec.bypass else ("●" if self.is_focused else "○")
        painter.drawText(
            QRectF(NODE_W - 22.0, 2.0, 16.0, HEADER_H - 4.0),
            Qt.AlignCenter,
            badge_txt,
        )

        # Micro ROI preview area (sized proportionally to ROI aspect ratio)
        avail_w = NODE_W - 32.0
        draw_w, draw_h = self._thumb_draw_size
        tx = 16.0 + (avail_w - draw_w) * 0.5
        ty = HEADER_H + 6.0
        thumb_rect = QRectF(tx, ty, draw_w, draw_h)
        painter.setBrush(QColor(p.viewer_bg))
        painter.setPen(QPen(QColor(p.dag_node_border), 1.0))
        painter.drawRoundedRect(thumb_rect, 4.0, 4.0)
        if self.thumbnail is not None and not self.thumbnail.isNull():
            painter.drawImage(thumb_rect.adjusted(1.0, 1.0, -1.0, -1.0), self.thumbnail)
        else:
            is_warn = self.summary_text.startswith(("unwired", "waiting", "err:", "needs"))
            painter.setPen(QColor(p.danger if is_err else (p.warning if is_warn else p.text_dim)))
            msg = (
                "Error"
                if is_err
                else ("Needs wire" if self.summary_text in ("unwired", "waiting") else "No preview")
            )
            painter.drawText(thumb_rect, Qt.AlignCenter, msg)

        # Compact socket labels when hovered or focused (so multi-port nodes stay legible)
        if self._hovered or self.is_focused:
            s_font = QFont()
            s_font.setPointSize(7)
            painter.setFont(s_font)
            for name, sock in self.input_sockets.items():
                sy = sock.pos().y()
                tag_rect = QRectF(8.0, sy - 6.0, 56.0, 12.0)
                painter.setPen(Qt.NoPen)
                painter.setBrush(QColor(p.dag_header))
                painter.drawRoundedRect(tag_rect, 2.0, 2.0)
                painter.setPen(QColor(p.text))
                painter.drawText(tag_rect.adjusted(2.0, 0.0, 0.0, 0.0), Qt.AlignVCenter | Qt.AlignLeft, name[:10])

        # Footer summary + time
        is_warn = self.summary_text.startswith(("unwired", "waiting", "err:", "needs"))
        painter.setPen(QColor(p.danger if is_err else (p.warning if is_warn else p.text_dim)))
        font.setPointSize(8)
        painter.setFont(font)
        foot = QRectF(10.0, self.node_h - 19.0, NODE_W - 20.0, 16.0)
        painter.drawText(foot, Qt.AlignLeft | Qt.AlignVCenter, self.summary_text[:17])
        painter.drawText(foot, Qt.AlignRight | Qt.AlignVCenter, self.time_text)

    def itemChange(self, change: QGraphicsItem.GraphicsItemChange, value: Any) -> Any:
        if change == QGraphicsItem.ItemPositionHasChanged:
            pos = self.pos()
            self.spec.x = float(pos.x())
            self.spec.y = float(pos.y())
            self.moved.emit(self.node_id, self.spec.x, self.spec.y)
        return super().itemChange(change, value)

    @staticmethod
    def _agent_btn_rect() -> QRectF:
        return QRectF(NODE_W - 40.0, 3.0, 18.0, HEADER_H - 6.0)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            if self._agent_btn_rect().contains(event.pos()):
                self.clicked.emit(self.node_id)
                self.agent_requested.emit(self.node_id)
                event.accept()
                return
            for item in self.scene().items(event.scenePos()):
                if isinstance(item, _DagSocketItem) and item.node_id == self.node_id:
                    self.wire_drag_started.emit(
                        self.node_id, item.port.name, item.port.kind, item.is_output, item.scenePos()
                    )
                    event.accept()
                    return
            self.clicked.emit(self.node_id)
        super().mousePressEvent(event)

    def contextMenuEvent(self, event) -> None:
        self.clicked.emit(self.node_id)
        pos = QPointF(event.screenPos())
        event.accept()
        nid = self.node_id
        QTimer.singleShot(0, lambda: self.context_requested.emit(nid, pos))


_GROUP_ICONS: dict[str, tuple[str, str]] = {
    "Sources & Input": ("op-calibrate", "#9ca3af"),
    "Basic & Primary Filters": ("op-enhance", "#63e0e0"),
    "Calibration & Illumination": ("op-calibrate", "#94a3b8"),
    "Morphology": ("op-segment", "#38bdf8"),
    "Segmentation & Geometry": ("op-geometry", "#4caf50"),
    "Measure & Characterize": ("op-measure", "#b388ff"),
}


class OperatorSearchDialog(QDialog):
    """Structured two-pane operator browser organized by atomic function & source origin."""

    op_chosen = Signal(str)

    def __init__(
        self,
        catalog: Mapping[str, DagOpDescriptor],
        tokens: Tokens | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.catalog = catalog
        self.tokens = tokens or Tokens()
        self.setObjectName("OperatorBrowserDialog")
        self.setWindowTitle("Operator Library — Add Node")
        self.resize(self.tokens.px(780), self.tokens.px(520))
        self.setStyleSheet(build_stylesheet(self.tokens))

        root = QVBoxLayout(self)
        root.setContentsMargins(self.tokens.space(0.9), self.tokens.space(0.9), self.tokens.space(0.9), self.tokens.space(0.9))
        root.setSpacing(self.tokens.space(0.7))

        # Top instant filter bar + progressive-disclosure Advanced toggle
        top_bar = QHBoxLayout()
        top_bar.setSpacing(self.tokens.space(0.6))
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search ops or scenarios (FISH, BCP, GEMATRIA, 中轴, deconvolve, skimage)…")
        self.search.textChanged.connect(self._on_search_changed)
        top_bar.addWidget(self.search, 1)

        adv_count = sum(1 for d in self.catalog.values() if d.tier == "advanced")
        self.show_advanced_cb = QCheckBox(f"Show Advanced (+{adv_count})")
        self.show_advanced_cb.setChecked(False)
        self.show_advanced_cb.setToolTip(
            "Default view shows curated core microscopy operators. Check to browse all advanced/extended operators (Search always searches both)."
        )
        self.show_advanced_cb.toggled.connect(self._on_advanced_toggled)
        top_bar.addWidget(self.show_advanced_cb)
        root.addLayout(top_bar)

        # Body: left atomic-function group rail + right subgrouped operator tree
        body = QHBoxLayout()
        body.setSpacing(self.tokens.space(0.8))

        self.group_list = QListWidget()
        self.group_list.setObjectName("OpGroupList")
        self.group_list.setFixedWidth(self.tokens.px(220))
        self.group_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.group_list.currentRowChanged.connect(lambda *_: self._populate_tree())
        body.addWidget(self.group_list)

        self.tree_widget = QTreeWidget()
        self.tree_widget.setObjectName("OpBrowserTree")
        self.tree_widget.setColumnCount(3)
        self.tree_widget.setHeaderLabels(["Operator / Subgroup", "Source", "Ports"])
        self.tree_widget.setRootIsDecorated(True)
        self.tree_widget.setUniformRowHeights(False)
        self.tree_widget.setIndentation(14)
        self.tree_widget.header().setStretchLastSection(False)
        self.tree_widget.header().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tree_widget.header().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tree_widget.header().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.tree_widget.currentItemChanged.connect(self._on_tree_selection_changed)
        self.tree_widget.itemDoubleClicked.connect(lambda item, _col: self._accept_tree_item(item))
        body.addWidget(self.tree_widget, 1)

        root.addLayout(body, 1)

        # Bottom detail card + action button
        footer = QFrame()
        footer.setObjectName("QuickTuneCard")
        fl = QHBoxLayout(footer)
        fl.setContentsMargins(self.tokens.space(0.9), self.tokens.space(0.7), self.tokens.space(0.9), self.tokens.space(0.7))
        fl.setSpacing(self.tokens.space(0.8))

        info_col = QVBoxLayout()
        info_col.setSpacing(2)
        self.detail_title = QLabel("Select an operator")
        self.detail_title.setProperty("role", "title")
        info_col.addWidget(self.detail_title)

        self.detail_desc = QLabel("Browse atomic functional groups on the left, or type above to search.")
        self.detail_desc.setProperty("role", "dim")
        self.detail_desc.setWordWrap(True)
        info_col.addWidget(self.detail_desc)
        fl.addLayout(info_col, 1)

        self.add_btn = QPushButton("Add selected node")
        self.add_btn.setProperty("variant", "primary")
        self.add_btn.setEnabled(False)
        self.add_btn.clicked.connect(lambda: self._accept_tree_item(self.tree_widget.currentItem()))
        fl.addWidget(self.add_btn)

        root.addWidget(footer)

        self._populate_groups()
        self._populate_tree()
        self.search.setFocus()

    def _on_advanced_toggled(self, _checked: bool) -> None:
        cur_grp = self._selected_group()
        self._populate_groups()
        if cur_grp:
            self.select_group(cur_grp)
        self._populate_tree()

    def _visible_in_browse(self, desc: DagOpDescriptor, query: str) -> bool:
        if query:
            return True
        if self.show_advanced_cb.isChecked():
            return True
        return desc.tier == "core"

    def _populate_groups(self) -> None:
        self.group_list.clear()
        visible = [d for d in self.catalog.values() if self._visible_in_browse(d, "")]
        all_item = QListWidgetItem(f"All Operators   ({len(visible)})")
        all_item.setData(Qt.UserRole, "__all__")
        self.group_list.addItem(all_item)

        counts: dict[str, int] = {}
        for d in visible:
            counts[d.group] = counts.get(d.group, 0) + 1
        ordered_groups = list(OP_GROUP_ORDER) + [g for g in counts if g not in OP_GROUP_ORDER]
        for grp in ordered_groups:
            cnt = counts.get(grp, 0)
            if cnt == 0:
                continue
            icon_name, color = _GROUP_ICONS.get(grp, ("op-enhance", "#63e0e0"))
            item = QListWidgetItem(line_icon(icon_name, color, 14), f"{grp}   ({cnt})")
            item.setData(Qt.UserRole, grp)
            self.group_list.addItem(item)
        # Default to "Basic & Primary Filters" if present so first view is clean & focused
        default_row = 2 if self.group_list.count() > 2 else 0
        self.group_list.setCurrentRow(default_row)

    def _on_search_changed(self, text: str) -> None:
        if text.strip() and self.group_list.currentRow() != 0:
            self.group_list.blockSignals(True)
            self.group_list.setCurrentRow(0)
            self.group_list.blockSignals(False)
        self._populate_tree()

    def _selected_group(self) -> str:
        item = self.group_list.currentItem()
        if item is None:
            return "__all__"
        return str(item.data(Qt.UserRole) or "__all__")

    def select_group(self, group_name: str) -> None:
        """Select a functional group programmatically (also used in tests)."""
        for row in range(self.group_list.count()):
            it = self.group_list.item(row)
            if it is not None and it.data(Qt.UserRole) == group_name:
                self.group_list.setCurrentRow(row)
                break

    def _populate_tree(self) -> None:
        from momia3.pipeline.op_search import search_dag_catalog

        q = self.search.text().strip()
        grp_filter = self._selected_group()
        self.tree_widget.clear()

        subgroups: dict[tuple[str, str], list[DagOpDescriptor]] = {}
        if q:
            candidates = search_dag_catalog(
                self.catalog,
                q,
                include_unavailable=True,
            )
            for desc in candidates:
                if grp_filter != "__all__" and desc.group != grp_filter:
                    continue
                subgroups.setdefault((desc.group, desc.subgroup), []).append(desc)
        else:
            for desc in self.catalog.values():
                if not self._visible_in_browse(desc, ""):
                    continue
                if grp_filter != "__all__" and desc.group != grp_filter:
                    continue
                subgroups.setdefault((desc.group, desc.subgroup), []).append(desc)

        first_leaf: QTreeWidgetItem | None = None
        for (grp, subgrp), ops in subgroups.items():
            hdr_title = f"{subgrp}  ({len(ops)})" if grp_filter != "__all__" else f"{grp} › {subgrp}  ({len(ops)})"
            parent_item = QTreeWidgetItem([hdr_title, "", ""])
            parent_item.setFlags(Qt.ItemIsEnabled)
            font = parent_item.font(0)
            font.setBold(True)
            parent_item.setFont(0, font)
            parent_item.setForeground(0, QColor("#cbd5e1"))
            self.tree_widget.addTopLevelItem(parent_item)

            for desc in ops:
                icon_name, color = _CAT_ACCENTS.get(desc.category, ("op-enhance", "#63e0e0"))
                in_str = ",".join(p.kind for p in desc.inputs) or "src"
                out_str = ",".join(p.kind for p in desc.outputs)
                badges: list[str] = []
                if desc.tier == "advanced":
                    badges.append("adv")
                if not desc.available:
                    badges.append("requires torch")
                label_name = (
                    f"{desc.short_name}  [{' · '.join(badges)}]" if badges else desc.short_name
                )
                leaf = QTreeWidgetItem([label_name, f"[{desc.origin}]", f"{in_str} → {out_str}"])
                leaf.setIcon(0, line_icon(icon_name, "#64748b" if not desc.available else color, 14))
                leaf.setData(0, Qt.UserRole, desc.op)
                if not desc.available:
                    leaf.setForeground(0, QColor("#64748b"))
                    leaf.setForeground(1, QColor("#64748b"))
                    leaf.setForeground(2, QColor("#64748b"))
                    leaf.setToolTip(
                        0,
                        f"{desc.op} [{desc.origin}]\nUnavailable: {desc.unavailable_reason}\n{desc.description}",
                    )
                else:
                    leaf.setForeground(1, QColor("#7dd3fc" if "skimage" in desc.origin or "scipy" in desc.origin or "torch" in desc.origin else "#9ca3af"))
                    leaf.setForeground(2, QColor("#9ca3af"))
                    leaf.setToolTip(0, f"{desc.op} [{desc.origin}]\n{desc.description}")
                parent_item.addChild(leaf)
                if first_leaf is None:
                    first_leaf = leaf
            parent_item.setExpanded(True)

        if first_leaf is not None:
            self.tree_widget.setCurrentItem(first_leaf)
        else:
            self._on_tree_selection_changed(None, None)

    def _on_tree_selection_changed(self, current: QTreeWidgetItem | None, _prev: QTreeWidgetItem | None) -> None:
        op = current.data(0, Qt.UserRole) if current is not None else None
        desc = self.catalog.get(str(op)) if op else None
        if desc is None:
            self.detail_title.setText("No matching operator")
            self.detail_desc.setText("Try another search term or switch functional group on the left.")
            self.add_btn.setEnabled(False)
            return
        in_str = ", ".join(f"{p.name}:{p.kind}" for p in desc.inputs) or "source"
        out_str = ", ".join(f"{p.name}:{p.kind}" for p in desc.outputs)
        self.detail_title.setText(f"{desc.op}   [{desc.origin}]   ({in_str} → {out_str})")
        if not desc.available:
            self.detail_desc.setText(
                f"⚠ Unavailable: {desc.unavailable_reason} — {desc.group} › {desc.subgroup} — {desc.description}"
            )
            self.add_btn.setEnabled(False)
        else:
            self.detail_desc.setText(f"{desc.group} › {desc.subgroup} — {desc.description}")
            self.add_btn.setEnabled(True)

    def _accept_tree_item(self, item: QTreeWidgetItem | None) -> None:
        if item is None:
            return
        op = item.data(0, Qt.UserRole)
        desc = self.catalog.get(str(op)) if op else None
        if desc is not None and desc.available:
            self.op_chosen.emit(str(op))
            self.accept()


class DagGraphicsView(QGraphicsView):
    """Interactive ComfyUI-style canvas supporting pan, zoom, drag-wire, and double-click search."""

    node_selected = Signal(str)
    node_agent_requested = Signal(str)
    node_context = Signal(str, QPointF)
    graph_mutated = Signal()
    canvas_add_requested = Signal(QPointF)
    zoom_changed = Signal(float)

    def __init__(
        self,
        catalog: Mapping[str, DagOpDescriptor],
        parent: QWidget | None = None,
        tokens: Tokens | None = None,
    ) -> None:
        super().__init__(parent)
        self.catalog = catalog
        self._tokens = tokens or Tokens()
        self._scene = QGraphicsScene(self)
        self._scene.setSceneRect(-400, -300, 2600, 1400)
        self.setScene(self._scene)
        self.setRenderHint(QPainter.Antialiasing, True)
        self.setDragMode(QGraphicsView.NoDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setViewportUpdateMode(QGraphicsView.SmartViewportUpdate)
        self.setBackgroundBrush(QBrush(QColor(self._tokens.palette.dag_canvas)))

        self.workflow = DagWorkflow()
        self.node_items: dict[str, DagNodeItem] = {}
        self.wire_items: list[DagWireItem] = []

        self._panning = False
        self._pan_start = QPointF()
        self._drag_wire: DagWireItem | None = None
        self._drag_src: tuple[str, str, str] | None = None  # (node_id, port_name, port_kind)

        self.cache_badge = QLabel("Cache: 0 MB", self.viewport())
        self.cache_badge.setObjectName("DagCacheBadge")
        self.cache_badge.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self._apply_badge_style()
        self.cache_badge.adjustSize()
        self.cache_badge.show()
        self.viewport().installEventFilter(self)
        self._position_overlays()

    def _apply_badge_style(self) -> None:
        p = self._tokens.palette
        self.cache_badge.setStyleSheet(
            "QLabel#DagCacheBadge {"
            f" background: {p.dag_header};"
            f" color: {p.text_dim};"
            f" border: 1px solid {p.dag_node_border};"
            " border-radius: 6px;"
            " padding: 3px 8px;"
            " font-size: 10px;"
            "}"
        )

    def set_tokens(self, tokens: Tokens) -> None:
        self._tokens = tokens
        self.setBackgroundBrush(QBrush(QColor(tokens.palette.dag_canvas)))
        self._apply_badge_style()
        for item in self.node_items.values():
            item.set_palette(tokens.palette)
        self.viewport().update()

    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:
        super().drawBackground(painter, rect)
        p = self._tokens.palette
        if not p.show_dag_grid:
            return
        step = 24
        left = int(rect.left()) - (int(rect.left()) % step)
        top = int(rect.top()) - (int(rect.top()) % step)
        right = int(rect.right()) + 1
        bottom = int(rect.bottom()) + 1
        painter.save()
        painter.setPen(QPen(QColor(p.dag_grid), 1.4, Qt.SolidLine, Qt.RoundCap))
        pts = [
            QPointF(float(x), float(y))
            for x in range(left, right, step)
            for y in range(top, bottom, step)
        ]
        if pts:
            painter.drawPoints(pts)
        painter.restore()

    def load_workflow(self, workflow: DagWorkflow) -> None:
        self.workflow = workflow
        self._rebuild_scene()

    def _rebuild_scene(self) -> None:
        # Snapshot existing previews/summaries so adding/wiring a node keeps valid thumbnails intact
        prev_visuals = {
            nid: (item.thumbnail, item.summary_text, item.time_text, item.node_h, item._thumb_draw_size)
            for nid, item in self.node_items.items()
        }
        self._scene.clear()
        self.node_items.clear()
        self.wire_items.clear()

        for node in self.workflow.nodes:
            desc = self.catalog.get(node.op)
            item = DagNodeItem(node, desc, palette=self._tokens.palette)
            if node.id in prev_visuals:
                thumb, sum_txt, time_txt, nh, tsize = prev_visuals[node.id]
                item.thumbnail = thumb
                item.summary_text = sum_txt
                item.time_text = time_txt
                item.node_h = nh
                item._thumb_draw_size = tsize
                for i, sock in enumerate(item.input_sockets.values()):
                    sock.setPos(0.0, min(item.node_h - 12.0, HEADER_H + 14.0 + i * 16.0))
                for i, sock in enumerate(item.output_sockets.values()):
                    sock.setPos(NODE_W, min(item.node_h - 12.0, HEADER_H + 22.0 + i * 16.0))
            item.is_focused = node.id == self.workflow.active_node
            item.clicked.connect(self._on_node_clicked)
            item.agent_requested.connect(self._on_node_agent_clicked)
            item.context_requested.connect(self.node_context)
            item.moved.connect(self._on_node_moved)
            item.wire_drag_started.connect(self._start_wire_drag)
            self._scene.addItem(item)
            self.node_items[node.id] = item

        for edge in self.workflow.edges:
            self._add_wire_item(edge)

    def _add_wire_item(self, edge: DagEdgeSpec) -> None:
        src_item = self.node_items.get(edge.src_node)
        dst_item = self.node_items.get(edge.dst_node)
        if src_item is None or dst_item is None:
            return
        kind = "image"
        if src_item.desc and src_item.desc.outputs:
            matched_out = next(
                (p for p in src_item.desc.outputs if p.name == edge.src_port),
                None,
            )
            kind = matched_out.kind if matched_out is not None else src_item.desc.outputs[0].kind
        wire = DagWireItem(edge, kind=kind)
        wire.set_highlighted(
            edge.src_node == self.workflow.active_node or edge.dst_node == self.workflow.active_node
        )
        wire.update_endpoints(
            src_item.socket_scene_pos(edge.src_port, True),
            dst_item.socket_scene_pos(edge.dst_port, False),
        )
        self._scene.addItem(wire)
        self.wire_items.append(wire)

    def _on_node_clicked(self, node_id: str) -> None:
        self.workflow.active_node = node_id
        self.refresh_selection_visuals()
        self.node_selected.emit(node_id)

    def _on_node_agent_clicked(self, node_id: str) -> None:
        self.workflow.active_node = node_id
        self.refresh_selection_visuals()
        self.node_agent_requested.emit(node_id)

    def refresh_selection_visuals(self) -> None:
        for nid, item in self.node_items.items():
            item.is_focused = nid == self.workflow.active_node
            item.update()
        for wire in self.wire_items:
            wire.set_highlighted(
                wire.edge.src_node == self.workflow.active_node
                or wire.edge.dst_node == self.workflow.active_node
            )

    def _on_node_moved(self, node_id: str, _x: float, _y: float) -> None:
        for wire in self.wire_items:
            if wire.edge.src_node == node_id or wire.edge.dst_node == node_id:
                src_item = self.node_items.get(wire.edge.src_node)
                dst_item = self.node_items.get(wire.edge.dst_node)
                if src_item and dst_item:
                    wire.update_endpoints(
                        src_item.socket_scene_pos(wire.edge.src_port, True),
                        dst_item.socket_scene_pos(wire.edge.dst_port, False),
                    )

    def update_execution_outputs(self, outputs: Mapping[str, DagNodeOutput]) -> None:
        for nid, item in self.node_items.items():
            item.update_output(outputs.get(nid))

    def _start_wire_drag(
        self, node_id: str, port_name: str, port_kind: str, is_output: bool, scene_pos: QPointF
    ) -> None:
        if not is_output:
            # Disconnect existing wire on this input socket if dragged from input
            removed = [
                e for e in self.workflow.edges
                if e.dst_node == node_id and e.dst_port == port_name
            ]
            if removed:
                self.workflow.edges = [e for e in self.workflow.edges if e not in removed]
                for wire in list(self.wire_items):
                    if wire.edge in removed:
                        self._scene.removeItem(wire)
                        self.wire_items.remove(wire)
                self.graph_mutated.emit()
            return
        self._drag_src = (node_id, port_name, port_kind)
        temp_edge = DagEdgeSpec(node_id, port_name, "", "")
        wire = DagWireItem(temp_edge, kind=port_kind)
        wire.set_highlighted(True)
        wire.update_endpoints(scene_pos, scene_pos)
        self._scene.addItem(wire)
        self._drag_wire = wire

    def mouseMoveEvent(self, event) -> None:
        if self._drag_wire is not None and self._drag_src is not None:
            src_item = self.node_items.get(self._drag_src[0])
            if src_item is not None:
                p1 = src_item.socket_scene_pos(self._drag_src[1], True)
                p2 = self.mapToScene(event.pos())
                self._drag_wire.update_endpoints(p1, p2)
            event.accept()
            return
        if self._panning:
            delta = event.pos() - self._pan_start
            self._pan_start = event.pos()
            self.horizontalScrollBar().setValue(int(self.horizontalScrollBar().value() - delta.x()))
            self.verticalScrollBar().setValue(int(self.verticalScrollBar().value() - delta.y()))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MiddleButton or (
            event.button() == Qt.LeftButton
            and (bool(event.modifiers() & Qt.AltModifier) or self.itemAt(event.pos()) is None)
        ):
            self._panning = True
            self._pan_start = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._panning:
            self._panning = False
            self.setCursor(Qt.ArrowCursor)
            event.accept()
            return
        if self._drag_wire is not None and self._drag_src is not None:
            self._scene.removeItem(self._drag_wire)
            self._drag_wire = None
            src_nid, src_port, src_kind = self._drag_src
            self._drag_src = None

            scene_pos = self.mapToScene(event.pos())
            target_sock: _DagSocketItem | None = None
            for item in self._scene.items(scene_pos):
                if isinstance(item, _DagSocketItem) and not item.is_output:
                    target_sock = item
                    break
            if target_sock is not None and target_sock.node_id != src_nid:
                if dag_ports_compatible(src_kind, target_sock.port.kind):  # type: ignore[arg-type]
                    candidate = copy.deepcopy(self.workflow)
                    candidate.edges = [
                        e for e in candidate.edges
                        if not (e.dst_node == target_sock.node_id and e.dst_port == target_sock.port.name)
                    ]
                    candidate.edges.append(
                        DagEdgeSpec(src_nid, src_port, target_sock.node_id, target_sock.port.name)
                    )
                    try:
                        topological_sort_dag(candidate)
                        replaced = [
                            e for e in self.workflow.edges
                            if e.dst_node == target_sock.node_id and e.dst_port == target_sock.port.name
                        ]
                        new_edge = candidate.edges[-1]
                        self.workflow = candidate
                        for wire in list(self.wire_items):
                            if wire.edge in replaced:
                                self._scene.removeItem(wire)
                                self.wire_items.remove(wire)
                        self._add_wire_item(new_edge)
                        self.graph_mutated.emit()
                    except ValueError:
                        pass
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        item = self.itemAt(event.pos())
        if item is None:
            self.canvas_add_requested.emit(self.mapToScene(event.pos()))
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_F and not event.modifiers():
            self.fit_workflow()
            event.accept()
            return
        if event.key() in (Qt.Key_Plus, Qt.Key_Equal):
            self.zoom_by(1.18)
            event.accept()
            return
        if event.key() in (Qt.Key_Minus, Qt.Key_Underscore):
            self.zoom_by(1.0 / 1.18)
            event.accept()
            return
        if event.key() == Qt.Key_0 and not event.modifiers():
            self.reset_zoom()
            event.accept()
            return
        if event.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            removed = False
            for item in list(self._scene.selectedItems()):
                if isinstance(item, DagWireItem):
                    self.workflow.edges = [e for e in self.workflow.edges if e is not item.edge]
                    self._scene.removeItem(item)
                    if item in self.wire_items:
                        self.wire_items.remove(item)
                    removed = True
            if removed:
                self.graph_mutated.emit()
                event.accept()
                return
        super().keyPressEvent(event)

    def zoom_by(self, factor: float) -> None:
        """Apply bounded zoom centered at current anchor and notify toolbar readout."""
        if factor <= 0:
            return
        current = self.transform().m11()
        target = max(0.25, min(2.2, current * float(factor)))
        applied = target / max(1e-6, current)
        if abs(applied - 1.0) > 1e-4:
            self.scale(applied, applied)
        self.zoom_changed.emit(float(self.transform().m11()))

    def reset_zoom(self) -> None:
        """Reset zoom to 100% (1.0x) cleanly."""
        self.resetTransform()
        self.zoom_changed.emit(1.0)

    def content_bounding_rect(self, padding: float = 32.0) -> QRectF:
        """Return tight bounding rect around all workflow nodes plus padding."""
        if not self.node_items:
            return QRectF(0.0, 0.0, 600.0, 300.0)
        rect = QRectF()
        for item in self.node_items.values():
            r = item.sceneBoundingRect()
            rect = r if rect.isNull() else rect.united(r)
        return rect.adjusted(-padding, -padding, padding, padding)

    def fit_workflow(self, *, padding: float = 32.0, max_scale: float = 1.25) -> None:
        """Fit and center the entire workflow cleanly within the viewport."""
        if not self.node_items:
            self.resetTransform()
            self.zoom_changed.emit(1.0)
            return
        vp = self.viewport().rect()
        if vp.width() < 20 or vp.height() < 20:
            return
        bounds = self.content_bounding_rect(padding=padding)
        expanded = bounds.adjusted(-320.0, -240.0, 320.0, 240.0)
        self._scene.setSceneRect(self._scene.sceneRect().united(expanded))
        self.resetTransform()
        self.fitInView(bounds, Qt.KeepAspectRatio)
        scale = self.transform().m11()
        if scale > max_scale and scale > 0:
            factor = max_scale / scale
            self.scale(factor, factor)
        elif 0 < scale < 0.25:
            factor = 0.25 / scale
            self.scale(factor, factor)
        self.centerOn(bounds.center())
        self.zoom_changed.emit(float(self.transform().m11()))

    def viewportEvent(self, event) -> bool:
        if event.type() == QEvent.NativeGesture:
            zoom_kind = getattr(Qt, "ZoomNativeGesture", None)
            if zoom_kind is not None and hasattr(event, "gestureType") and event.gestureType() == zoom_kind:
                self.zoom_by(1.0 + float(event.value()))
                event.accept()
                return True
        return super().viewportEvent(event)

    def wheelEvent(self, event) -> None:
        # Zoom only on Ctrl/Cmd+Wheel; plain wheel / trackpad swipe pans cleanly in 2D
        # so left/right trackpad panning never accidentally triggers zooming.
        if event.modifiers() & (Qt.ControlModifier | Qt.MetaModifier):
            dy = event.angleDelta().y() or event.pixelDelta().y()
            if dy != 0:
                self.zoom_by(1.12 if dy > 0 else 1.0 / 1.12)
            event.accept()
            return

        pixel = event.pixelDelta()
        if not pixel.isNull():
            dx, dy = float(pixel.x()), float(pixel.y())
        else:
            ang = event.angleDelta()
            dx, dy = float(ang.x()) * 0.45, float(ang.y()) * 0.45
        if dx:
            self.horizontalScrollBar().setValue(int(round(self.horizontalScrollBar().value() - dx)))
        if dy:
            self.verticalScrollBar().setValue(int(round(self.verticalScrollBar().value() - dy)))
        event.accept()

    def set_cache_text(self, text: str) -> None:
        self.cache_badge.setText(text)
        self.cache_badge.adjustSize()
        self._position_overlays()

    def _position_overlays(self) -> None:
        vp = self.viewport().rect()
        self.cache_badge.adjustSize()
        x = max(8, vp.width() - self.cache_badge.width() - 12)
        y = max(8, vp.height() - self.cache_badge.height() - 10)
        self.cache_badge.move(x, y)
        self.cache_badge.raise_()

    def eventFilter(self, obj, event) -> bool:
        if obj is self.viewport() and event.type() == QEvent.Resize:
            self._position_overlays()
        return super().eventFilter(obj, event)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._position_overlays()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._position_overlays()


class WorkflowDagPanel(QWidget):
    """ComfyUI-style DAG controller syncing ROI previews, napari, and Results."""

    node_selected = Signal(object, object)  # (DagNodeSpec | None, DagOpDescriptor | None)
    node_agent_requested = Signal(str)      # node_id
    results_ready = Signal(object, str)     # (DagExecutionResult, scope)
    popout_requested = Signal(bool)         # True -> pop out full-screen, False -> dock back

    def __init__(
        self,
        viewer: Any,
        tokens: Tokens | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.viewer = viewer
        self.tokens = tokens or Tokens()
        self.setObjectName("WorkflowDagPanel")

        self.catalog = build_dag_catalog()
        self.cache = BoundedDagCache()
        self._full_frame_cache = BoundedDagCache()
        self._disposed = False
        self._popped_out = False
        self._syncing_layers = False
        self._request_id = 0
        self._active_workers: set[DagWorker] = set()
        self._workers_by_id: dict[int, DagWorker] = {}
        self._last_result: DagExecutionResult | None = None
        self._last_was_full_frame: bool = False
        self._undo_stack: list[DagWorkflow] = []
        self._overlay_mode = "Contour"
        self._preview_layer: Any = None
        self._result_layer: Any = None
        self._json_dialog: WorkflowJsonDialog | None = None
        self._project_path: str | None = None
        self._fov_id: int | None = None
        self._batch_id: str | None = None
        self._calibration_stamp: int = 0

        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(150)
        self._debounce.timeout.connect(lambda: self.run_workflow(full_frame=False, allow_fallback=False))

        root = QVBoxLayout(self)
        root.setContentsMargins(self.tokens.space(0.4), self.tokens.space(0.35), self.tokens.space(0.4), self.tokens.space(0.35))
        root.setSpacing(self.tokens.space(0.4))

        # Compact ComfyUI-style top bar (no JSON wall shown by default)
        bar = QHBoxLayout()
        bar.setSpacing(self.tokens.space(0.45))

        lbl = QLabel("WORKFLOW DAG")
        lbl.setProperty("role", "section")
        bar.addWidget(lbl)

        self.template_combo = QComboBox()
        self.template_combo.addItems(["Phase Bacteria", "Dual-Channel Blobs"])
        self.template_combo.currentTextChanged.connect(self._on_template_chosen)
        bar.addWidget(self.template_combo)

        self.add_btn = QToolButton()
        self.add_btn.setText("+ Node")
        self.add_btn.setToolTip("Add operator node (or double-click empty canvas)")
        self.add_btn.clicked.connect(lambda: self._open_add_dialog(QPointF(240, 110)))
        bar.addWidget(self.add_btn)

        self.layout_btn = QToolButton()
        self.layout_btn.setText("Tidy")
        self.layout_btn.setToolTip("Auto-arrange DAG nodes left-to-right")
        self.layout_btn.clicked.connect(self.auto_layout)
        bar.addWidget(self.layout_btn)

        self.fit_btn = QToolButton()
        self.fit_btn.setObjectName("DagFitButton")
        self.fit_btn.setText("Fit")
        self.fit_btn.setFocusPolicy(Qt.NoFocus)
        self.fit_btn.setToolTip("Fit entire workflow comfortably in view (F)")
        self.fit_btn.clicked.connect(lambda: self.graph_view.fit_workflow())
        bar.addWidget(self.fit_btn)

        self.zoom_out_btn = QToolButton()
        self.zoom_out_btn.setObjectName("DagZoomOutButton")
        self.zoom_out_btn.setText("−")
        self.zoom_out_btn.setFocusPolicy(Qt.NoFocus)
        self.zoom_out_btn.setToolTip("Zoom out (- key, Pinch, or Ctrl/Cmd+Wheel)")
        bar.addWidget(self.zoom_out_btn)

        self.zoom_reset_btn = QToolButton()
        self.zoom_reset_btn.setObjectName("DagZoomResetButton")
        self.zoom_reset_btn.setText("100%")
        self.zoom_reset_btn.setFocusPolicy(Qt.NoFocus)
        self.zoom_reset_btn.setToolTip("Reset zoom to 100% (0 key)")
        bar.addWidget(self.zoom_reset_btn)

        self.zoom_in_btn = QToolButton()
        self.zoom_in_btn.setObjectName("DagZoomInButton")
        self.zoom_in_btn.setText("+")
        self.zoom_in_btn.setFocusPolicy(Qt.NoFocus)
        self.zoom_in_btn.setToolTip("Zoom in (+ key, Pinch, or Ctrl/Cmd+Wheel)")
        bar.addWidget(self.zoom_in_btn)

        self.undo_btn = QToolButton()
        self.undo_btn.setText("Undo")
        self.undo_btn.setEnabled(False)
        self.undo_btn.clicked.connect(self._undo)
        bar.addWidget(self.undo_btn)

        bar.addStretch(1)

        self.status_label = QLabel("Ready")
        self.status_label.setProperty("role", "dim")
        bar.addWidget(self.status_label)

        self.run_roi_btn = QPushButton("Run ROI")
        self.run_roi_btn.setProperty("variant", "ghost")
        self.run_roi_btn.setFocusPolicy(Qt.NoFocus)
        self.run_roi_btn.setAutoDefault(False)
        self.run_roi_btn.clicked.connect(lambda: self.run_workflow(full_frame=False, allow_fallback=True))
        bar.addWidget(self.run_roi_btn)

        self.apply_btn = QPushButton("Apply Frame")
        self.apply_btn.setProperty("variant", "primary")
        self.apply_btn.setFocusPolicy(Qt.NoFocus)
        self.apply_btn.setAutoDefault(False)
        self.apply_btn.setDefault(False)
        self.apply_btn.clicked.connect(self._on_apply_frame_clicked)
        bar.addWidget(self.apply_btn)

        # Pop-out / dock-back button to expand DAG full-screen and clear Napari canvas
        self.popout_btn = QToolButton()
        self.popout_btn.setObjectName("DagPopoutButton")
        self.popout_btn.setText("⤢ Pop out")
        self.popout_btn.setToolTip("Pop out Workflow DAG to full screen (frees Napari to 100%)")
        self.popout_btn.clicked.connect(lambda: self.popout_requested.emit(not self._popped_out))
        bar.addWidget(self.popout_btn)

        # Compact icon button for advanced Workflow JSON modal
        self.json_btn = QToolButton()
        self.json_btn.setObjectName("PanelToolButton")
        self.json_btn.setIcon(line_icon("json", "#cbd5e1", 16))
        self.json_btn.setIconSize(QSize(16, 16))
        self.json_btn.setFixedSize(26, 26)
        self.json_btn.setFocusPolicy(Qt.NoFocus)
        self.json_btn.setToolTip("Workflow JSON — inspect, edit, import or export JSON")
        self.json_btn.clicked.connect(self.open_json_dialog)
        bar.addWidget(self.json_btn)

        root.addLayout(bar)

        self.graph_view = DagGraphicsView(self.catalog, self, tokens=self.tokens)
        self.cache_label = self.graph_view.cache_badge
        self.graph_view.node_selected.connect(self._on_node_selected)
        self.graph_view.node_agent_requested.connect(self.node_agent_requested)
        self.graph_view.node_context.connect(self._on_node_context)
        self.graph_view.graph_mutated.connect(self._on_graph_mutated)
        self.graph_view.canvas_add_requested.connect(self._open_add_dialog)
        self.graph_view.zoom_changed.connect(
            lambda scale: self.zoom_reset_btn.setText(f"{int(round(scale * 100))}%")
        )
        self.zoom_out_btn.clicked.connect(lambda: self.graph_view.zoom_by(1.0 / 1.18))
        self.zoom_reset_btn.clicked.connect(self.graph_view.reset_zoom)
        self.zoom_in_btn.clicked.connect(lambda: self.graph_view.zoom_by(1.18))
        root.addWidget(self.graph_view, 1)

        self._roi_hooked_layer = None
        self.viewer.dims.events.current_step.connect(self._on_dims_changed)
        self.viewer.layers.events.inserted.connect(self._on_layers_changed)
        self.viewer.layers.events.removed.connect(self._on_layers_changed)
        self._hook_roi_layer()

        # Load starter template cleanly
        self.set_workflow(build_dag_template("Dual-Channel Blobs", self._viewer_channel_names()))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    @property
    def workflow(self) -> DagWorkflow:
        return self.graph_view.workflow

    def set_workflow(self, workflow: DagWorkflow) -> None:
        self._push_undo()
        self.graph_view.load_workflow(workflow)
        self._emit_selected_node()
        QTimer.singleShot(0, self.graph_view.fit_workflow)
        self._schedule_run()

    def set_popped_out(self, popped: bool) -> None:
        """Update toolbar toggle text cleanly when DAG pops out or docks back."""
        self._popped_out = bool(popped)
        self.popout_btn.setText("⤡ Dock back" if self._popped_out else "⤢ Pop out")
        self.popout_btn.setToolTip(
            "Dock Workflow DAG back to bottom 50% split"
            if self._popped_out
            else "Pop out Workflow DAG to full screen (frees Napari to 100%)"
        )
        QTimer.singleShot(25, self.graph_view.fit_workflow)

    def set_overlay_mode(self, mode: str) -> None:
        self._overlay_mode = mode
        self._sync_focused_to_viewer()

    def set_tokens(self, tokens: Tokens) -> None:
        """Apply updated visual :class:`Tokens` across the DAG panel and canvas."""
        self.tokens = tokens
        self.setStyleSheet(build_stylesheet(tokens))
        self.graph_view.set_tokens(tokens)
        if self._json_dialog is not None:
            self._json_dialog.setStyleSheet(build_stylesheet(tokens))

    def available_channels(self) -> list[str]:
        return self._viewer_channel_names()

    def update_node_params(self, node_id: str, params: dict[str, Any]) -> None:
        node = self.workflow.node_map().get(node_id)
        if node is None:
            return
        node.params = dict(params)
        if node.op == "gui.channel_source":
            node.title = f"Ch: {params.get('channel', 'Phase')}"
            item = self.graph_view.node_items.get(node_id)
            if item is not None:
                item.update()
        self._refresh_json_dialog()
        self._schedule_run()

    def toggle_node_bypass(self, node_id: str, bypass: bool | None = None) -> None:
        node = self.workflow.node_map().get(node_id)
        if node is None:
            return
        node.bypass = (not node.bypass) if bypass is None else bool(bypass)
        item = self.graph_view.node_items.get(node_id)
        if item is not None:
            item.update()
        self._emit_selected_node()
        self._refresh_json_dialog()
        self._schedule_run()

    def schedule_roi_refresh(self) -> None:
        if self._disposed or not self.isVisible():
            return
        self._schedule_run()

    def set_workflow_active(self, active: bool) -> None:
        """Activate or pause DAG execution & viewer overlay when toggling Workflow mode."""
        if self._disposed:
            return
        if not active:
            self._request_id += 1
            self._debounce.stop()
            self._clear_viewer_layers()
            return
        self._hook_roi_layer()
        QTimer.singleShot(25, self.graph_view.fit_workflow)
        self._schedule_run()

    def set_project_context(
        self,
        project: Any | None,
        *,
        fov_id: int | None = None,
        batch_id: str | None = None,
        clear_cache: bool = False,
    ) -> None:
        """Bind active Project / FOV / batch metadata for calibration-aware DAG ops."""
        new_path = str(project.root) if project is not None else None
        if project is None:
            fov_id = None
            batch_id = None
        elif batch_id is None and fov_id is not None:
            try:
                batch_id = project._fov_row(int(fov_id)).get("batch_id")
            except Exception:
                batch_id = None
        changed = (
            new_path != self._project_path
            or fov_id != self._fov_id
            or batch_id != self._batch_id
        )
        self._project_path = new_path
        self._fov_id = int(fov_id) if fov_id is not None else None
        self._batch_id = str(batch_id) if batch_id is not None else None
        if clear_cache or changed:
            self._calibration_stamp += 1
            self.cache.clear()
            self._full_frame_cache.clear()
            self.graph_view.set_cache_text("Cache: 0 MB")
            if clear_cache and self.isVisible() and not self._disposed:
                self._schedule_run()

    def on_source_dataset_changed(self) -> None:
        """Clear ROI cache and adapt Channel Source nodes when a new dataset is loaded."""
        if self._disposed:
            return
        self.cache.clear()
        self._full_frame_cache.clear()
        self._last_was_full_frame = False
        self.graph_view.set_cache_text("Cache: 0 MB")
        channels = self._viewer_channel_names()
        if channels:
            changed = False
            for node in self.workflow.nodes:
                if node.op == "gui.channel_source":
                    cur = str(node.params.get("channel", ""))
                    if cur not in channels:
                        node.params["channel"] = channels[0]
                        node.title = f"Ch: {channels[0]}"
                        changed = True
            if changed:
                self.graph_view.load_workflow(self.workflow)
        self._emit_selected_node()
        if self.isVisible():
            self._schedule_run()

    def _on_dims_changed(self, _event=None) -> None:
        if self._disposed or not self.isVisible():
            return
        self._schedule_run()

    def _on_layers_changed(self, _event=None) -> None:
        if self._disposed or self._syncing_layers:
            return
        self._hook_roi_layer()

    def _hook_roi_layer(self) -> None:
        try:
            roi_layer = self.viewer.layers["Magic Wand ROI"]
        except KeyError:
            roi_layer = None
        if roi_layer is None:
            self._roi_hooked_layer = None
            return
        if roi_layer is self._roi_hooked_layer:
            return
        try:
            roi_layer.events.data.connect(self._on_roi_layer_data)
            self._roi_hooked_layer = roi_layer
        except Exception:
            pass

    def clear_roi_preview(self) -> None:
        """Stop pending ROI previews and clear viewer preview overlays without running full frame."""
        if self._disposed:
            return
        self._debounce.stop()
        self._request_id += 1
        self._clear_viewer_layers()
        self.status_label.setText("No ROI — draw a box or click Run ROI")

    def _on_roi_layer_data(self, _event=None) -> None:
        if self._disposed or not self.isVisible():
            return
        try:
            roi_layer = self.viewer.layers["Magic Wand ROI"]
        except KeyError:
            roi_layer = None
        if roi_layer is None or len(roi_layer.data) == 0:
            self.clear_roi_preview()
            return
        self._schedule_run()

    def auto_layout(self) -> None:
        try:
            order = topological_sort_dag(self.workflow)
        except ValueError:
            return
        depth: dict[str, int] = {nid: 0 for nid in order}
        for edge in self.workflow.edges:
            if edge.src_node in depth and edge.dst_node in depth:
                depth[edge.dst_node] = max(depth[edge.dst_node], depth[edge.src_node] + 1)
        lanes: dict[int, list[str]] = {}
        for nid in order:
            lanes.setdefault(depth[nid], []).append(nid)
        nmap = self.workflow.node_map()
        for col, nids in lanes.items():
            for row, nid in enumerate(nids):
                nmap[nid].x = 30.0 + col * 214.0
                nmap[nid].y = 32.0 + row * 136.0
        self.graph_view.load_workflow(self.workflow)
        QTimer.singleShot(0, self.graph_view.fit_workflow)
        self._refresh_json_dialog()

    def open_json_dialog(self) -> None:
        if self._json_dialog is None:
            self._json_dialog = WorkflowJsonDialog(self.workflow, self.tokens, self)
            self._json_dialog.workflow_applied.connect(self.set_workflow)
        self._json_dialog.set_workflow(self.workflow)
        self._json_dialog.show()
        self._json_dialog.raise_()
        self._json_dialog.activateWindow()

    def dispose(self) -> None:
        self._disposed = True
        self._request_id += 1
        self._debounce.stop()
        for w in list(self._active_workers):
            w.cancel_check = lambda: True
        self._active_workers.clear()
        self._workers_by_id.clear()
        self.cache.clear()
        self._full_frame_cache.clear()
        self._last_was_full_frame = False
        self._clear_viewer_layers()
        if self._json_dialog is not None:
            self._json_dialog.close()
            self._json_dialog = None

    # ------------------------------------------------------------------
    # Internal Wiring & Execution
    # ------------------------------------------------------------------
    def _push_undo(self) -> None:
        if self.workflow.nodes:
            self._undo_stack.append(self.workflow.copy())
            if len(self._undo_stack) > 15:
                self._undo_stack.pop(0)
        self.undo_btn.setEnabled(bool(self._undo_stack))

    def _undo(self) -> None:
        if not self._undo_stack:
            return
        prev = self._undo_stack.pop()
        self.undo_btn.setEnabled(bool(self._undo_stack))
        self.graph_view.load_workflow(prev)
        self._emit_selected_node()
        self._schedule_run()

    def _on_template_chosen(self, name: str) -> None:
        if name in ("Phase Bacteria", "Dual-Channel Blobs"):
            self.set_workflow(build_dag_template(name, self._viewer_channel_names()))  # type: ignore[arg-type]

    def _on_graph_mutated(self) -> None:
        self._push_undo()
        self._refresh_json_dialog()
        self._schedule_run()

    def _on_node_selected(self, _node_id: str) -> None:
        self._emit_selected_node()
        # Re-run in the same scope (full-frame or ROI) if focused node's data buffer
        # was evicted during full-frame execution.
        nid = self.workflow.active_node
        if (
            self._last_result is not None
            and nid
            and nid in self._last_result.node_outputs
            and self._last_result.node_outputs[nid].data is None
        ):
            if self._last_was_full_frame:
                self.run_workflow(full_frame=True)
            else:
                self._schedule_run()
            return
        self._sync_focused_to_viewer()

    def _emit_selected_node(self) -> None:
        nid = self.workflow.active_node
        node = self.workflow.node_map().get(nid) if nid else None
        desc = self.catalog.get(node.op) if node is not None else None
        self.node_selected.emit(node, desc)

    def _on_node_context(self, node_id: str, screen_pos: QPointF) -> None:
        node = self.workflow.node_map().get(node_id)
        if node is None:
            return
        menu = QMenu(self)
        act_agent = menu.addAction("✦ Ask Agent about this node")
        menu.addSeparator()
        act_inspect = menu.addAction("Inspect on napari")
        act_bypass = menu.addAction("Un-bypass node" if node.bypass else "Bypass node (Ctrl+B)")
        act_dup = menu.addAction("Duplicate node")
        act_disc = menu.addAction("Disconnect wires")
        menu.addSeparator()
        act_json = menu.addAction("Copy node JSON")
        act_del = menu.addAction("Delete node")

        chosen = menu.exec(screen_pos.toPoint())
        if chosen is None:
            return
        if chosen is act_agent:
            self.workflow.active_node = node_id
            self.graph_view.refresh_selection_visuals()
            self._emit_selected_node()
            self.node_agent_requested.emit(node_id)
        elif chosen is act_inspect:
            self.workflow.active_node = node_id
            self.graph_view.refresh_selection_visuals()
            self._emit_selected_node()
            self._sync_focused_to_viewer()
        elif chosen is act_bypass:
            self.toggle_node_bypass(node_id)
        elif chosen is act_dup:
            self._push_undo()
            new_id = f"{node.op.split('.')[-1]}_{uuid.uuid4().hex[:4]}"
            self.workflow.nodes.append(
                DagNodeSpec(new_id, node.op, node.title, copy.deepcopy(node.params), node.x + 28, node.y + 28)
            )
            self.workflow.active_node = new_id
            self.graph_view.load_workflow(self.workflow)
            self._emit_selected_node()
        elif chosen is act_disc:
            self._push_undo()
            self.workflow.edges = [
                e for e in self.workflow.edges if e.src_node != node_id and e.dst_node != node_id
            ]
            self.graph_view.load_workflow(self.workflow)
            self._schedule_run()
        elif chosen is act_json:
            cb = QApplication.clipboard()
            if cb is not None:
                cb.setText(json.dumps({"id": node.id, "op": node.op, "params": node.params}, indent=2))
        elif chosen is act_del:
            self._push_undo()
            self.workflow.nodes = [n for n in self.workflow.nodes if n.id != node_id]
            self.workflow.edges = [
                e for e in self.workflow.edges if e.src_node != node_id and e.dst_node != node_id
            ]
            if self.workflow.active_node == node_id:
                self.workflow.active_node = self.workflow.nodes[0].id if self.workflow.nodes else None
            self.cache.remove(node_id)
            self.graph_view.load_workflow(self.workflow)
            self._emit_selected_node()
            self._schedule_run()

    def _open_add_dialog(self, scene_pos: QPointF) -> None:
        dlg = OperatorSearchDialog(self.catalog, self.tokens, self)

        def _on_chosen(op_name: str) -> None:
            desc = self.catalog.get(op_name)
            if desc is None:
                return
            self._push_undo()
            new_id = f"{desc.short_name}_{uuid.uuid4().hex[:4]}"
            self.workflow.nodes.append(
                DagNodeSpec(
                    id=new_id,
                    op=op_name,
                    title=desc.short_name,
                    params=copy.deepcopy(desc.default_params),
                    x=float(scene_pos.x()),
                    y=float(scene_pos.y()),
                )
            )
            self.workflow.active_node = new_id
            self.graph_view.load_workflow(self.workflow)
            self._emit_selected_node()
            self._refresh_json_dialog()
            self._schedule_run()

        dlg.op_chosen.connect(_on_chosen)
        dlg.exec()

    def _refresh_json_dialog(self) -> None:
        if self._json_dialog is not None and self._json_dialog.isVisible():
            self._json_dialog.set_workflow(self.workflow)

    def _viewer_channel_names(self) -> list[str]:
        return [
            layer.name
            for layer in self.viewer.layers
            if isinstance(layer, Image) and not layer.name.startswith(("wand", "dag:", "Magic Wand"))
        ]

    def _collect_sources(self) -> tuple[dict[str, np.ndarray], tuple[int, int] | None, str]:
        step = tuple(getattr(self.viewer.dims, "current_step", ()))
        sources: dict[str, np.ndarray] = {}
        shape_2d: tuple[int, int] | None = None
        for layer in self.viewer.layers:
            if not isinstance(layer, Image) or layer.name.startswith(("wand", "dag:", "Magic Wand")):
                continue
            data = layer.data
            if data.ndim <= 2:
                plane = data
            else:
                offset = max(0, len(step) - data.ndim)
                sel: list[int | slice] = []
                for idx in range(data.ndim):
                    if idx >= data.ndim - 2:
                        sel.append(slice(None))
                    else:
                        si = step[offset + idx] if (offset + idx) < len(step) else 0
                        sel.append(min(max(0, int(si)), max(1, int(data.shape[idx])) - 1))
                plane = data[tuple(sel)]
            sources[layer.name] = plane
            if shape_2d is None and getattr(plane, "ndim", 0) >= 2:
                shape_2d = (int(plane.shape[-2]), int(plane.shape[-1]))
        ctx_key = f"step={step}"
        return sources, shape_2d, ctx_key

    def _roi_bounds_from_viewer(self, shape: tuple[int, int]) -> tuple[int, int, int, int] | None:
        try:
            roi_layer = self.viewer.layers["Magic Wand ROI"]
        except KeyError:
            roi_layer = None
        if roi_layer is None or len(roi_layer.data) == 0:
            return None
        pts = np.asarray(roi_layer.data[-1], dtype=float)
        if pts.ndim != 2 or len(pts) < 2:
            return None
        y0, y1 = max(0, int(np.floor(pts[:, 0].min()))), min(shape[0], int(np.ceil(pts[:, 0].max())))
        x0, x1 = max(0, int(np.floor(pts[:, 1].min()))), min(shape[1], int(np.ceil(pts[:, 1].max())))
        if y1 - y0 < 4 or x1 - x0 < 4:
            return None
        return y0, y1, x0, x1

    def _schedule_run(self) -> None:
        if not self._disposed:
            self._debounce.start()

    def _on_apply_frame_clicked(self) -> None:
        sources, shape_2d, _ = self._collect_sources()
        if shape_2d is not None and sources:
            h, w = shape_2d
            if h * w > 1_048_576 and not self._disposed:
                from qtpy.QtWidgets import QMessageBox

                reply = QMessageBox.question(
                    self,
                    "Apply Workflow to Full Frame",
                    f"Run the entire DAG workflow across the full frame ({h} × {w} px)?",
                    QMessageBox.Yes | QMessageBox.Cancel,
                    QMessageBox.Cancel,
                )
                if reply != QMessageBox.Yes:
                    return
        self.run_workflow(full_frame=True)

    def run_workflow(self, *, full_frame: bool = False, allow_fallback: bool = True) -> None:
        if self._disposed or not self.workflow.nodes:
            return
        self._debounce.stop()
        sources, shape_2d, ctx_key = self._collect_sources()
        if shape_2d is None or not sources:
            self.status_label.setText("No source image")
            return
        if full_frame:
            bounds = (0, shape_2d[0], 0, shape_2d[1])
        else:
            bounds = self._roi_bounds_from_viewer(shape_2d)
            if bounds is None:
                if not allow_fallback:
                    self._request_id += 1
                    self._clear_viewer_layers()
                    self.status_label.setText("Draw ROI box (or click Run ROI)")
                    return
                # Sensible centered ROI fallback when user clicks Run ROI without a box
                cy, cx = shape_2d[0] // 2, shape_2d[1] // 2
                hy, hx = min(80, shape_2d[0] // 3), min(100, shape_2d[1] // 3)
                bounds = (cy - hy, cy + hy, cx - hx, cx + hx)

        self._request_id += 1
        req_id = self._request_id
        self.status_label.setText("Running full frame…" if full_frame else "Running ROI…")
        proj_tag = (
            f"|proj={self._project_path or ''}|fov={self._fov_id}|batch={self._batch_id or ''}"
            f"|cal={self._calibration_stamp}"
        )
        worker = DagWorker(
            req_id,
            self.workflow,
            sources,
            bounds,
            catalog=self.catalog,
            cache=self._full_frame_cache if full_frame else self.cache,
            context_key=f"{ctx_key}|bounds={bounds}{proj_tag}",
            focused_node_id=self.workflow.active_node,
            is_full_frame=full_frame,
            cancel_check=lambda rid=req_id: self._disposed or rid != self._request_id,
            allow_full_frame_cache=full_frame,
            project_path=self._project_path,
            fov_id=self._fov_id,
            batch_id=self._batch_id,
        )
        self._active_workers.add(worker)
        self._workers_by_id[req_id] = worker
        worker.signals.finished.connect(self._on_worker_finished)
        QThreadPool.globalInstance().start(worker)

    def _on_worker_finished(
        self,
        request_id: int,
        result: DagExecutionResult | None,
        error_text: str,
        is_full_frame: bool,
    ) -> None:
        worker = self._workers_by_id.pop(request_id, None)
        if worker is not None:
            self._active_workers.discard(worker)
        if self._disposed or request_id != self._request_id:
            return
        if error_text or result is None:
            self.status_label.setText(f"Err: {error_text[:48]}")
            return
        if result.cancelled:
            return
        self._last_result = result
        self._last_was_full_frame = bool(is_full_frame)
        self.graph_view.update_execution_outputs(result.node_outputs)
        mb = self.cache.total_bytes / (1024 * 1024)
        self.graph_view.set_cache_text(f"Cache: {mb:.1f} MB")
        scope = "Full frame" if is_full_frame else "ROI"
        self.status_label.setText(f"{scope} · {result.total_ms:.0f} ms")
        self._sync_focused_to_viewer()
        if result.cells_table is not None or result.metrics:
            self.results_ready.emit(result, scope)

    def _clear_viewer_layers(self) -> None:
        self._syncing_layers = True
        try:
            for attr in ("_preview_layer", "_result_layer"):
                layer = getattr(self, attr, None)
                if layer is not None and layer in self.viewer.layers:
                    self.viewer.layers.remove(layer)
                setattr(self, attr, None)
        finally:
            self._syncing_layers = False

    def _sync_focused_to_viewer(self) -> None:
        if self._last_result is None or self._disposed:
            return
        nid = self.workflow.active_node or self._last_result.focused_node_id
        out = self._last_result.node_outputs.get(nid or "")
        if out is None or out.data is None:
            return

        y0, _, x0, _ = self._last_result.bounds
        name = f"{DAG_PREVIEW_LAYER}:{out.op.split('.')[-1]}"
        mode = self._overlay_mode

        try:
            roi_layer = self.viewer.layers["Magic Wand ROI"]
        except KeyError:
            roi_layer = None
        prev_active = getattr(self.viewer.layers.selection, "active", None)

        self._syncing_layers = True
        try:
            existing = (
                self._preview_layer
                if self._preview_layer is not None and self._preview_layer in self.viewer.layers
                else None
            )

            if out.kind in ("mask", "labels") and mode == "Distance transform":
                lbl = np.asarray(out.data)
                if out.kind == "mask":
                    lbl = cc_label(lbl != 0).astype(np.int32)
                dist = compute_dist(lbl, max_value=7.0)
                if isinstance(existing, Image):
                    existing.name = name
                    existing.translate = (y0, x0)
                    existing.data = dist
                    existing.colormap = "magma"
                    existing.opacity = 0.85
                    existing.contrast_limits = (0.0, 7.0)
                    existing.blending = "translucent_no_depth"
                    self._preview_layer = existing
                else:
                    if existing is not None:
                        self.viewer.layers.remove(existing)
                    self._preview_layer = self.viewer.add_image(
                        dist, name=name, translate=(y0, x0), colormap="magma",
                        blending="translucent_no_depth", opacity=0.85, contrast_limits=(0.0, 7.0),
                    )
            elif out.kind in ("mask", "labels"):
                arr = np.asarray(out.data, dtype=np.int32 if out.kind == "labels" else np.uint8)
                contour = 2 if mode == "Contour" else 0
                opacity = 0.9 if mode == "Contour" else (1.0 if mode == "Opaque" else 0.55)
                if (
                    isinstance(existing, Labels)
                    and getattr(existing.data, "shape", None) == arr.shape
                    and getattr(existing.data, "dtype", None) == arr.dtype
                ):
                    existing.name = name
                    existing.translate = (y0, x0)
                    existing.data = arr
                    existing.opacity = opacity
                    existing.contour = contour
                    existing.blending = "translucent_no_depth"
                    existing.visible = True
                    if hasattr(existing, "refresh"):
                        existing.refresh()
                    self._preview_layer = existing
                else:
                    if existing is not None:
                        self.viewer.layers.remove(existing)
                    self._preview_layer = self.viewer.add_labels(
                        arr, name=name, translate=(y0, x0), opacity=opacity, blending="translucent_no_depth",
                    )
                    self._preview_layer.contour = contour
            elif out.kind == "points":
                pts = np.asarray(out.data, dtype=np.float64)
                if isinstance(existing, Points):
                    existing.name = name
                    existing.data = pts
                    existing.blending = "translucent_no_depth"
                    self._preview_layer = existing
                else:
                    if existing is not None:
                        self.viewer.layers.remove(existing)
                    self._preview_layer = self.viewer.add_points(
                        pts, name=name, size=5,
                        face_color=DARK.warning, border_color="#111111", blending="translucent_no_depth",
                    )
            elif out.kind == "outlines":
                polys = list(out.data)
                if existing is not None:
                    self.viewer.layers.remove(existing)
                self._preview_layer = self.viewer.add_shapes(
                    polys, name=name, shape_type="polygon",
                    edge_color=DARK.success, edge_width=1.5, face_color="transparent",
                    blending="translucent_no_depth",
                )
            elif out.kind == "midlines":
                paths = list(out.data)
                if existing is not None:
                    self.viewer.layers.remove(existing)
                self._preview_layer = self.viewer.add_shapes(
                    paths, name=name, shape_type="path",
                    edge_color=DARK.warning, edge_width=1.5, blending="translucent_no_depth",
                )
            elif out.kind == "image":
                arr = np.asarray(out.data)
                clims = _auto_clims(arr)
                if isinstance(existing, Image):
                    existing.name = name
                    existing.translate = (y0, x0)
                    existing.data = arr
                    existing.colormap = "viridis"
                    existing.opacity = 0.75
                    existing.contrast_limits = clims
                    existing.blending = "translucent_no_depth"
                    self._preview_layer = existing
                else:
                    if existing is not None:
                        self.viewer.layers.remove(existing)
                    self._preview_layer = self.viewer.add_image(
                        arr, name=name, translate=(y0, x0), colormap="viridis",
                        blending="translucent_no_depth", opacity=0.75, contrast_limits=clims,
                    )

            # Always keep Magic Wand ROI on top and active so the user can keep dragging/resizing it.
            if roi_layer is not None and roi_layer in self.viewer.layers:
                try:
                    idx = self.viewer.layers.index(roi_layer)
                    if idx < len(self.viewer.layers) - 1:
                        self.viewer.layers.move(idx, len(self.viewer.layers))
                    if roi_layer.visible:
                        self.viewer.layers.selection.active = roi_layer
                except Exception:
                    pass
            elif prev_active is not None and prev_active in self.viewer.layers:
                try:
                    self.viewer.layers.selection.active = prev_active
                except Exception:
                    pass
        finally:
            self._syncing_layers = False
