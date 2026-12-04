"""Filesystem- and ``momia3.Project``-backed Project sidebar.

Supports two seamless modes in one panel:

1. **Plain folder mode** — browse any directory of supported microscopy files
   and loose image files (original behavior), with a one-click action to
   initialize a structured ``.momia3`` :class:`momia3.Project` linked to that
   read-only image folder.
2. **Project mode** — when opening a ``.momia3`` Project directory (containing
   ``manifest.json``), renders its registered FOVs grouped by ``batch_id`` /
   ``well``, indicates which FOVs already have compressed labels in
   ``derived.zarr``, surfaces saved calibrations/tables/pipelines, and provides
   a ``Raw / Calibrated`` preview toggle.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from qtpy.QtCore import QSize, QTimer, Qt, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QSizePolicy,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..io import is_supported, supported_suffixes
from ..project import Project
from .icons import line_icon
from .theme import Tokens, build_stylesheet

__all__ = ["ProjectSidebar"]

PATH_ROLE = Qt.UserRole
IMAGE_ROLE = Qt.UserRole + 1
PENDING_ROLE = Qt.UserRole + 2
FOV_ID_ROLE = Qt.UserRole + 3


class _ProjectTree(QTreeWidget):
    paths_dropped = Signal(list)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event) -> None:
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        if paths:
            self.paths_dropped.emit(paths)
            event.acceptProposedAction()
        else:
            super().dropEvent(event)


class ProjectSidebar(QWidget):
    """Left sidebar supporting both plain image folders and ``momia3.Project`` bundles."""

    image_selected = Signal(str)
    fov_selected = Signal(object, int, bool)  # (Project, fov_id, calibrated)
    project_changed = Signal(object)  # Project | None
    save_labels_requested = Signal()

    def __init__(
        self,
        path: Path | None = None,
        tokens: Tokens | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.tokens = tokens or Tokens()
        self.setObjectName("ProjectSidebar")
        self.setStyleSheet(build_stylesheet(self.tokens))
        self.project_path: Path | None = (path or (Path.cwd() / "data")).resolve()
        self.active_project: Project | None = None
        self.active_fov_id: int | None = None
        self.loose_files: list[Path] = []
        self.setAcceptDrops(True)
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(self.tokens.space(0.6))

        header = QHBoxLayout()
        title = QLabel("PROJECT")
        title.setProperty("role", "section")
        header.addWidget(title)
        header.addStretch(1)
        self.init_project_button = self._tool_button(
            "layers", "Initialize momia3 Project from current folder", self._init_project_dialog
        )
        header.addWidget(self.init_project_button)
        self.save_labels_button = self._tool_button(
            "save",
            "Save active Labels layer back to Project (derived.zarr)",
            self.save_labels_requested.emit,
        )
        self.save_labels_button.setVisible(False)
        header.addWidget(self.save_labels_button)
        self.folder_button = self._tool_button("folder", "Open folder or .momia3 Project", self._choose_project)
        header.addWidget(self.folder_button)
        self.add_files_button = self._tool_button("plus", "Add / register image files", self._add_images_dialog)
        header.addWidget(self.add_files_button)
        self.refresh_button = self._tool_button("refresh", "Refresh project tree", self.refresh)
        header.addWidget(self.refresh_button)
        root.addLayout(header)

        self.path_label = QLabel()
        self.path_label.setProperty("role", "dim")
        self.path_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.path_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.path_label.setMinimumWidth(0)
        root.addWidget(self.path_label)

        self.calibrated_checkbox = QCheckBox("Calibrated view")
        self.calibrated_checkbox.setToolTip(
            "Replay BaSiC / drift / PICASSO calibrations on the fly from untouched raw images"
        )
        self.calibrated_checkbox.setVisible(False)
        self.calibrated_checkbox.toggled.connect(self._on_calibrated_toggled)
        root.addWidget(self.calibrated_checkbox)

        self.tree = _ProjectTree()
        self.tree.setObjectName("ProjectTree")
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(self.tokens.px(14))
        self.tree.setAnimated(True)
        self.tree.setTextElideMode(Qt.ElideRight)
        self.tree.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.tree.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.tree.setIconSize(QSize(14, 14))
        self.tree.itemClicked.connect(self._on_clicked)
        self.tree.itemExpanded.connect(self._on_expanded)
        self.tree.paths_dropped.connect(self._drop_paths)
        self.tree.setAcceptDrops(True)
        root.addWidget(self.tree, 1)
        self.open_project(self.project_path)

    def _tool_button(self, icon: str, tooltip: str, callback) -> QToolButton:
        button = QToolButton()
        button.setObjectName("ProjectToolButton")
        button.setIcon(line_icon(icon, "#b8b8b8"))
        button.setIconSize(QSize(16, 16))
        button.setFixedSize(24, 24)
        button.setToolTip(tooltip)
        button.clicked.connect(callback)
        return button

    def open_project(self, path: str | Path) -> None:
        candidate = Path(path).expanduser().resolve()
        if not candidate.is_dir():
            return
        self.project_path = candidate
        self.loose_files = []
        self.active_fov_id = None
        if Project.is_project(candidate):
            self.active_project = Project.open(candidate)
            has_cals = any(self.active_project.list_calibrations().values())
            self.calibrated_checkbox.blockSignals(True)
            self.calibrated_checkbox.setChecked(has_cals)
            self.calibrated_checkbox.setVisible(True)
            self.calibrated_checkbox.blockSignals(False)
            self.init_project_button.setVisible(False)
            self.save_labels_button.setVisible(True)
        else:
            self.active_project = None
            self.calibrated_checkbox.blockSignals(True)
            self.calibrated_checkbox.setChecked(False)
            self.calibrated_checkbox.setVisible(False)
            self.calibrated_checkbox.blockSignals(False)
            self.init_project_button.setVisible(True)
            self.save_labels_button.setVisible(False)
        self.project_changed.emit(self.active_project)
        self.refresh()

    def init_project_from_folder(
        self,
        target_dir: str | Path | None = None,
        *,
        name: str | None = None,
        batch_id: str | None = None,
    ) -> Project:
        """Create a ``momia3.Project`` linked to the current plain folder and open it.

        Raw image files remain untouched in ``self.project_path`` (linked via
        ``RAW_ROOT``).
        """
        if self.project_path is None or not self.project_path.is_dir():
            raise ValueError("No valid source folder is open")
        source_dir = self.project_path
        if target_dir is None:
            target = source_dir.parent / f"{source_dir.name}.momia3"
        else:
            target = Path(target_dir).expanduser().resolve()
        proj = Project.create(
            target,
            name=name or source_dir.name,
            raw_roots={"RAW_ROOT": source_dir},
        )
        proj.register_fovs(source_dir, root_name="RAW_ROOT", batch_id=batch_id)
        self.open_project(target)
        return proj

    def add_images(self, paths: list[str | Path]) -> None:
        resolved_paths = [Path(p).expanduser().resolve() for p in paths]
        if self.active_project is not None:
            # Dropping another .momia3 Project switches to it; otherwise register FOVs.
            for p in resolved_paths:
                if Project.is_project(p):
                    self.open_project(p)
                    return
            self.active_project.register_fovs(resolved_paths)
            self.refresh()
            return

        for path in resolved_paths:
            if Project.is_project(path):
                self.open_project(path)
                return
            if path.is_dir() and not is_supported(path):
                # Dropping/choosing a normal folder starts a new folder workspace.
                self.open_project(path)
                return
            if not is_supported(path):
                continue
            if path not in self.loose_files:
                self.loose_files.append(path)
        self.refresh()

    def refresh(self) -> None:
        if self.active_project is not None and self.project_path is not None:
            if Project.is_project(self.project_path):
                self.active_project = Project.open(self.project_path)
        self._refresh_label()
        self.tree.clear()
        if self.active_project is not None:
            self._populate_project_tree(self.active_project)
        else:
            if self.loose_files:
                loose = QTreeWidgetItem(["Loose images"])
                loose.setFlags(loose.flags() & ~Qt.ItemIsSelectable)
                for path in self.loose_files:
                    loose.addChild(self._image_item(path))
                self.tree.addTopLevelItem(loose)
                loose.setExpanded(True)
            if self.project_path is not None:
                self._populate(self.tree.invisibleRootItem(), self.project_path)
            if not self.tree.topLevelItemCount():
                placeholder = QTreeWidgetItem(["Open a folder or add images"])
                placeholder.setFlags(placeholder.flags() & ~Qt.ItemIsSelectable)
                self.tree.addTopLevelItem(placeholder)
        self.tree.scrollToTop()
        QTimer.singleShot(0, self.tree.scrollToTop)

    def _populate_project_tree(self, proj: Project) -> None:
        fov_df = proj.fovs
        labeled_ids = set(proj.labeled_fov_ids)

        fovs_root = QTreeWidgetItem([f"FOVs ({fov_df.height})"])
        fovs_root.setFlags(fovs_root.flags() & ~Qt.ItemIsSelectable)
        fovs_root.setIcon(0, line_icon("folder", "#9e9e9e"))
        self.tree.addTopLevelItem(fovs_root)

        if fov_df.height == 0:
            empty_item = QTreeWidgetItem(["Add images (+) to register FOVs"])
            empty_item.setFlags(empty_item.flags() & ~Qt.ItemIsSelectable)
            fovs_root.addChild(empty_item)
        else:
            batch_groups: dict[str, QTreeWidgetItem] = {}
            rows = fov_df.sort("fov_id").iter_rows(named=True)
            batches = [r.get("batch_id") for r in fov_df.select("batch_id").iter_rows(named=True)]
            use_batch_nodes = any(b is not None and str(b) != "" for b in batches)

            for row in rows:
                fov_id = int(row["fov_id"])
                batch = str(row["batch_id"]) if row.get("batch_id") else "Default"
                well = row.get("well")
                scene_name = str(row.get("scene_name") or f"FOV {fov_id}")
                label_parts = [f"#{fov_id}"]
                if well:
                    label_parts.append(str(well))
                label_parts.append(scene_name)
                if fov_id in labeled_ids:
                    label_parts.append("[seg]")

                item = QTreeWidgetItem([" · ".join(label_parts)])
                item.setIcon(0, line_icon("image", "#22d3ee" if fov_id in labeled_ids else "#b8b8b8"))
                item.setData(0, FOV_ID_ROLE, fov_id)
                item.setData(0, IMAGE_ROLE, True)
                tip_lines = [
                    f"FOV {fov_id} · {row.get('source_uri')}",
                    f"shape={row.get('n_frames')}x{row.get('height')}x{row.get('width')} · {row.get('pixel_microns'):.4g} µm/px",
                ]
                for extra_k in ("compound", "drug", "treatment", "strain", "fold_mic", "concentration"):
                    if extra_k in row and row[extra_k] is not None:
                        tip_lines.append(f"{extra_k}: {row[extra_k]}")
                item.setToolTip(0, "\n".join(tip_lines))

                if use_batch_nodes:
                    parent_node = batch_groups.get(batch)
                    if parent_node is None:
                        parent_node = QTreeWidgetItem([batch])
                        parent_node.setFlags(parent_node.flags() & ~Qt.ItemIsSelectable)
                        parent_node.setIcon(0, line_icon("folder", "#9e9e9e"))
                        fovs_root.addChild(parent_node)
                        parent_node.setExpanded(True)
                        batch_groups[batch] = parent_node
                    parent_node.addChild(item)
                else:
                    fovs_root.addChild(item)
        fovs_root.setExpanded(True)

        # Calibrations summary
        cals = proj.list_calibrations()
        n_cals = sum(len(v) for v in cals.values())
        if n_cals > 0:
            cal_root = QTreeWidgetItem([f"Calibrations ({n_cals})"])
            cal_root.setFlags(cal_root.flags() & ~Qt.ItemIsSelectable)
            for kind, keys in cals.items():
                for key in keys:
                    child = QTreeWidgetItem([f"{kind}: {key}"])
                    child.setFlags(child.flags() & ~Qt.ItemIsSelectable)
                    cal_root.addChild(child)
            self.tree.addTopLevelItem(cal_root)

        # Tables summary
        shards = {k: len(proj.list_table_shards(k)) for k in ("cells", "edges", "tracks")}
        if any(shards.values()):
            tbl_root = QTreeWidgetItem(["Tables"])
            tbl_root.setFlags(tbl_root.flags() & ~Qt.ItemIsSelectable)
            for k, count in shards.items():
                if count > 0:
                    child = QTreeWidgetItem([f"{k} ({count} shards)"])
                    child.setFlags(child.flags() & ~Qt.ItemIsSelectable)
                    tbl_root.addChild(child)
            self.tree.addTopLevelItem(tbl_root)

        # Saved pipelines summary
        pipelines = proj.list_pipelines()
        if pipelines:
            pipe_root = QTreeWidgetItem([f"Pipelines ({len(pipelines)})"])
            pipe_root.setFlags(pipe_root.flags() & ~Qt.ItemIsSelectable)
            for name in pipelines:
                child = QTreeWidgetItem([name])
                child.setFlags(child.flags() & ~Qt.ItemIsSelectable)
                pipe_root.addChild(child)
            self.tree.addTopLevelItem(pipe_root)

    def _refresh_label(self) -> None:
        if self.active_project is not None:
            n_fovs = self.active_project.fovs.height
            text = f"{self.active_project.name} · {n_fovs} FOVs"
            tooltip = str(self.active_project.root)
        elif self.project_path is None:
            text = "Unsaved project"
            tooltip = text
        else:
            text = self.project_path.name or str(self.project_path)
            tooltip = str(self.project_path)
        if self.loose_files:
            text += f" · {len(self.loose_files)} loose"
        self.path_label.setText(text)
        self.path_label.setToolTip(tooltip)

    def _init_project_dialog(self) -> None:
        if self.project_path is None or not self.project_path.is_dir():
            return
        default_target = self.project_path.parent / f"{self.project_path.name}.momia3"
        selected = QFileDialog.getExistingDirectory(
            self,
            "Choose parent directory for new .momia3 Project",
            str(default_target.parent),
        )
        if not selected:
            return
        target = Path(selected) / f"{self.project_path.name}.momia3"
        try:
            self.init_project_from_folder(target)
        except Exception as exc:
            QMessageBox.warning(self, "Initialize Project failed", str(exc))

    def _choose_project(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self, "Open project folder", str(self.project_path or Path.cwd())
        )
        if selected:
            self.open_project(selected)

    def _add_images_dialog(self) -> None:
        start = str(self.project_path or Path.cwd())
        patterns = " ".join(f"*{sfx}" for sfx in supported_suffixes())
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Add image files",
            start,
            f"Microscopy Images ({patterns});;All files (*)",
        )
        if files:
            self.add_images(files)

    def _drop_paths(self, paths: list[Path]) -> None:
        self.add_images(paths)

    def save_labels_to_project(
        self, labels: Any, *, fov_id: int | None = None
    ) -> int:
        """Persist a 2D/3D label array back into the active Project's ``derived.zarr``."""
        if self.active_project is None:
            raise RuntimeError("No active momia3.Project is open.")
        target_fov = self.active_fov_id if fov_id is None else int(fov_id)
        if target_fov is None:
            raise RuntimeError("No active FOV selected in ProjectSidebar.")
        import numpy as np

        arr = np.asarray(labels)
        if arr.ndim == 2:
            arr = arr[np.newaxis, ...]
        self.active_project.write_labels(target_fov, arr)
        self.refresh()
        return target_fov

    def save_pipeline_to_project(
        self, name: str, spec: dict[str, Any]
    ) -> Path:
        """Save a pipeline JSON definition into the active Project's ``pipelines/``."""
        if self.active_project is None:
            raise RuntimeError("No active momia3.Project is open.")
        out = self.active_project.save_pipeline(name, spec)
        self.refresh()
        return out

    def _on_calibrated_toggled(self, checked: bool) -> None:
        if self.active_project is not None and self.active_fov_id is not None:
            self.fov_selected.emit(self.active_project, int(self.active_fov_id), bool(checked))

    def _populate(self, parent: QTreeWidgetItem, directory: Path) -> None:
        try:
            entries = sorted(directory.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower()))
        except OSError:
            return
        for entry in entries:
            if Project.is_project(entry):
                item = QTreeWidgetItem([f"{entry.name} [Project]"])
                item.setIcon(0, line_icon("layers", "#22d3ee"))
                item.setData(0, PATH_ROLE, str(entry))
                item.setData(0, IMAGE_ROLE, False)
                item.setToolTip(0, f"momia3 Project: {entry}")
                parent.addChild(item)
            elif entry.is_dir() and is_supported(entry):
                item = self._image_item(entry)
                parent.addChild(item)
            elif entry.is_dir():
                item = QTreeWidgetItem([entry.name])
                item.setIcon(0, line_icon("folder", "#9e9e9e"))
                item.setData(0, PATH_ROLE, str(entry))
                item.setData(0, IMAGE_ROLE, False)
                item.setData(0, PENDING_ROLE, True)
                item.addChild(QTreeWidgetItem(["…"]))
                item.setToolTip(0, str(entry))
                parent.addChild(item)
            elif is_supported(entry):
                parent.addChild(self._image_item(entry))

    def _image_item(self, path: Path) -> QTreeWidgetItem:
        item = QTreeWidgetItem([path.name])
        item.setIcon(0, line_icon("image", "#b8b8b8"))
        item.setData(0, PATH_ROLE, str(path))
        item.setData(0, IMAGE_ROLE, True)
        item.setToolTip(0, str(path))
        return item

    def _on_expanded(self, item: QTreeWidgetItem) -> None:
        raw = item.data(0, PATH_ROLE)
        if not item.data(0, PENDING_ROLE) or raw is None:
            return
        path = Path(raw)
        if not path.is_dir():
            return
        item.setData(0, PENDING_ROLE, False)
        item.takeChildren()
        self._populate(item, path)

    def _on_clicked(self, item: QTreeWidgetItem, _column: int) -> None:
        fov_id = item.data(0, FOV_ID_ROLE)
        if fov_id is not None and self.active_project is not None:
            self.active_fov_id = int(fov_id)
            self.fov_selected.emit(
                self.active_project,
                int(fov_id),
                bool(self.calibrated_checkbox.isChecked()),
            )
            return

        raw = item.data(0, PATH_ROLE)
        if raw is None:
            return
        path = Path(raw)
        if Project.is_project(path):
            self.open_project(path)
            return
        if item.data(0, IMAGE_ROLE):
            self.image_selected.emit(str(path))
            return
        if path.is_dir():
            item.setExpanded(not item.isExpanded())
