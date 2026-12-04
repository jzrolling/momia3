"""Embedded streaming Agent Copilot panel for ``MainShell``'s right inspector.

Features:
- Collapsible vertical drawer inside ``_InspectorPanel`` preserving 100% of
  manual parameter forms above.
- One-click ``Perceive ROI`` button, ``[✦ node_id]`` focus pill, ``[Upstream Fix]``
  badges, live streaming tokens, inline snapshot thumbnail strip, ``Undo``,
  and ``Stop`` interruption via :class:`~momia3.agent.harness.CancelToken`.
- Model profile switcher + editor dialog persisted only in user-local config.
"""

from __future__ import annotations

import base64
from typing import Any, Callable

from qtpy.QtCore import QSize, QThread, Qt, Signal
from qtpy.QtGui import QPixmap, QTextCursor
from qtpy.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from momia3.agent.harness import AgentEvent, AgentSession, CancelToken
from momia3.agent.providers import (
    AgentProfile,
    LLMBackend,
    build_backend,
    load_agent_profiles,
    save_agent_profiles,
)

from .icons import line_icon
from .theme import Tokens, build_stylesheet

__all__ = ["AgentCopilotPanel", "AgentProfileDialog"]


class _AgentTurnWorker(QThread):
    """Background thread streaming ``AgentEvent`` items from ``AgentSession.run_turn``."""

    event_emitted = Signal(object)
    finished_turn = Signal()

    def __init__(
        self,
        session: AgentSession,
        prompt: str,
        *,
        focus_node_id: str | None,
        auto_perceive: bool,
        cancel_token: CancelToken,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.session = session
        self.prompt = prompt
        self.focus_node_id = focus_node_id
        self.auto_perceive = auto_perceive
        self.cancel_token = cancel_token

    def run(self) -> None:
        try:
            for ev in self.session.run_turn(
                self.prompt,
                focus_node_id=self.focus_node_id,
                auto_perceive=self.auto_perceive,
                cancel_token=self.cancel_token,
            ):
                self.event_emitted.emit(ev)
        except Exception as exc:
            self.event_emitted.emit(AgentEvent(kind="error", text=str(exc)))
        finally:
            self.finished_turn.emit()


class AgentProfileDialog(QDialog):
    """Modal editor for user-local multimodal model profiles."""

    profiles_updated = Signal(list, int)

    def __init__(
        self,
        profiles: list[AgentProfile],
        active_index: int,
        tokens: Tokens,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.tokens = tokens
        self._profiles = [AgentProfile(**p.__dict__) for p in profiles]
        self._active = max(0, min(len(self._profiles) - 1, active_index))
        self.setObjectName("AgentProfileDialog")
        self.setWindowTitle("Copilot Model Profiles")
        self.setMinimumWidth(tokens.px(420))
        self.setStyleSheet(build_stylesheet(tokens))

        root = QVBoxLayout(self)
        root.setContentsMargins(tokens.space(1.2), tokens.space(1.2), tokens.space(1.2), tokens.space(1.2))
        root.setSpacing(tokens.space(0.8))

        top = QHBoxLayout()
        self.profile_combo = QComboBox()
        for p in self._profiles:
            self.profile_combo.addItem(p.name)
        self.profile_combo.setCurrentIndex(self._active)
        self.profile_combo.currentIndexChanged.connect(self._on_select)
        top.addWidget(self.profile_combo, 1)
        root.addLayout(top)

        form = QFormLayout()
        form.setSpacing(tokens.space(0.6))
        self.provider_combo = QComboBox()
        self.provider_combo.addItems(["openai_compat", "gemini"])
        self.base_url_edit = QLineEdit()
        self.model_edit = QLineEdit()
        self.key_env_edit = QLineEdit()
        self.pack_combo = QComboBox()
        self.pack_combo.addItems(["grid", "auto", "separate"])
        self.turns_spin = QSpinBox()
        self.turns_spin.setRange(1, 16)

        form.addRow("Provider", self.provider_combo)
        form.addRow("Base URL", self.base_url_edit)
        form.addRow("Model", self.model_edit)
        form.addRow("API Key Env Var", self.key_env_edit)
        form.addRow("Vision Pack", self.pack_combo)
        form.addRow("Max Turns", self.turns_spin)
        root.addLayout(form)

        note = QLabel("Keys are read from environment variables only (never stored in Project files).")
        note.setProperty("role", "dim")
        note.setWordWrap(True)
        root.addWidget(note)

        btns = QHBoxLayout()
        btns.addStretch(1)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        save_btn = QPushButton("Save & Use")
        save_btn.setProperty("variant", "primary")
        save_btn.clicked.connect(self._save)
        btns.addWidget(cancel_btn)
        btns.addWidget(save_btn)
        root.addLayout(btns)

        self._load_fields(self._active)

    def _load_fields(self, idx: int) -> None:
        p = self._profiles[idx]
        self.provider_combo.setCurrentText(p.provider)
        self.base_url_edit.setText(p.base_url)
        self.model_edit.setText(p.model)
        self.key_env_edit.setText(p.api_key_env)
        self.pack_combo.setCurrentText(p.vision_pack_mode)
        self.turns_spin.setValue(int(p.max_turns))

    def _commit_current(self) -> None:
        p = self._profiles[self._active]
        p.provider = self.provider_combo.currentText()  # type: ignore[assignment]
        p.base_url = self.base_url_edit.text().strip()
        p.model = self.model_edit.text().strip()
        p.api_key_env = self.key_env_edit.text().strip()
        p.vision_pack_mode = self.pack_combo.currentText()  # type: ignore[assignment]
        p.max_turns = int(self.turns_spin.value())

    def _on_select(self, idx: int) -> None:
        if 0 <= idx < len(self._profiles):
            self._commit_current()
            self._active = idx
            self._load_fields(idx)

    def _save(self) -> None:
        self._commit_current()
        try:
            save_agent_profiles(self._profiles)
        except Exception:
            pass
        self.profiles_updated.emit(self._profiles, self._active)
        self.accept()


class AgentCopilotPanel(QFrame):
    """Collapsible Copilot drawer docked beneath ``InspectorTabs``."""

    collapse_toggled = Signal(bool)

    def __init__(
        self,
        tokens: Tokens,
        parent: QWidget | None = None,
        *,
        backend_factory: Callable[[AgentProfile], LLMBackend] | None = None,
    ) -> None:
        super().__init__(parent)
        self.tokens = tokens
        self.setObjectName("AgentCopilotPanel")
        self._backend_factory = backend_factory or build_backend
        self._controller: Any = None
        self._session: AgentSession | None = None
        self._worker: _AgentTurnWorker | None = None
        self._cancel_token = CancelToken()
        self._profiles = load_agent_profiles()
        self._active_profile_idx = 0
        self._focus_node_id: str | None = None
        self._collapsed = False
        self._streaming_line_open = False

        root = QVBoxLayout(self)
        root.setContentsMargins(tokens.space(0.6), tokens.space(0.5), tokens.space(0.6), tokens.space(0.5))
        root.setSpacing(tokens.space(0.5))

        # Header row
        hdr = QHBoxLayout()
        hdr.setSpacing(tokens.space(0.4))
        self.collapse_btn = QToolButton()
        self.collapse_btn.setObjectName("CopilotCollapseButton")
        self.collapse_btn.setText("▾ ✦ Copilot")
        self.collapse_btn.setToolTip("Collapse / expand Copilot drawer")
        self.collapse_btn.setFocusPolicy(Qt.NoFocus)
        self.collapse_btn.clicked.connect(self.toggle_collapsed)
        hdr.addWidget(self.collapse_btn)

        self.profile_combo = QComboBox()
        self.profile_combo.setObjectName("CopilotProfileCombo")
        self.profile_combo.setMaximumWidth(tokens.px(160))
        for prof in self._profiles:
            self.profile_combo.addItem(prof.name)
        self.profile_combo.currentIndexChanged.connect(self._on_profile_changed)
        hdr.addWidget(self.profile_combo)

        self.settings_btn = QToolButton()
        self.settings_btn.setObjectName("CopilotSettingsButton")
        self.settings_btn.setText("⚙")
        self.settings_btn.setToolTip("Configure Copilot model profile")
        self.settings_btn.setFocusPolicy(Qt.NoFocus)
        self.settings_btn.clicked.connect(self._open_profile_dialog)
        hdr.addWidget(self.settings_btn)

        hdr.addStretch(1)

        self.undo_btn = QToolButton()
        self.undo_btn.setObjectName("CopilotUndoButton")
        self.undo_btn.setText("Undo")
        self.undo_btn.setToolTip("Undo last Agent workflow step")
        self.undo_btn.setFocusPolicy(Qt.NoFocus)
        self.undo_btn.clicked.connect(self._on_undo_clicked)
        hdr.addWidget(self.undo_btn)

        self.clear_btn = QToolButton()
        self.clear_btn.setObjectName("CopilotClearButton")
        self.clear_btn.setText("Clear")
        self.clear_btn.setToolTip("Reset Copilot chat context")
        self.clear_btn.setFocusPolicy(Qt.NoFocus)
        self.clear_btn.clicked.connect(self.reset_session)
        hdr.addWidget(self.clear_btn)
        root.addLayout(hdr)

        # Collapsible body container
        self._body = QWidget()
        body_lay = QVBoxLayout(self._body)
        body_lay.setContentsMargins(0, 0, 0, 0)
        body_lay.setSpacing(tokens.space(0.45))

        # Action / Context pill row
        ctx_row = QHBoxLayout()
        ctx_row.setSpacing(tokens.space(0.4))
        self.perceive_btn = QPushButton("Perceive ROI")
        self.perceive_btn.setObjectName("CopilotPerceiveButton")
        self.perceive_btn.setIcon(line_icon("wand", tokens.palette.accent, 13))
        self.perceive_btn.setIconSize(QSize(13, 13))
        self.perceive_btn.setToolTip("Inspect current Magic Wand ROI and suggest/evaluate workflow")
        self.perceive_btn.clicked.connect(self.trigger_perceive_roi)
        ctx_row.addWidget(self.perceive_btn)

        self.node_pill = QPushButton("")
        self.node_pill.setObjectName("CopilotNodePill")
        self.node_pill.setVisible(False)
        self.node_pill.setToolTip("Click to clear node focus")
        self.node_pill.clicked.connect(lambda: self.set_focus_node(None))
        ctx_row.addWidget(self.node_pill)

        self.upstream_badge = QLabel("")
        self.upstream_badge.setObjectName("CopilotUpstreamBadge")
        self.upstream_badge.setProperty("role", "chip-ok")
        self.upstream_badge.setVisible(False)
        ctx_row.addWidget(self.upstream_badge)

        ctx_row.addStretch(1)
        body_lay.addLayout(ctx_row)

        # Live snapshot preview strip + status
        self.status_label = QLabel("Ready · Select ROI or click ✦ on any DAG node")
        self.status_label.setProperty("role", "dim")
        body_lay.addWidget(self.status_label)

        self.preview_label = QLabel()
        self.preview_label.setObjectName("CopilotSnapshotPreview")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setVisible(False)
        self.preview_label.setMaximumHeight(tokens.px(110))
        body_lay.addWidget(self.preview_label)

        # Transcript output
        self.transcript = QTextEdit()
        self.transcript.setObjectName("CopilotTranscript")
        self.transcript.setReadOnly(True)
        self.transcript.setPlaceholderText("Ask about the ROI, cell clumping, or a DAG node…")
        body_lay.addWidget(self.transcript, 1)

        # Prompt input + Send / Stop
        in_row = QHBoxLayout()
        in_row.setSpacing(tokens.space(0.4))
        self.prompt_input = QLineEdit()
        self.prompt_input.setObjectName("CopilotPromptInput")
        self.prompt_input.setPlaceholderText("Describe assay or ask about node…")
        self.prompt_input.returnPressed.connect(self._on_send_clicked)
        in_row.addWidget(self.prompt_input, 1)

        self.send_btn = QPushButton("Send")
        self.send_btn.setObjectName("CopilotSendButton")
        self.send_btn.setProperty("variant", "primary")
        self.send_btn.clicked.connect(self._on_send_clicked)
        in_row.addWidget(self.send_btn)
        body_lay.addLayout(in_row)

        root.addWidget(self._body, 1)

    def set_controller(self, controller: Any) -> None:
        self._controller = controller
        self._session = None

    def set_tokens(self, tokens: Tokens) -> None:
        self.tokens = tokens
        self.setStyleSheet(build_stylesheet(tokens))
        self.perceive_btn.setIcon(line_icon("wand", tokens.palette.accent, 13))

    def toggle_collapsed(self) -> None:
        self.set_collapsed(not self._collapsed)

    def set_collapsed(self, collapsed: bool) -> None:
        self._collapsed = bool(collapsed)
        self._body.setVisible(not self._collapsed)
        self.collapse_btn.setText(("▸" if self._collapsed else "▾") + " ✦ Copilot")
        self.collapse_toggled.emit(self._collapsed)

    def set_focus_node(self, node_id: str | None) -> None:
        self._focus_node_id = node_id
        if node_id:
            self.node_pill.setText(f"✦ {node_id} ×")
            self.node_pill.setVisible(True)
            self.prompt_input.setPlaceholderText(f"Ask about node '{node_id}'…")
        else:
            self.node_pill.setVisible(False)
            self.prompt_input.setPlaceholderText("Describe assay or ask about ROI…")

    def focus_on_node(self, node_id: str) -> None:
        """Expand drawer, attach ``[✦ node_id]`` capsule, and focus prompt input."""
        if self._collapsed:
            self.set_collapsed(False)
        self.set_focus_node(node_id)
        self.prompt_input.setFocus()

    def active_profile(self) -> AgentProfile:
        return self._profiles[self._active_profile_idx]

    def _ensure_session(self) -> AgentSession:
        if self._controller is None:
            raise RuntimeError("No controller bound to AgentCopilotPanel.")
        if self._session is None:
            prof = self.active_profile()
            backend = self._backend_factory(prof)
            self._session = AgentSession(self._controller, backend, prof)
        return self._session

    def reset_session(self) -> None:
        if self._session is not None:
            self._session.reset()
        self.transcript.clear()
        self.preview_label.clear()
        self.preview_label.setVisible(False)
        self.upstream_badge.setVisible(False)
        self.status_label.setText("Session cleared")

    def _on_profile_changed(self, idx: int) -> None:
        if 0 <= idx < len(self._profiles):
            self._active_profile_idx = idx
            self._session = None

    def _open_profile_dialog(self) -> None:
        dlg = AgentProfileDialog(self._profiles, self._active_profile_idx, self.tokens, self)
        dlg.profiles_updated.connect(self._on_profiles_saved)
        dlg.exec()

    def _on_profiles_saved(self, profiles: list[AgentProfile], active_idx: int) -> None:
        self._profiles = profiles
        self._active_profile_idx = active_idx
        self.profile_combo.blockSignals(True)
        self.profile_combo.clear()
        for p in self._profiles:
            self.profile_combo.addItem(p.name)
        self.profile_combo.setCurrentIndex(active_idx)
        self.profile_combo.blockSignals(False)
        self._session = None

    def _on_undo_clicked(self) -> None:
        if self._controller is not None and self._controller.undo():
            self.status_label.setText("Reverted last workflow edit")
            self._append_line("<i>↩ Reverted last workflow edit.</i>")

    def trigger_perceive_roi(self) -> None:
        self.set_focus_node(None)
        self.submit_prompt(
            "Inspect the ROI channels and current segmentation QC, then propose or tune the DAG."
        )

    def _on_send_clicked(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._cancel_token.cancel()
            self.status_label.setText("Stopping…")
            return
        text = self.prompt_input.text().strip()
        if not text:
            return
        self.prompt_input.clear()
        self.submit_prompt(text)

    def submit_prompt(self, text: str) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        try:
            session = self._ensure_session()
        except Exception as exc:
            self._append_line(f"<b>Error:</b> {exc}")
            return

        if self._collapsed:
            self.set_collapsed(False)
        self.upstream_badge.setVisible(False)
        prefix = f"[✦ {self._focus_node_id}] " if self._focus_node_id else ""
        self._append_line(f"<b>You:</b> {prefix}{text}")
        self._streaming_line_open = False
        self._cancel_token.reset()
        self.send_btn.setText("Stop")
        self.perceive_btn.setEnabled(False)

        worker = _AgentTurnWorker(
            session,
            text,
            focus_node_id=self._focus_node_id,
            auto_perceive=True,
            cancel_token=self._cancel_token,
            parent=self,
        )
        worker.event_emitted.connect(self._on_agent_event)
        worker.finished_turn.connect(self._on_worker_finished)
        self._worker = worker
        worker.start()

    def _append_line(self, html: str) -> None:
        self._streaming_line_open = False
        self.transcript.append(html)

    def _append_text_delta(self, delta: str) -> None:
        cursor = self.transcript.textCursor()
        cursor.movePosition(QTextCursor.End)
        if not self._streaming_line_open:
            cursor.insertHtml("<br><b>Copilot:</b> ")
            self._streaming_line_open = True
        cursor.insertText(delta)
        self.transcript.setTextCursor(cursor)
        self.transcript.ensureCursorVisible()

    def _on_agent_event(self, ev: AgentEvent) -> None:
        if ev.kind == "status":
            self.status_label.setText(ev.text)
        elif ev.kind == "text_delta":
            self._append_text_delta(ev.text)
        elif ev.kind == "tool_call":
            self._append_line(f"<span style='color:#94a3b8;'>⚙ {ev.tool_name}({ev.tool_args})</span>")
        elif ev.kind == "vision_attached" and ev.attachments:
            att = ev.attachments[-1]
            pix = QPixmap()
            if pix.loadFromData(base64.b64decode(att.data_b64), "PNG"):
                scaled = pix.scaled(
                    max(160, self.width() - 28),
                    self.tokens.px(108),
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation,
                )
                self.preview_label.setPixmap(scaled)
                self.preview_label.setToolTip(att.caption)
                self.preview_label.setVisible(True)
        elif ev.kind == "workflow_mutated":
            if ev.upstream_fix_nodes:
                self.upstream_badge.setText(f"[Upstream Fix: {', '.join(ev.upstream_fix_nodes)}]")
                self.upstream_badge.setVisible(True)
                self._append_line(
                    f"<span style='color:#4caf50;'>✔ [Upstream Fix] Edited {', '.join(ev.upstream_fix_nodes)}</span>"
                )
            else:
                self._append_line(f"<span style='color:#38bdf8;'>✔ Updated {', '.join(ev.edited_nodes)}</span>")
        elif ev.kind == "confirm_required":
            self._append_line(f"<span style='color:#f59e0b;'>⚠ {ev.text}</span>")
        elif ev.kind == "error":
            self.status_label.setText("Error")
            self._append_line(f"<span style='color:#ef4444;'>✖ {ev.text}</span>")
        elif ev.kind == "done":
            self.status_label.setText("Ready")

    def _on_worker_finished(self) -> None:
        self.send_btn.setText("Send")
        self.perceive_btn.setEnabled(True)
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None

    def dispose(self) -> None:
        self._cancel_token.cancel()
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(2000)
            self._worker = None
