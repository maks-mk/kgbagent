from __future__ import annotations

import os
import time
from dataclasses import dataclass

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import QLabel, QStatusBar

from tools.skills import get_skills_index, skill_enabled

@dataclass(frozen=True)
class StatusBarBuildResult:
    status_bar: QStatusBar
    status_line_label: QLabel
    runtime_meta_label: QLabel


class StatusBarManager:
    def __init__(self, window) -> None:
        self.window = window
        self.realtime_timer = QTimer(window)
        self.realtime_timer.timeout.connect(window._update_realtime_elapsed)

    def build(self) -> StatusBarBuildResult:
        status_bar = QStatusBar(self.window)
        status_bar.setSizeGripEnabled(False)

        status_line_label = QLabel("Initializing runtime…")
        status_line_label.setObjectName("StatusBarState")
        status_line_label.setAccessibleName("Run status")
        status_bar.addWidget(status_line_label)

        runtime_meta_label = QLabel("")
        runtime_meta_label.setObjectName("StatusBarMeta")
        runtime_meta_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        runtime_meta_label.setMinimumWidth(1)
        status_bar.addPermanentWidget(runtime_meta_label)

        return StatusBarBuildResult(
            status_bar=status_bar,
            status_line_label=status_line_label,
            runtime_meta_label=runtime_meta_label,
        )

    def show_transient_status_message(self, label: str, timeout_ms: int = 1800) -> None:
        text = str(label or "").strip()
        if not text:
            return
        status_bar = self.window.statusBar()
        if status_bar is not None:
            status_bar.showMessage(text, max(0, int(timeout_ms)))

    def set_status_visual(self, label: str, *, busy: bool = False, success: bool = False, error: bool = False) -> None:
        status = self.window.status_line_label
        status.setText(label)
        state = "error" if error else "busy" if busy else "success" if success else "idle"
        if status.property("statusState") != state:
            status.setProperty("statusState", state)
            style = status.style()
            style.unpolish(status)
            style.polish(status)
        if error:
            self.window.statusBar().clearMessage()

    def update_env_info(self, snapshot: dict) -> None:
        cwd = os.getcwd()
        if len(cwd) > 56:
            cwd_display = cwd[:18] + "..." + cwd[-34:]
        else:
            cwd_display = cwd

        active_profile = self.window._active_model_profile()
        if active_profile is not None:
            model = str(active_profile.get("model") or snapshot.get("model", "unknown"))
            model_id = str(active_profile.get("id") or model).strip() or "Model"
            provider = str(active_profile.get("provider") or "").strip() or snapshot.get("provider", "")
            self.window.model_chip.setText(model_id)
            capability_text = "yes" if self.window._active_model_supports_images() else "no"
            self.window.model_chip.setToolTip(f"Provider: {provider}\nModel: {model}\nImage input: {capability_text}")
        else:
            model = snapshot.get("model", "unknown")
            self.window.model_chip.setText("No models")
            self.window.model_chip.setToolTip("No models configured")

        tools_count = snapshot.get("tools_count", 0)
        skills_count = sum(skill_enabled(name) for name in get_skills_index().names())
        # Show which provider transport is live right now (chat vs responses API) so a
        # silent switch in Settings is visible without opening the Inspector.
        api_mode = str(snapshot.get("llm_api_mode") or "chat").strip().lower() or "chat"
        provider = str(snapshot.get("provider") or "").strip() or "unknown"
        self.window.runtime_meta_label.setText(
            f"Workdir: {cwd_display}   |   Model: {model}   |   Tools: {tools_count}   |   Skills: {skills_count}   |   API: {api_mode}"
        )
        self.window.runtime_meta_label.setToolTip(
            f"Workdir: {cwd}\nModel: {model}\nTools: {tools_count}\nSkills: {skills_count}\n"
            f"Provider: {provider}\nLLM API mode: {api_mode}"
        )
