from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea,
    QVBoxLayout, QWidget,
)

from tools.skills import get_skills_index, skills_tool_enabled
from ui.theme import TEXT_MUTED
from .foundation import _fa_icon


class SkillsSettingsPage(QWidget):
    def __init__(self, disabled_skills: set[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("SkillsSettingsPage")
        self.setAccessibleName("Skills settings")
        self.disabled_skills = set(disabled_skills)
        self.switches: dict[str, QCheckBox] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(10)
        header = QHBoxLayout()
        title = QLabel("Available skills")
        title.setObjectName("ModelSettingsSectionTitle")
        header.addWidget(title)
        header.addStretch(1)
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.setObjectName("ModelSettingsInlineButton")
        self.refresh_button.setIcon(_fa_icon("fa5s.sync-alt", color=TEXT_MUTED, size=12))
        self.refresh_button.setAccessibleName("Refresh skills")
        self.refresh_button.setToolTip("Rescan the skills folder without restarting the agent")
        self.refresh_button.clicked.connect(self.refresh)
        header.addWidget(self.refresh_button)
        layout.addLayout(header)

        description = QLabel(
            "Enable or disable individual skills, then press Save to apply. "
            "After copying a new skill folder containing SKILL.md, press Refresh."
        )
        description.setObjectName("ModelSettingsMeta")
        description.setWordWrap(True)
        layout.addWidget(description)
        self.directory_label = QLabel()
        self.directory_label.setObjectName("ModelSettingsMeta")
        self.directory_label.setWordWrap(True)
        self.directory_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.directory_label)

        self.scroll = QScrollArea()
        self.scroll.setObjectName("ModelSettingsScrollArea")
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        layout.addWidget(self.scroll, 1)

        self.status_label = QLabel()
        self.status_label.setObjectName("ModelSettingsMeta")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        self.refresh()

    def refresh(self) -> None:
        index = get_skills_index()
        self.directory_label.setText(f"Folder: {index.skills_dir}")
        try:
            index.reload()
        except (OSError, ValueError) as exc:
            self.status_label.setText(f"Could not refresh skills: {exc}")
            return

        scroll_value = self.scroll.verticalScrollBar().value()
        content = QWidget()
        rows = QVBoxLayout(content)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(8)
        self.switches = {}
        for name in index.names():
            meta = index.get(name)
            if meta is None:
                continue
            card = QFrame()
            card.setObjectName("ModelSettingsFormCard")
            row = QHBoxLayout(card)
            row.setContentsMargins(12, 10, 12, 10)
            copy = QVBoxLayout()
            title = QLabel(name)
            title.setTextFormat(Qt.PlainText)
            title.setObjectName("SkillsSettingsSkillTitle")
            title.setWordWrap(True)
            copy.addWidget(title)
            description = QLabel(meta.description)
            description.setTextFormat(Qt.PlainText)
            description.setObjectName("ModelSettingsMeta")
            description.setWordWrap(True)
            copy.addWidget(description)
            row.addLayout(copy, 1)
            switch = QCheckBox()
            switch.setObjectName("ToolAvailabilitySwitch")
            switch.setFixedSize(34, 20)
            switch.setCursor(Qt.PointingHandCursor)
            switch.setAccessibleName(f"{name} enabled")
            switch.setToolTip(f"Enable or disable skill {name}")
            switch.setChecked(name not in self.disabled_skills)
            switch.toggled.connect(
                lambda checked, skill_name=name: self._toggle_skill(skill_name, checked)
            )
            self.switches[name] = switch
            row.addWidget(switch, 0, Qt.AlignRight | Qt.AlignVCenter)
            rows.addWidget(card)
        if not self.switches:
            empty = QLabel("No skills found. Add skills/<folder>/SKILL.md and press Refresh.")
            empty.setObjectName("ModelSettingsMeta")
            empty.setWordWrap(True)
            rows.addWidget(empty)
        rows.addStretch(1)
        self.scroll.setWidget(content)
        self.scroll.verticalScrollBar().setValue(scroll_value)
        self._update_status()

    def _toggle_skill(self, name: str, checked: bool) -> None:
        if checked:
            self.disabled_skills.discard(name)
        else:
            self.disabled_skills.add(name)
        self._update_status()
        self.status_label.setText(self.status_label.text() + " Press Save to apply.")

    def _update_status(self) -> None:
        enabled = sum(switch.isChecked() for switch in self.switches.values())
        status = f"{len(self.switches)} skills found; {enabled} enabled."
        if not skills_tool_enabled():
            status += " The read_skills tool is disabled in Tools."
        self.status_label.setText(status)
