from __future__ import annotations

from typing import Any

from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QTabWidget,
    QTextBrowser,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ui.theme import ACCENT
from ui.localization import current_language, translate_text
from .foundation import _fa_icon

# Retries used while the rebuilt tool cards settle their scroll range.
_MAX_SCROLL_RESTORE_ATTEMPTS = 4


class OverviewPanelWidget(QWidget):
    def __init__(self) -> None:
        super().__init__()
        frame = QFrame()
        frame.setObjectName("SidebarCard")
        form = QFormLayout(frame)
        form.setContentsMargins(12, 12, 12, 12)
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(6)
        self._labels: dict[str, QLabel] = {}
        for key in (
            "Provider",
            "Model",
            "Backend",
            "Tools",
            "Session",
            "Thread",
            "Approvals",
            "MCP On",
            "MCP Off",
            "MCP Error",
            "Status",
            "Config",
        ):
            label = QLabel("—")
            label.setObjectName("InspectorValueText")
            label.setWordWrap(True)
            label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self._labels[key] = label
            field_label = QLabel(key)
            field_label.setObjectName("InspectorFieldText")
            form.addRow(field_label, label)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(frame)
        layout.addStretch(1)

    def set_snapshot(self, snapshot: dict[str, Any]) -> None:
        mcp_groups = snapshot.get("mcp_groups") or {}
        if not mcp_groups and snapshot.get("mcp_text"):
            # Older payloads carry a flat MCP list; keep it under "MCP On".
            mcp_groups = {"on": list(snapshot.get("mcp_servers") or []), "off": [], "error": []}
        mcp_value = {
            "on": ", ".join(mcp_groups.get("on") or []) or "none",
            "off": ", ".join(mcp_groups.get("off") or []) or "—",
            "error": ", ".join(mcp_groups.get("error") or []) or "—",
        }
        mapping = {
            "Provider": snapshot.get("provider", "—"),
            "Model": snapshot.get("model", "—"),
            "Backend": snapshot.get("backend", "—"),
            "Tools": str(snapshot.get("tools_count", "—")),
            "Session": snapshot.get("session_short", "—"),
            "Thread": snapshot.get("thread_short", "—"),
            "Approvals": snapshot.get("approvals", "—"),
            "MCP On": mcp_value.get("on", "none"),
            "MCP Off": mcp_value.get("off", "—"),
            "MCP Error": mcp_value.get("error", "—"),
            "Status": snapshot.get("status", "—"),
            "Config": snapshot.get("config_mode", "—"),
        }
        for key, value in mapping.items():
            self._labels[key].setText(str(value))


class ToolsPanelWidget(QWidget):
    availability_changed = Signal(str, str, bool)

    def __init__(self) -> None:
        super().__init__()
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self._container = QWidget()
        self._container.setObjectName("ToolsContainer")
        self._inner = QVBoxLayout(self._container)
        self._inner.setContentsMargins(6, 6, 6, 6)
        self._inner.setSpacing(6)
        self._inner.addStretch(1)
        self._pending_servers: dict[str, bool] = {}
        self._pending_tools: dict[str, bool] = {}
        self._pending_scroll_value: int | None = None
        self._scroll_restore_attempts = 0
        self._scroll_restore_timer = QTimer(self)
        self._scroll_restore_timer.setSingleShot(True)
        self._scroll_restore_timer.setInterval(0)
        self._scroll_restore_timer.timeout.connect(self._apply_pending_scroll_position)
        # The rebuilt content recomputes the scroll range asynchronously; re-apply the
        # pending offset the moment Qt reports a new range so restoration does not race
        # the fallback timer (which may exhaust its retries before the layout settles).
        self.scroll.verticalScrollBar().rangeChanged.connect(self._on_scroll_range_changed)

        self.scroll.setWidget(self._container)
        root.addWidget(self.scroll)

    def set_tools(self, tools: list[dict[str, Any]]) -> None:
        self._reconcile_pending_tools(tools)
        # Destroying the card that holds the focus makes Qt hand the focus to another
        # widget and scroll it into view, so the offset has to be read before the
        # rebuild and the focus parked on the scroll area.
        previous_scroll_value = self._pending_scroll_value
        if previous_scroll_value is None:
            previous_scroll_value = self.scroll.verticalScrollBar().value()
        focus_anchor = self._park_focus_for_rebuild()

        while self._inner.count() > 1:
            item = self._inner.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()


        grouped: dict[str, list[dict[str, str]]] = {"Read-only": [], "Protected": [], "MCP": []}
        for row in tools:
            grouped.setdefault(row["group"], []).append(row)

        insert_pos = 0
        for group_name in ("Read-only", "Protected", "MCP"):
            items = grouped.get(group_name, [])
            if not items:
                continue

            header = QLabel(group_name.upper())
            header.setObjectName("ToolGroupHeader")
            header.setProperty("toolGroup", group_name.lower().replace("-", "_"))
            header.style().unpolish(header)
            header.style().polish(header)
            self._inner.insertWidget(insert_pos, header)
            insert_pos += 1

            for row in items:
                card = QFrame()
                card.setObjectName("ToolCard")
                card_layout = QVBoxLayout(card)
                card_layout.setContentsMargins(10, 5, 10, 5)
                card_layout.setSpacing(4)

                top_row = QHBoxLayout()
                top_row.setSpacing(6)

                name_button = QToolButton()
                name_button.setObjectName("ToolCardTitle")
                name_button.setText(row["name"])
                name_button.setCheckable(True)
                name_button.setChecked(False)
                name_button.setArrowType(Qt.RightArrow)
                name_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
                name_button.setAccessibleName(f"{row['name']} details")
                name_button.setToolTip(f"Show details for {row['name']}")
                top_row.addWidget(name_button)

                top_row.addStretch(1)

                if row.get("kind") in {"server", "tool"}:
                    toggle = QCheckBox()
                    toggle.setObjectName("ToolAvailabilitySwitch")
                    toggle.setFixedSize(34, 20)
                    toggle.setChecked(bool(row.get("enabled", True)))
                    toggle.setAccessibleName(f"{row['name']} enabled")
                    if row.get("kind") == "server":
                        name = str(row["name"])
                        pending = self._pending_servers.get(name)
                        toggle.setToolTip(f"Enable or disable MCP server {name}")
                        if pending is not None:
                            with QSignalBlocker(toggle):
                                toggle.setChecked(pending)
                            toggle.setEnabled(False)
                        toggle.toggled.connect(
                            lambda checked, switch=toggle, server_name=name:
                            self._request_server_change(switch, server_name, checked)
                        )
                    else:
                        name = str(row["name"])
                        pending = self._pending_tools.get(name)
                        toggle.setToolTip(f"Enable or disable tool {name}")
                        if pending is not None:
                            with QSignalBlocker(toggle):
                                toggle.setChecked(pending)
                            toggle.setEnabled(False)
                        toggle.toggled.connect(
                            lambda checked, switch=toggle, tool_name=name:
                            self._request_tool_change(switch, tool_name, checked)
                        )
                    top_row.addWidget(toggle, 0, Qt.AlignRight | Qt.AlignVCenter)

                card_layout.addLayout(top_row)

                row_name = str(row["name"])
                if (
                    row.get("kind") == "server" and row_name in self._pending_servers
                    or row.get("kind") == "tool" and row_name in self._pending_tools
                ):
                    self._ensure_pending_label(top_row)

                details = QWidget()
                details.setObjectName("ToolCardDetails")
                details_layout = QVBoxLayout(details)
                details_layout.setContentsMargins(0, 0, 0, 0)
                details_layout.setSpacing(4)

                desc = row.get("description", "")
                if desc:
                    desc_label = QLabel(desc)
                    desc_label.setWordWrap(True)
                    desc_label.setObjectName("ToolCardDescription")
                    details_layout.addWidget(desc_label)

                for child in row.get("tools", []):
                    child_label = QLabel(f"  • {child.get('name', '')}\n    {child.get('description', '')}")
                    child_label.setWordWrap(True)
                    child_label.setObjectName("MCPToolCardItem")
                    child_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
                    details_layout.addWidget(child_label)

                details.setVisible(False)
                name_button.toggled.connect(
                    lambda expanded, button=name_button, panel=details:
                    self._set_details_expanded(button, panel, expanded)
                )
                card_layout.addWidget(details)


                self._inner.insertWidget(insert_pos, card)
                insert_pos += 1

            sep = QFrame()
            sep.setFixedHeight(1)
            sep.setObjectName("ToolGroupSeparator")
            self._inner.insertWidget(insert_pos, sep)
            insert_pos += 1

        self._restore_scroll_position(previous_scroll_value)
        self._restore_focus_after_rebuild(focus_anchor)

    def _park_focus_for_rebuild(self) -> tuple[str, str] | None:
        """Move focus to the scroll area and report which card control had it."""
        focus = QApplication.focusWidget()
        if focus is None or not self._container.isAncestorOf(focus):
            return None
        anchor: tuple[str, str] | None = None
        for card in self.findChildren(QFrame, "ToolCard"):
            if not card.isAncestorOf(focus):
                continue
            title = card.findChild(QToolButton, "ToolCardTitle")
            if title is not None:
                role = "switch" if focus.objectName() == "ToolAvailabilitySwitch" else "title"
                anchor = (title.text(), role)
            break
        self.scroll.setFocus(Qt.OtherFocusReason)
        return anchor

    def _restore_focus_after_rebuild(self, anchor: tuple[str, str] | None) -> None:
        if anchor is None:
            return
        name, role = anchor
        for card in self.findChildren(QFrame, "ToolCard"):
            title = card.findChild(QToolButton, "ToolCardTitle")
            if title is None or title.text() != name:
                continue
            target: QWidget | None = None
            if role == "switch":
                switch = card.findChild(QCheckBox, "ToolAvailabilitySwitch")
                if switch is not None and switch.isEnabled():
                    target = switch
            (target or title).setFocus(Qt.OtherFocusReason)
            return

    def _restore_scroll_position(self, value: int) -> None:
        """Re-apply a scroll offset once Qt has recomputed the rebuilt content.

        The range is stale right after the rebuild, so the offset is re-applied while
        the range settles instead of clamping it against an outdated maximum.

        A single reusable timer drives the retries. If several rebuilds land in the
        same event-loop turn, restarting the timer collapses them into one restore
        chain, so the full attempt budget is preserved instead of being split across
        overlapping chains sharing one counter.
        """
        self._pending_scroll_value = value
        self._scroll_restore_attempts = 0
        self._scroll_restore_timer.start()

    def _apply_pending_scroll_position(self) -> None:
        value = self._pending_scroll_value
        if value is None:
            return
        scrollbar = self.scroll.verticalScrollBar()
        scrollbar.setValue(min(value, scrollbar.maximum()))
        self._scroll_restore_attempts += 1
        settled = scrollbar.maximum() >= value
        if not settled and self._scroll_restore_attempts < _MAX_SCROLL_RESTORE_ATTEMPTS:
            self._scroll_restore_timer.start()
            return
        if settled:
            self._pending_scroll_value = None

    def _on_scroll_range_changed(self, _minimum: int, maximum: int) -> None:
        """Re-apply the pending offset once the rebuilt content settles a usable range.

        ``rangeChanged`` fires both for the transient collapsed range during a rebuild
        (max 0) and again when Qt finishes recomputing the extent. Acting only once the
        range can actually hold the target avoids slamming the offset to 0 on the
        intermediate signal, while still restoring deterministically the moment the
        real range appears — even if the fallback timer already gave up under load.
        """
        value = self._pending_scroll_value
        if value is None or maximum < value:
            return
        self.scroll.verticalScrollBar().setValue(value)
        self._pending_scroll_value = None

    @staticmethod
    def _set_details_expanded(button: QToolButton, details: QWidget, expanded: bool) -> None:
        details.setVisible(expanded)
        button.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        button.setToolTip(
            f"{'Hide' if expanded else 'Show'} details for {button.text()}"
        )

    def _request_server_change(self, toggle: QCheckBox, name: str, enabled: bool) -> None:
        previous_enabled = not enabled
        self._pending_servers[name] = previous_enabled
        with QSignalBlocker(toggle):
            toggle.setChecked(previous_enabled)
        toggle.setEnabled(False)
        self.set_tools_pending_labels()
        self.availability_changed.emit("server", name, enabled)

    def _request_tool_change(self, toggle: QCheckBox, name: str, enabled: bool) -> None:
        previous_enabled = not enabled
        self._pending_tools[name] = previous_enabled
        with QSignalBlocker(toggle):
            toggle.setChecked(previous_enabled)
        toggle.setEnabled(False)
        self.set_tools_pending_labels()
        self.availability_changed.emit("tool", name, enabled)

    def _reconcile_pending_tools(self, tools: list[dict[str, Any]]) -> None:
        for row in tools:
            name = str(row.get("name") or "")
            enabled = bool(row.get("enabled", True))
            if row.get("kind") == "server":
                pending = self._pending_servers.get(name)
                if pending is not None and enabled != pending:
                    self._pending_servers.pop(name, None)
            elif row.get("kind") == "tool":
                pending = self._pending_tools.get(name)
                if pending is not None and enabled != pending:
                    self._pending_tools.pop(name, None)

    @staticmethod
    def _card_top_row(card: QFrame) -> QHBoxLayout | None:
        """Return the card's title row so pending labels stay on that line.

        Inserting the label into the card's vertical layout adds a row, which changes
        the card height and shifts every card below it while the runtime reinitializes.
        """
        layout = card.layout()
        if layout is None:
            return None
        for index in range(layout.count()):
            row = layout.itemAt(index).layout()
            if isinstance(row, QHBoxLayout):
                return row
        return None

    @staticmethod
    def _pending_label_in_row(top_row: QHBoxLayout) -> QLabel | None:
        for index in range(top_row.count()):
            widget = top_row.itemAt(index).widget()
            if isinstance(widget, QLabel) and widget.objectName() == "MCPServerLoadingLabel":
                return widget
        return None

    def _ensure_pending_label(self, top_row: QHBoxLayout) -> QLabel:
        label = self._pending_label_in_row(top_row)
        if label is None:
            label = QLabel(translate_text("Applying…", current_language()))
            label.setObjectName("MCPServerLoadingLabel")
            # Index 1 keeps the label right after the title, ahead of the stretch that
            # right-aligns the availability switch.
            top_row.insertWidget(1, label)
        language = current_language()
        label.setText(translate_text("Applying…", language))
        label.setToolTip(translate_text("Waiting for the tool runtime to finish reinitializing.", language))
        return label

    def set_tools_pending_labels(self) -> None:
        pending_names = set(self._pending_servers) | set(self._pending_tools)
        for card in self.findChildren(QFrame, "ToolCard"):
            title = card.findChild(QToolButton, "ToolCardTitle")
            if title is None or title.text() not in pending_names:
                continue
            top_row = self._card_top_row(card)
            if top_row is None:
                continue
            self._ensure_pending_label(top_row)

    def clear_server_pending(self) -> None:
        self._pending_servers.clear()
        self._pending_tools.clear()

    def fail_server_pending(self, message: str, *, server_name: str | None = None) -> None:
        pending_items = [
            ("server", name, previous_enabled)
            for name, previous_enabled in self._pending_servers.items()
            if server_name is None or name == server_name
        ]
        if server_name is None:
            pending_items.extend(
                ("tool", name, previous_enabled)
                for name, previous_enabled in self._pending_tools.items()
            )
        for kind, name, previous_enabled in pending_items:
            for toggle in self.findChildren(QCheckBox, "ToolAvailabilitySwitch"):
                if toggle.accessibleName() != f"{name} enabled":
                    continue
                with QSignalBlocker(toggle):
                    toggle.setChecked(previous_enabled)
                toggle.setEnabled(True)
                label = "MCP server" if kind == "server" else "Tool"
                toggle.setToolTip(f"{label} change failed: {message}")
            for label in self.findChildren(QLabel, "MCPServerLoadingLabel"):
                parent = label.parentWidget()
                title = parent.findChild(QToolButton, "ToolCardTitle") if parent is not None else None
                if title is not None and title.text() == name:
                    label.setText(translate_text("Failed to apply", current_language()))
                    label.setToolTip(message)
        if server_name is None:
            self.clear_server_pending()
        else:
            self._pending_servers.pop(server_name, None)


class InspectorPanelWidget(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("InspectorPanel")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(6)

        title = QLabel("Inspector")
        title.setObjectName("InspectorSectionTitle")
        header_row.addWidget(title)
        header_row.addStretch(1)

        hint = QLabel("Run details, tools, and help")
        hint.setObjectName("InspectorMetaText")
        header_row.addWidget(hint, 0, Qt.AlignRight)
        layout.addLayout(header_row)

        self.tabs = QTabWidget()
        self.tabs.setAccessibleName("Inspector tabs")
        self.tabs.setAccessibleDescription("Switch between run details, tools, and help")
        self.overview_panel = OverviewPanelWidget()
        self.overview_panel.setAccessibleName("Run details")
        self.tools_panel = ToolsPanelWidget()
        self.tools_panel.setAccessibleName("Tools panel")

        help_widget = QWidget()
        help_layout = QVBoxLayout(help_widget)
        help_layout.setContentsMargins(0, 0, 0, 0)
        help_layout.setSpacing(0)
        self.help_text = QTextBrowser()
        self.help_text.setObjectName("InspectorHelpText")
        self.help_text.setOpenLinks(False)
        self.help_text.setOpenExternalLinks(False)
        self.help_text.setReadOnly(True)
        self.help_text.setAccessibleName("Help content")
        help_layout.addWidget(self.help_text)

        self.tabs.addTab(self.overview_panel, _fa_icon("fa5s.play-circle", color=ACCENT, size=14), "Run")
        self.tabs.addTab(self.tools_panel, _fa_icon("fa5s.tools", color=ACCENT, size=14), "Tools")
        self.tabs.addTab(help_widget, _fa_icon("fa5s.question-circle", color=ACCENT, size=14), "Help")
        layout.addWidget(self.tabs, 1)


class InfoPopupDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("InfoPopup")
        self.setWindowFlags(Qt.Popup | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_DeleteOnClose, False)
        self.resize(470, 520)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        inspector = InspectorPanelWidget()
        self.tabs = inspector.tabs
        self.overview_panel = inspector.overview_panel
        self.tools_panel = inspector.tools_panel
        self.help_text = inspector.help_text
        layout.addWidget(inspector)
