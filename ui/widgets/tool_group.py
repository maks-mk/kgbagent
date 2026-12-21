from __future__ import annotations

from collections import Counter
from typing import Any

from PySide6.QtCore import QAbstractAnimation, QEasingCurve, QPropertyAnimation, QSize, Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from core.text_utils import read_file_request_paths
from .attachments import ImageAttachmentStripWidget
from .foundation import ElidingHeaderButton, TRANSCRIPT_CONTENT_MARGIN, _fa_icon
from .tools import ToolCardWidget
from ui.localization import current_language, translate_text
from ui.theme import TEXT_ERROR, TEXT_SUCCESS, TEXT_MUTED


class ToolGroupWidget(QFrame):
    # Once this many consecutive finished tool cards pile up in the live area
    # (and at least one newer card still trails them), the oldest chunk is
    # folded into a nested, collapsed sub-group so a long no-comment run does
    # not render as a flat wall of rows.
    SUBGROUP_FOLD_SIZE = 6

    def __init__(self, parent: QWidget | None = None, *, is_subgroup: bool = False) -> None:
        super().__init__(parent)
        self.setObjectName("ToolGroupFrame")
        self.setFrameShape(QFrame.NoFrame)
        self._is_subgroup = bool(is_subgroup)
        if self._is_subgroup:
            # Marker for optional QSS targeting; visual hierarchy otherwise
            # comes from the parent container's left indentation.
            self.setProperty("subgroup", True)
        self._tools: list[ToolCardWidget] = []
        # ``_tools`` stays the full, chronological list (drives the header and
        # completion state). ``_loose_cards`` are the cards still rendered
        # directly in ``inner``; ``_subgroups`` are folded chunks pinned ahead
        # of them.
        self._loose_cards: list[ToolCardWidget] = []
        self._subgroups: list["ToolGroupWidget"] = []
        self.image_gallery: ImageAttachmentStripWidget | None = None
        self._collapsed = False
        self._completed = False
        self._completion_announced = False
        self._animation_target_expanded = True

        layout = QVBoxLayout(self)
        content_margin = 0 if self._is_subgroup else TRANSCRIPT_CONTENT_MARGIN
        layout.setContentsMargins(content_margin, 1, content_margin, 2)
        layout.setSpacing(2)

        self.header_row = QWidget(self)
        self.header_row.setObjectName("ToolGroupHeaderRow")
        header_layout = QHBoxLayout(self.header_row)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(6)

        self.header_btn = ElidingHeaderButton("", self.header_row)
        self.header_btn.setObjectName("ToolGroupHeaderButton")
        self.header_btn.setCheckable(True)
        self.header_btn.setFlat(True)
        self.header_btn.setChecked(True)
        self.header_btn.setCursor(Qt.PointingHandCursor)
        self.header_btn.setIconSize(QSize(9, 9))
        self.header_btn.setAccessibleName("Tool results group")
        self.header_btn.setAccessibleDescription("Expand or collapse the tool results for this turn")
        self.header_btn.clicked.connect(self._toggle)
        header_layout.addWidget(self.header_btn, 0)

        self.error_icon_label = QLabel(self.header_row)
        self.error_icon_label.setObjectName("MetaText")
        self.error_icon_label.setPixmap(_fa_icon("fa5s.times-circle", color=TEXT_ERROR, size=9).pixmap(9, 9))
        self.error_icon_label.setVisible(False)
        header_layout.addWidget(self.error_icon_label, 0, Qt.AlignVCenter)

        self.error_count_label = QLabel("", self.header_row)
        self.error_count_label.setObjectName("MetaText")
        self.error_count_label.setProperty("severity", "error")
        self.error_count_label.setVisible(False)
        header_layout.addWidget(self.error_count_label, 0, Qt.AlignVCenter)

        self.expand_button = QPushButton(self.header_row)
        self.expand_button.setObjectName("ToolCallButton")
        self.expand_button.setFlat(True)
        self.expand_button.setFixedSize(16, 18)
        self.expand_button.setIconSize(QSize(8, 8))
        self.expand_button.setCursor(Qt.PointingHandCursor)
        self.expand_button.setAccessibleName("Expand or collapse tool results")
        self.expand_button.clicked.connect(self.header_btn.click)
        header_layout.insertWidget(1, self.expand_button, 0, Qt.AlignVCenter)
        header_layout.addStretch(1)

        layout.addWidget(self.header_row)

        self.container = QWidget(self)
        self.container.setObjectName("ToolGroupContainer")
        body = QHBoxLayout(self.container)
        body.setContentsMargins(5, 1, 0, 0)
        body.setSpacing(18)
        guide = QFrame(self.container)
        guide.setObjectName("ToolGroupGuide")
        guide.setFixedWidth(1)
        body.addWidget(guide)

        self.inner = QVBoxLayout()
        self.inner.setContentsMargins(0, 0, 0, 0)
        self.inner.setSpacing(4)
        body.addLayout(self.inner, 1)
        layout.addWidget(self.container)

        self._container_animation = QPropertyAnimation(self.container, b"maximumHeight", self)
        self._container_animation.setDuration(180)
        self._container_animation.setEasingCurve(QEasingCurve.OutCubic)
        self._container_animation.finished.connect(self._finish_container_animation)

        self._sync_header()

    @staticmethod
    def _pluralize(value: int, singular: str, plural: str) -> str:
        return singular if abs(int(value)) == 1 else plural

    @staticmethod
    def _card_target_count(card: ToolCardWidget) -> int:
        """Count files/images rather than calls or repeated ranges of one file."""
        args = card.payload.get("args")
        if str(card.payload.get("name", "")).strip() in {"read_file", "Read"} and isinstance(args, dict):
            paths = read_file_request_paths(args.get("requests"), args.get("skill"))
            if paths:
                return len(paths)
        paths = args.get("paths") if isinstance(args, dict) else None
        if not paths and isinstance(args, dict) and card.payload.get("name") == "read_images":
            paths = next((args[key] for key in ("path", "file_path", "filepath", "files", "images") if args.get(key)), None)
        if isinstance(paths, (list, tuple)):
            return max(1, sum(1 for item in paths if str(item).strip()))
        return 1

    @staticmethod
    def _is_image_read(payload: dict[str, Any]) -> bool:
        return payload.get("name") == "read_images" and payload.get("source_kind") != "mcp"

    def accepts_tool(self, payload: dict[str, Any]) -> bool:
        return not self._tools or self._is_image_read(self._tools[0].payload) == self._is_image_read(payload)

    @staticmethod
    def _tool_role(card: ToolCardWidget) -> str:
        name = str(card.payload.get("name", "") or "").strip()
        if name in {"write_file", "Write"}:
            return "write"
        if name in {"edit_file", "SearchReplace"}:
            return "edit"
        if name in {"read_file", "Read"}:
            return "read"
        if name == "read_images":
            return "read_images"
        if name in {"execute", "RunCommand", "cli_exec"}:
            return "command"
        if name in {"grep", "Grep", "glob", "Glob"}:
            return "search"
        if name == "batch_web_search":
            return "network"
        if name in {"fetch_url", "WebFetch", "fetch_content"}:
            return "fetch"
        if name == "crawl_site":
            return "crawl"
        if name == "download_file":
            return "download"
        if name in {"ls", "LS", "list_directory"}:
            return "list"
        if name in {"safe_delete_file", "safe_delete_directory"}:
            return "delete"
        if name == "request_user_input":
            return "input"
        if name == "read_skills":
            return "skills"
        return "tool"

    def _group_role(self) -> str:
        roles = Counter(self._tool_role(tool) for tool in self._tools)
        if not roles:
            return "tool"
        if len(roles) == 1:
            return next(iter(roles))
        if roles.get("write", 0) + roles.get("edit", 0) == len(self._tools):
            return "edit"
        if roles.get("command", 0) == len(self._tools):
            return "command"
        return "tool"

    def _header_text(self, *, completed: bool) -> str:
        total = len(self._tools)
        if total <= 0:
            return "Running"
        role = self._group_role()
        role_titles = {
            "write": ("Writing", "Wrote", "file", "files"),
            "edit": ("Editing", "Edited", "file", "files"),
            "read": ("Reading", "Read", "file", "files"),
            "read_images": ("Reading", "Read", "image", "images"),
            "command": ("Running", "Ran", "command", "commands"),
        }
        titles = role_titles.get(role)
        if titles:
            action_title, completed_title, singular, plural = titles
            title = completed_title if completed else action_title
            counted = sum(
                len(tool.payload["images"]) if completed and role == "read_images" and tool.payload.get("images")
                else self._card_target_count(tool)
                for tool in self._tools
            )
            noun = self._pluralize(counted, singular, plural)
            language = current_language()
            return f"{translate_text(title, language)} {counted} {translate_text(noun, language)}"
        action_titles = {
            "search": "Searching",
            "network": "Searching",
            "fetch": "Fetching",
            "crawl": "Crawling",
            "download": "Downloading",
            "list": "Listing",
            "delete": "Deleting",
            "input": "Requesting input",
            "skills": "Reading skills",
        }
        completed_titles = {
            "search": "Searched",
            "network": "Searched",
            "fetch": "Fetched",
            "crawl": "Crawled",
            "download": "Downloaded",
            "list": "Listed",
            "delete": "Deleted",
            "input": "Requested input",
            "skills": "Read skills",
        }
        title = (completed_titles if completed else action_titles).get(role)
        if title:
            return translate_text(title, current_language())
        noun = self._pluralize(total, "tool", "tools")
        language = current_language()
        status = "Completed" if completed else "Running"
        return f"{translate_text(status, language)} {total} {translate_text(noun, language)}"

    def _error_header_text(self, errors: int) -> str:
        total = len(self._tools)
        role = self._group_role()
        if total == 1:
            title = {
                "write": "Writing failed",
                "edit": "Editing failed",
                "read": "Reading failed",
                "read_images": "Reading images failed",
                "command": "Running failed",
                "search": "Searching failed",
                "network": "Searching failed",
                "fetch": "Fetching failed",
                "crawl": "Crawling failed",
                "download": "Downloading failed",
                "list": "Listing failed",
                "delete": "Deleting failed",
                "input": "Requesting input failed",
                "skills": "Reading skills failed",
            }.get(role, "Tool failed")
            return translate_text(title, current_language())
        language = current_language()
        return (
            f"{translate_text('Completed', language)} {total} {translate_text('tools', language)} "
            f"{translate_text('with', language)} {errors} {translate_text('errors', language)}"
        )

    def _set_header_state(self, *, state: str) -> None:
        if self.header_btn.property("state") == state:
            return
        self.header_btn.setProperty("state", state)
        style = self.header_btn.style()
        if style is not None:
            style.unpolish(self.header_btn)
            style.polish(self.header_btn)

    def add_tool(self, card: ToolCardWidget) -> None:
        if card in self._tools:
            return
        self._tools.append(card)
        self._loose_cards.append(card)
        self.inner.addWidget(card)
        if self._completed:
            self._completed = False
            self._completion_announced = False
            self.expand()
        else:
            self._sync_header()
        self._maybe_fold()
        self._sync_image_gallery()

    def _maybe_fold(self) -> None:
        # Nested sub-groups never fold again; only the top-level group manages
        # the live/folded split.
        if self._is_subgroup:
            return
        while len(self._loose_cards) > self.SUBGROUP_FOLD_SIZE:
            finished_prefix: list[ToolCardWidget] = []
            for card in self._loose_cards:
                if self._tool_is_finished(card):
                    finished_prefix.append(card)
                else:
                    # Stop at the first still-running card so folding never
                    # reorders cards or hides an in-flight tool.
                    break
            if len(finished_prefix) < self.SUBGROUP_FOLD_SIZE:
                break
            self._fold_chunk(finished_prefix[: self.SUBGROUP_FOLD_SIZE])

    def _fold_chunk(self, chunk: list[ToolCardWidget]) -> None:
        subgroup = ToolGroupWidget(parent=self.container, is_subgroup=True)
        for card in chunk:
            self.inner.removeWidget(card)
            self._loose_cards.remove(card)
            subgroup.add_tool(card)
        subgroup.refresh_completion(auto_collapse=True)
        # Sub-groups stay pinned, in order, ahead of the remaining loose cards.
        self.inner.insertWidget(len(self._subgroups), subgroup)
        self._subgroups.append(subgroup)
        subgroup.show()

    @staticmethod
    def _tool_is_finished(card: ToolCardWidget) -> bool:
        return str(card.payload.get("phase", "running") or "running") == "finished"

    def refresh_completion(self, *, auto_collapse: bool = False) -> None:
        self._completed = bool(self._tools) and all(self._tool_is_finished(tool) for tool in self._tools)
        if not self._completed:
            self._completion_announced = False
        if self._completed and auto_collapse:
            self._completion_announced = True
            self._collapsed = True
            self._set_container_expanded(False)
            self.header_btn.setChecked(False)
        elif self._completed:
            self._completion_announced = True
        self._sync_header()
        # A card finishing (without a new one starting) can also push the live
        # area over the fold threshold, e.g. when every tool was announced up
        # front and they resolve one by one.
        self._maybe_fold()
        self._sync_image_gallery()

    def _sync_image_gallery(self) -> None:
        images = []
        for card in self._loose_cards:
            entries = card.payload.get("images")
            if not entries or not self._tool_is_finished(card):
                continue
            images.extend(entries)
            skipped_paths = any(line.startswith("Skipped ") for line in str(card.payload.get("content", "")).splitlines())
            # Keep the ordinary tool details accessible on errors and partial results.
            card.setVisible(
                bool(card.payload.get("is_error")) or skipped_paths or len(entries) < self._card_target_count(card)
            )
        if images and self.image_gallery is None:
            self.image_gallery = ImageAttachmentStripWidget(thumb_size=84, gallery=True, parent=self.container)
            self.inner.insertWidget(len(self._subgroups), self.image_gallery)
        if self.image_gallery is not None:
            self.image_gallery.set_attachments(images)

    def _set_container_expanded(self, expanded: bool, *, animated: bool = True) -> None:
        target_height = self.container.sizeHint().height()
        if target_height <= 0:
            self.container.setMaximumHeight(0 if not expanded else 16777215)
            self.container.setVisible(expanded)
            return

        animation = self._container_animation
        if animation.state() != QAbstractAnimation.Stopped:
            animation.stop()

        was_visible = self.container.isVisible()
        current_height = self.container.height()
        self._animation_target_expanded = expanded
        if not animated or not self.isVisible():
            self.container.setMaximumHeight(16777215 if expanded else 0)
            self.container.setVisible(expanded)
            return

        if expanded:
            self.container.setVisible(True)
            start_height = max(0, current_height) if was_visible else 0
            self.container.setMaximumHeight(start_height)
            end_height = target_height
        else:
            start_height = max(0, current_height)
            end_height = 0
            self.container.setMaximumHeight(start_height)

        animation.setStartValue(start_height)
        animation.setEndValue(end_height)
        animation.start()

    def _finish_container_animation(self) -> None:
        expanded = self._animation_target_expanded
        self.container.setMaximumHeight(16777215 if expanded else 0)
        self.container.setVisible(expanded)

    def collapse(self, *, automatic: bool = False) -> None:
        if automatic and any(tool.payload.get("images") for tool in self._tools):
            return
        self._completed = bool(self._tools) and all(self._tool_is_finished(tool) for tool in self._tools)
        if self._completed:
            self._completion_announced = True
        if self._collapsed:
            self._sync_header()
            return
        self._collapsed = True
        self._set_container_expanded(False)
        self.header_btn.setChecked(False)
        self._sync_header()

    def expand(self) -> None:
        self._collapsed = False
        self._set_container_expanded(True)
        self.header_btn.setChecked(True)
        self._sync_header()

    def _toggle(self, checked: bool = False) -> None:
        self._collapsed = not checked
        self._set_container_expanded(checked)
        if self._collapsed and self._completed:
            self._completion_announced = True
        self._sync_header()

    def _sync_header(self) -> None:
        expanded = not self._collapsed
        self.expand_button.setIcon(
            _fa_icon("fa5s.chevron-down" if expanded else "fa5s.chevron-right", color=TEXT_MUTED, size=8)
        )
        if self._completion_announced:
            total = len(self._tools)
            errors = sum(1 for tool in self._tools if tool.payload.get("is_error", False))
            self.error_icon_label.setVisible(errors > 0)
            self.error_count_label.setText(str(errors) if errors > 0 else "")
            self.error_count_label.setVisible(errors > 0)
            self._set_header_state(state="error" if errors > 0 else "complete")
            # Folded sub-groups get a distinct "stacked" icon so they never
            # mimic the top-level group's check-circle, but keep the green
            # success color so the icon still reads as "done" rather than
            # pending/running.
            if self._is_subgroup:
                done_icon = _fa_icon("fa5s.layer-group", color=TEXT_SUCCESS, size=9)
            elif self._group_role() == "read_images" and any(tool.payload.get("images") for tool in self._tools):
                done_icon = _fa_icon("fa5s.images", color=TEXT_MUTED, size=12)
            else:
                done_icon = _fa_icon("fa5s.check-circle", color=TEXT_SUCCESS, size=9)
            if errors > 0:
                self.header_btn.setIcon(done_icon)
                error_title = self._error_header_text(errors)
                self.header_btn.setText(error_title)
            else:
                self.header_btn.setIcon(done_icon)
                self.header_btn.setText(self._header_text(completed=True))
            return
        self.error_icon_label.setVisible(False)
        self.error_count_label.setVisible(False)
        self.error_count_label.clear()
        self._set_header_state(state="active")
        self.header_btn.setIcon(QIcon())
        self.header_btn.setText(self._header_text(completed=False))
