from __future__ import annotations

import re
from typing import Any

from core.text_replay import assistant_replay_remainder, common_prefix_length, normalized_replay_text, similar_prefix_boundary
from core.text_utils import format_elapsed_seconds

from PySide6.QtCore import QCoreApplication, QElapsedTimer, QEvent, QTimer, Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget

from .foundation import CollapsibleSection, TRANSCRIPT_MAX_WIDTH, _fa_icon
from .messages import AssistantMessageWidget, NoticeWidget, RunStatsWidget, StatusIndicatorWidget, UserMessageWidget
from .tool_group import ToolGroupWidget
from .tools import ToolCardWidget


def _split_run_stats(stats: str) -> tuple[str, str]:
    # Saved runs include elapsed time before the token counts.
    stats = " ".join(stats.splitlines()).strip()
    match = re.match(r"(?:\d+m\s+)?(?:\d+(?:\.\d+)?|<1)s(?=\s|$)", stats)
    if match is None:
        return "", stats
    return match.group(), stats[match.end():].lstrip()


class ConversationTurnWidget(QWidget):
    work_toggle_pressed = Signal(QWidget)

    def __init__(
        self,
        user_text: str,
        attachments: list[dict[str, Any]] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("ConversationTurn")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self._assistant_markdown = ""
        self._force_new_assistant_block = False
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(5)
        self._timeline: list[tuple[str, QWidget]] = []
        self.assistant_segments: list[AssistantMessageWidget] = []
        self.tool_cards: dict[str, ToolCardWidget] = {}
        self.tool_group: ToolGroupWidget | None = None
        self.status_widget: StatusIndicatorWidget | None = None
        self.work_section: CollapsibleSection | None = None
        self.finished = False
        self._append_block("user", UserMessageWidget(user_text, attachments=list(attachments or []), parent=self))

    @staticmethod
    def _common_prefix_length(first: str, second: str) -> int:
        return common_prefix_length(first, second)

    @staticmethod
    def _normalized_text(text: str) -> str:
        return normalized_replay_text(text)

    @classmethod
    def _markdown_boundary_after_visible_prefix(cls, visible: str, incoming: str) -> int | None:
        return similar_prefix_boundary(visible, incoming)

    @classmethod
    def _assistant_resume_text(cls, visible: str, incoming: str) -> str:
        remainder = assistant_replay_remainder(visible, incoming)
        return incoming if remainder is None else remainder

    def _append_block(self, kind: str, widget: QWidget) -> QWidget:
        if self.status_widget is not None and kind != "stats":
            self._layout.insertWidget(self._layout.indexOf(self.status_widget), widget)
        else:
            self._layout.addWidget(widget)
        self._timeline.append((kind, widget))
        return widget

    def set_status(self, label: str, *, meta: str = "", phase: str = "working") -> None:
        if self.status_widget is None:
            self.status_widget = StatusIndicatorWidget(label, parent=self)
            self._layout.addWidget(self.status_widget)
        self.status_widget.set_state(label, meta=meta, phase=phase)

    def clear_status(self) -> None:
        if self.status_widget is None:
            return
        self.status_widget.hide()
        self._layout.removeWidget(self.status_widget)
        self.status_widget.deleteLater()
        self.status_widget = None

    def has_status(self) -> bool:
        return self.status_widget is not None

    def _ensure_assistant_segment(self) -> AssistantMessageWidget:
        if self._timeline and self._timeline[-1][0] == "assistant" and not self._force_new_assistant_block:
            return self._timeline[-1][1]  # type: ignore[return-value]
        self._force_new_assistant_block = False
        segment = AssistantMessageWidget(parent=self)
        self.assistant_segments.append(segment)
        self._append_block("assistant", segment)
        return segment

    def _remove_trailing_empty_assistant_segment(self) -> bool:
        if not self._timeline or self._timeline[-1][0] != "assistant":
            return False
        widget = self._timeline[-1][1]
        if not isinstance(widget, AssistantMessageWidget) or AssistantMessageWidget.has_renderable_content(widget.markdown()):
            return False
        self._timeline.pop()
        self._layout.removeWidget(widget)
        if widget in self.assistant_segments:
            self.assistant_segments.remove(widget)
        widget.deleteLater()
        self._assistant_markdown = ""
        return True

    def set_assistant_markdown(self, markdown: str) -> None:
        if not AssistantMessageWidget.has_renderable_content(markdown):
            if self._remove_trailing_empty_assistant_segment():
                self._assistant_markdown = ""
            return
        if (
            markdown == self._assistant_markdown
            and self.assistant_segments
        ):
            return

        starts_new_assistant_block = not self._timeline or self._timeline[-1][0] != "assistant"
        resumes_after_tool_group = self.tool_group is not None and starts_new_assistant_block
        if resumes_after_tool_group and self._assistant_markdown:
            segment_text = self._assistant_resume_text(self._assistant_markdown, markdown)
            if not segment_text:
                self._assistant_markdown = markdown
                return
            self._collapse_recent_tool_groups()
            segment = self._ensure_assistant_segment()
            segment.set_content(segment_text)
            self._assistant_markdown = markdown
            return
        if resumes_after_tool_group:
            self._collapse_recent_tool_groups()

        segment = self._ensure_assistant_segment()

        if not self._assistant_markdown:
            segment.set_content(markdown)
        elif markdown.startswith(self._assistant_markdown):
            segment_text = markdown[len(self._assistant_markdown):]
            if segment_text:
                segment.set_content(segment.markdown() + segment_text)
        else:
            segment.set_content(markdown)

        self._assistant_markdown = markdown

    def begin_assistant_block(self) -> None:
        """Make the next streamed response a new timeline block."""
        self.set_assistant_streaming(False)
        self._assistant_markdown = ""
        self._force_new_assistant_block = True

    def set_assistant_streaming(self, active: bool) -> None:
        if not self.assistant_segments:
            return
        self.assistant_segments[-1].set_streaming(active)

    def add_notice(self, message: str, level: str = "info") -> None:
        self._append_block("notice", NoticeWidget(message, level=level, parent=self))

    def add_assistant_message(self, markdown: str) -> AssistantMessageWidget:
        if self.tool_group is not None and (not self._timeline or self._timeline[-1][0] != "assistant"):
            self._collapse_recent_tool_groups()
        segment = AssistantMessageWidget(parent=self)
        segment.set_content(markdown)
        self.assistant_segments.append(segment)
        self._append_block("assistant", segment)
        self._assistant_markdown = markdown
        return segment

    def _collapse_recent_tool_groups(self) -> None:
        for kind, widget in reversed(self._timeline):
            if kind == "assistant":
                break
            if isinstance(widget, ToolGroupWidget):
                widget.collapse(automatic=True)

    def start_tool(self, payload: dict[str, Any]) -> ToolCardWidget:
        self.set_assistant_streaming(False)
        self._remove_trailing_empty_assistant_segment()
        tool_id = payload.get("tool_id", "")
        card = self.tool_cards.get(tool_id)
        if card is None:
            if (
                self.tool_group is None or not self._timeline or self._timeline[-1][0] != "tool_group"
                or not self.tool_group.accepts_tool(payload)
            ):
                self.tool_group = ToolGroupWidget(parent=self)
                self._append_block("tool_group", self.tool_group)
            card = ToolCardWidget(payload, parent=self.tool_group.container)
            self.tool_cards[tool_id] = card
            self.tool_group.add_tool(card)
        card.update_started_payload(payload)
        return card

    @staticmethod
    def _tool_group_for_card(card: ToolCardWidget) -> ToolGroupWidget | None:
        parent = card.parentWidget()
        while parent is not None:
            if isinstance(parent, ToolGroupWidget):
                return parent
            parent = parent.parentWidget()
        return None

    def finish_tool(self, payload: dict[str, Any]) -> None:
        tool_id = payload.get("tool_id", "")
        card = self.tool_cards.get(tool_id)
        if card is None:
            card = self.start_tool(payload)
        card.finish(payload)
        group = self._tool_group_for_card(card)
        if group is not None:
            group.refresh_completion(auto_collapse=False)

    def append_tool_output(self, payload: dict[str, Any]) -> None:
        tool_id = str(payload.get("tool_id", "") or "").strip()
        if not tool_id:
            return
        card = self.tool_cards.get(tool_id)
        if card is None:
            card = self.start_tool(
                {
                    "tool_id": tool_id,
                    "name": "cli_exec",
                    "args": {},
                    "display": "cli_exec",
                }
            )
        card.append_cli_output(
            str(payload.get("data", "") or ""),
            stream=str(payload.get("stream", "stdout") or "stdout"),
        )

    def complete(
        self, stats: str = "", *, outcome: str = "completed", duration: float | None = None,
        message: str = "", has_final_answer: bool = True,
    ) -> None:
        if self.finished:
            return
        self.finished = True
        self.clear_status()
        self.set_assistant_streaming(False)
        if outcome in {"stopped", "failed"}:
            for tool_id, card in self.tool_cards.items():
                if card.payload.get("phase") != "finished":
                    self.finish_tool({
                        "tool_id": tool_id, "is_error": True,
                        "content": "Stopped by user." if outcome == "stopped" else message or "Run failed",
                        "interrupted": True, "interruption_reason": "cancelled" if outcome == "stopped" else "stream_error",
                    })
        # A preamble followed by tools is not a final answer, even when the
        # stream ended normally. Notices and statistics are not model output.
        final = None
        if outcome == "completed" and has_final_answer and not self._force_new_assistant_block:
            for kind, widget in reversed(self._timeline):
                if kind == "assistant":
                    final = widget
                    break
                if kind == "tool_group":
                    break
        work = [widget for kind, widget in self._timeline if kind != "user" and widget is not final]
        if work or stats:
            label_outcome = "incomplete" if outcome == "completed" and final is None else outcome
            elapsed, counts = _split_run_stats(stats or "")
            title = self._work_title(label_outcome, duration, elapsed)
            stats_widget = None
            if counts or not work:
                stats_widget = RunStatsWidget(counts, self, heading="" if work else title)
                self._timeline.append(("stats", stats_widget))
            if work:
                self._group_work(work, title, expanded=final is None, stats=stats_widget)
            elif stats_widget is not None:
                self._layout.insertWidget(1, stats_widget)
                if self.isVisible():
                    stats_widget.show()
            self._layout.setContentsMargins(0, 0, 0, 12)
        if outcome == "failed":
            self.add_notice(message or "Run failed", level="error")
        elif outcome == "stopped" and (message or not (work or stats)):
            self._layout.addWidget(NoticeWidget(message or "Stopped", parent=self))
        elif outcome == "completed" and not has_final_answer and (message or not (work or stats)):
            self._layout.addWidget(NoticeWidget(message or "No final answer", level="warning", parent=self))

    def _group_work(self, work: list[QWidget], title: str, *, expanded: bool, stats: RunStatsWidget | None) -> None:
        content = QWidget()
        content.setObjectName("TurnWorkBody")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        for widget in work:
            if isinstance(widget, AssistantMessageWidget):
                widget.use_compact_spacing()
            self._layout.removeWidget(widget)
            layout.addWidget(widget)
        self.work_section = CollapsibleSection(
            title, content, expanded=expanded, content_margins=(0, 1, 0, 2), parent=self,
            header_detail=stats, chevron=True,
        )
        self.work_section.setObjectName("TurnWorkSection")
        self.work_section.content_container.setObjectName("TurnWorkContent")
        button = self.work_section.toggle_button
        button.setObjectName("TurnWorkToggle")
        button.setAccessibleDescription("Show or hide intermediate messages and tool results")
        button.setFocusPolicy(Qt.StrongFocus)
        button.setLayoutDirection(Qt.RightToLeft)
        if stats is None:
            self.work_section.layout().setAlignment(button, Qt.AlignLeft | Qt.AlignAbsolute)
        button.pressed.connect(self._work_header_pressed)
        self._layout.insertWidget(1, self.work_section)
        if self.isVisible():
            self.work_section.show()

    def _work_header_pressed(self) -> None:
        self.work_toggle_pressed.emit(self.work_section.toggle_button)

    def _work_title(self, outcome: str, duration: float | None, elapsed: str) -> str:
        if duration is not None:
            elapsed = "<1s" if duration < 1 else format_elapsed_seconds(round(duration))
        if outcome == "stopped":
            title = f"Stopped after {elapsed}" if elapsed else "Stopped"
        elif outcome == "failed":
            title = f"Run failed after {elapsed}" if elapsed else "Run failed"
        elif outcome == "incomplete":
            title = f"No final answer · {elapsed}" if elapsed else "No final answer"
        else:
            title = f"Worked for {elapsed}" if elapsed else "Work details"
        errors = sum(
            1 for card in self.tool_cards.values()
            if card.payload.get("is_error") and card.payload.get("interruption_reason") != "cancelled"
        )
        if errors:
            title += f" · {errors} tool error" + ("s" if errors != 1 else "")
        elif any(kind == "notice" for kind, _ in self._timeline):
            title += " · see notices"
        return title

    def restore_blocks(
        self, blocks: list[dict[str, Any]], result: dict | None = None, *, has_final_answer: bool = True,
    ) -> None:
        stats = ""
        result = result or {}
        outcome = result.get("outcome", "completed")
        has_final_answer = has_final_answer and result.get("has_final_answer", True)
        message = result.get("message", "")
        for block in blocks:
            block_type = block.get("type")
            if block_type == "assistant":
                markdown = str(block.get("markdown", "") or "").strip()
                if markdown:
                    self.add_assistant_message(markdown)
            elif block_type == "tool":
                payload = dict(block.get("payload") or {})
                if payload:
                    self.finish_tool(payload)
            elif block_type == "notice":
                notice = str(block.get("message", "") or "").strip()
                level = str(block.get("level") or "info")
                if notice and level == "error":
                    if not result and block is blocks[-1]:
                        outcome, message = "failed", notice
                    else:
                        self.add_notice(notice, level)
            elif block_type == "stats":
                stats = str(block.get("stats", "") or "").strip()
        if outcome == "stopped" and message == "Stopped by user.":
            message = ""
        if self.tool_group is not None and outcome == "completed" and has_final_answer:
            self._collapse_recent_tool_groups()
        if outcome != "open":
            self.complete(
                result.get("stats") or stats, outcome=outcome, duration=result.get("duration"),
                message=message, has_final_answer=has_final_answer,
            )

    def block_kinds(self) -> list[str]:
        return [kind for kind, _widget in self._timeline]


class ChatTranscriptWidget(QWidget):
    HISTORY_BATCH_SIZE = 10
    _FOLLOW_FRAME_MS = 16
    _FOLLOW_LINE_MS = 56

    def __init__(self, history_batch_size: int | None = None) -> None:
        super().__init__()
        self.setObjectName("ChatTranscript")
        self.setAttribute(Qt.WA_StyledBackground, True)
        try:
            requested = int(history_batch_size) if history_batch_size is not None else self.HISTORY_BATCH_SIZE
        except (TypeError, ValueError):
            requested = self.HISTORY_BATCH_SIZE
        # Same rule as the AgentConfig validator: non-positive or invalid
        # values fall back to the default, oversized values clamp to 200.
        if requested < 1:
            requested = self.HISTORY_BATCH_SIZE
        self.history_batch_size = min(200, requested)
        self._auto_follow_enabled = True
        self._smooth_follow = False
        self._programmatic_scroll = False
        self._last_scroll_value = 0
        self._scroll_elapsed = QElapsedTimer()
        self._scroll_timer = QTimer(self)
        self._scroll_timer.setTimerType(Qt.PreciseTimer)
        self._scroll_timer.setInterval(self._FOLLOW_FRAME_MS)
        self._scroll_timer.timeout.connect(self._advance_follow)
        self._scroll_to_bottom_timer = QTimer(self)
        self._scroll_to_bottom_timer.setSingleShot(True)
        self._scroll_to_bottom_timer.timeout.connect(self.scroll_to_bottom)
        self._older_turns: list[dict[str, Any]] = []
        self._history_button = None
        self._loading_history = False
        self._history_anchor = None
        self._restoring_history_anchor = False
        self._history_anchor_timer = QTimer(self)
        self._history_anchor_timer.setSingleShot(True)
        self._history_anchor_timer.timeout.connect(self._restore_history_anchor)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self.scroll = QScrollArea(self)
        self.scroll.setObjectName("TranscriptScrollArea")
        self.scroll.viewport().setObjectName("TranscriptViewport")
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self.container = QWidget(self.scroll)
        self.container.setObjectName("TranscriptContainer")
        shell = QHBoxLayout(self.container)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)
        # Side spacers keep stretch 0 so the column takes all free space up to
        # its maximum width; any leftover is then split evenly between them.
        shell.addStretch(0)
        self.shell = shell

        self.column = QWidget(self.container)
        self.column.setObjectName("TranscriptColumn")
        self.column.setMaximumWidth(TRANSCRIPT_MAX_WIDTH)
        self.column.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.layout = QVBoxLayout(self.column)
        self.layout.setContentsMargins(0, 0, 0, 0)
        self.layout.setSpacing(4)
        self.layout.addStretch(1)

        shell.addWidget(self.column, 1)
        shell.addStretch(0)
        self.scroll.setWidget(self.container)
        outer.addWidget(self.scroll)
        scrollbar = self.scroll.verticalScrollBar()
        scrollbar.valueChanged.connect(self._handle_scrollbar_input)
        scrollbar.sliderPressed.connect(self._handle_scrollbar_input)
        scrollbar.sliderReleased.connect(self._handle_scrollbar_input)
        scrollbar.rangeChanged.connect(self._handle_scrollbar_range_changed)

        self.jump_to_latest_button = QPushButton(_fa_icon("fa5s.arrow-down", size=12), "Jump to latest", self)
        self.jump_to_latest_button.setObjectName("TranscriptJumpButton")
        self.jump_to_latest_button.setVisible(False)
        self.jump_to_latest_button.setAccessibleName("Jump to latest message")
        self.jump_to_latest_button.setAccessibleDescription("Scroll to the most recent transcript event")
        self.jump_to_latest_button.clicked.connect(self.scroll_to_bottom)

    def clear_transcript(self) -> None:
        self._scroll_timer.stop()
        self._scroll_to_bottom_timer.stop()
        self._smooth_follow = False
        self._history_anchor_timer.stop()
        self._older_turns = []
        self._history_button = None
        self._loading_history = False
        self._history_anchor = None
        while self.layout.count() > 1:
            item = self.layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        self._auto_follow_enabled = True
        self.jump_to_latest_button.setVisible(False)

    def add_global_notice(self, message: str, level: str = "info") -> None:
        self.layout.insertWidget(self.layout.count() - 1, NoticeWidget(message, level=level, parent=self.column))
        self.notify_content_changed()

    def last_turn(self) -> ConversationTurnWidget | None:
        for index in range(self.layout.count() - 2, -1, -1):
            widget = self.layout.itemAt(index).widget()
            if isinstance(widget, ConversationTurnWidget):
                return widget
        return None

    def start_turn(self, user_text: str, attachments: list[dict[str, Any]] | None = None) -> ConversationTurnWidget:
        self._history_anchor = None
        turn = ConversationTurnWidget(user_text, attachments=attachments, parent=self.column)
        turn.work_toggle_pressed.connect(self._anchor_viewport_to)
        self.layout.insertWidget(self.layout.count() - 1, turn)
        self.notify_content_changed(force=True)
        return turn

    def remove_turn(self, turn: ConversationTurnWidget) -> None:
        if self._history_anchor is not None and self._history_anchor[0] is turn:
            self._history_anchor = None
        self.layout.removeWidget(turn)
        turn.hide()
        turn.deleteLater()
        self.notify_content_changed()

    def load_transcript(self, payload: dict[str, Any] | None) -> None:
        self.setUpdatesEnabled(False)
        self.scroll.setUpdatesEnabled(False)
        self.container.setUpdatesEnabled(False)
        self.column.setUpdatesEnabled(False)
        try:
            self.clear_transcript()
            payload = payload or {}
            turns = list(payload.get("turns", []) or [])
            self._older_turns = turns[:-self.history_batch_size]
            if self._older_turns:
                self._history_button = QPushButton(self.column)
                self._history_button.setObjectName("TranscriptJumpButton")
                self._history_button.clicked.connect(self.load_older_turns)
                self.layout.insertWidget(0, self._history_button)
                self._update_history_button()
            for turn_data in turns[-self.history_batch_size:]:
                self._insert_restored_turn(turn_data, self.layout.count() - 1)
        finally:
            self.column.setUpdatesEnabled(True)
            self.container.setUpdatesEnabled(True)
            self.scroll.setUpdatesEnabled(True)
            self.setUpdatesEnabled(True)
        self.notify_content_changed(force=True)

    def _insert_restored_turn(self, data: dict[str, Any], index: int) -> None:
        turn = ConversationTurnWidget(
            str(data.get("user_text", "") or ""),
            attachments=list(data.get("attachments", []) or []), parent=self.column,
        )
        turn.hide()
        turn.work_toggle_pressed.connect(self._anchor_viewport_to)
        turn.restore_blocks(
            list(data.get("blocks", []) or []), data.get("result"),
            has_final_answer=data.get("has_final_answer", True),
        )
        self.layout.insertWidget(index, turn)
        turn.show()

    def _update_history_button(self) -> None:
        if self._history_button is not None:
            self._history_button.setText(
                "Loading earlier messages…" if self._loading_history
                else f"Load earlier messages ({len(self._older_turns)})"
            )
            self._history_button.setEnabled(not self._loading_history)
            self._history_button.setVisible(bool(self._older_turns))

    def _anchor_viewport_to(self, anchor: QWidget) -> None:
        self._history_anchor = (
            anchor, anchor.mapTo(self.scroll.viewport(), anchor.rect().topLeft()).y()
        )
        self._scroll_timer.stop()
        self._auto_follow_enabled = False

    def load_older_turns(self) -> None:
        if self._loading_history or not self._older_turns:
            return
        self._anchor_viewport_to(self.layout.itemAt(1).widget())
        self._loading_history = True
        self._update_history_button()
        # Paint the busy label before synchronous widget construction blocks
        # painting. Do not pump unrelated input/timer events here.
        self._history_button.repaint()
        self.setUpdatesEnabled(False)
        self._programmatic_scroll = True
        try:
            batch = self._older_turns[-self.history_batch_size:]
            del self._older_turns[-self.history_batch_size:]
            for index, data in enumerate(batch, 1):
                self._insert_restored_turn(data, index)
            self._update_history_button()
            self.layout.activate()
            self.container.layout().activate()
            self._restore_history_anchor()
        finally:
            self._programmatic_scroll = False
            self._loading_history = False
            self._update_history_button()
            self.setUpdatesEnabled(True)
        self._update_jump_button()

    def _restore_history_anchor(self) -> None:
        if self._history_anchor is None or self._restoring_history_anchor:
            return
        self._restoring_history_anchor = True
        anchor, viewport_y = self._history_anchor
        try:
            delta = anchor.mapTo(self.scroll.viewport(), anchor.rect().topLeft()).y() - viewport_y
            scrollbar = self.scroll.verticalScrollBar()
            self._set_scroll_value(scrollbar.value() + delta)
        finally:
            self._restoring_history_anchor = False

    @property
    def auto_follow_enabled(self) -> bool:
        return self._auto_follow_enabled

    def is_near_bottom(self, threshold: int = 28) -> bool:
        scrollbar = self.scroll.verticalScrollBar()
        return (scrollbar.maximum() - scrollbar.value()) <= max(threshold, scrollbar.pageStep() // 8)

    def _handle_scrollbar_input(self) -> None:
        scrollbar = self.scroll.verticalScrollBar()
        value = scrollbar.value()
        previous = self._last_scroll_value
        self._last_scroll_value = value
        if self._programmatic_scroll:
            return
        self._history_anchor = None
        self._auto_follow_enabled = not scrollbar.isSliderDown() and (
            value == scrollbar.maximum() or (value > previous and self.is_near_bottom())
        )
        if not self._auto_follow_enabled:
            self._scroll_timer.stop()
        self._update_jump_button()

    def _handle_scrollbar_range_changed(self, minimum: int, maximum: int) -> None:
        value = self.scroll.verticalScrollBar().value()
        clamped = max(minimum, min(value, maximum))
        if clamped != value:
            # A shrinking layout can move the scrollbar without user input.
            self._set_scroll_value(clamped)
        if self._history_anchor is not None:
            self._history_anchor_timer.start(0)
        elif self._auto_follow_enabled:
            self._follow_scroll_range()
        self._update_jump_button()

    def notify_content_changed(self, *, force: bool = False) -> None:
        self.queue_scroll_to_bottom(force=force)

    def notify_turn_finished(self, turn: ConversationTurnWidget) -> None:
        if turn.isVisible():
            # The work header replaces rows above the answer. Settle both the
            # rows and the outer scroll range before Qt paints the new positions.
            turn.layout().activate()
            self.layout.activate()
            self.container.layout().activate()
            QCoreApplication.sendEvent(self.scroll, QEvent(QEvent.LayoutRequest))
        self.notify_content_changed()

    def queue_scroll_to_bottom(self, *, force: bool = False) -> None:
        if self._history_anchor is not None or self.scroll.verticalScrollBar().isSliderDown():
            return
        if force:
            self._scroll_timer.stop()
            self._smooth_follow = False
            self._auto_follow_enabled = True
            self._scroll_to_bottom_timer.start(0)
            self._update_jump_button()
        elif self._auto_follow_enabled:
            self._smooth_follow = True
            self._follow_scroll_range()

    def _set_scroll_value(self, value: int) -> None:
        was_programmatic = self._programmatic_scroll
        self._programmatic_scroll = True
        try:
            self.scroll.verticalScrollBar().setValue(value)
        finally:
            self._programmatic_scroll = was_programmatic

    def _follow_scroll_range(self) -> None:
        scrollbar = self.scroll.verticalScrollBar()
        if scrollbar.value() == scrollbar.maximum():
            self._scroll_timer.stop()
        elif not self._smooth_follow:
            self._set_scroll_value(scrollbar.maximum())
        elif not self._scroll_timer.isActive():
            self._scroll_elapsed.start()
            self._scroll_timer.start()

    def _advance_follow(self) -> None:
        scrollbar = self.scroll.verticalScrollBar()
        distance = scrollbar.maximum() - scrollbar.value()
        elapsed = self._scroll_elapsed.restart()
        # Keep moving at line speed as we approach the bottom.
        step = max(1, round(max(distance, scrollbar.singleStep()) * elapsed / self._FOLLOW_LINE_MS))
        # At 125% scale a move of four logical pixels is five whole screen pixels.
        # Keep glyphs on the same pixel grid when a frame can cover that distance.
        grid = self.devicePixelRatioF().as_integer_ratio()[1]
        if grid <= step:
            step = round(step / grid) * grid
        if distance - step <= step / 2:
            step = distance
        self._set_scroll_value(scrollbar.value() + step)
        if scrollbar.value() == scrollbar.maximum():
            self._scroll_timer.stop()

    def scroll_to_bottom(self) -> None:
        self._scroll_to_bottom_timer.stop()
        self._scroll_timer.stop()
        self._history_anchor = None
        self._smooth_follow = False
        self._auto_follow_enabled = True
        self._set_scroll_value(self.scroll.verticalScrollBar().maximum())
        self._update_jump_button()

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        button_size = self.jump_to_latest_button.sizeHint()
        x = max(12, self.width() - button_size.width() - 18)
        y = max(12, self.height() - button_size.height() - 18)
        self.jump_to_latest_button.move(x, y)

    def _update_jump_button(self) -> None:
        should_show = not self._auto_follow_enabled and not self.is_near_bottom()
        self.jump_to_latest_button.setVisible(should_show)
