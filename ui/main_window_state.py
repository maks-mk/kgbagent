from __future__ import annotations

import time

from PySide6.QtCore import QTimer
from PySide6.QtGui import QTextCursor

from core.input_sanitizer import DEFAULT_USER_INPUT_LIMIT, sanitize_user_text
from core.multimodal import (
    import_image_attachment_from_file,
    import_image_attachment_from_qimage,
    normalize_image_attachments,
)
from core.text_utils import format_elapsed_seconds


class StreamEventRouter:
    def __init__(self, handlers: dict[str, object]) -> None:
        self._handlers = dict(handlers)

    @property
    def handlers(self) -> dict[str, object]:
        return dict(self._handlers)

    def dispatch(self, event) -> None:
        event_type = getattr(event, "type", "")
        payload = getattr(event, "payload", {})
        handler = self._handlers.get(event_type)
        if handler:
            handler(payload)


class ComposerStateController:
    def __init__(self, window) -> None:
        self.window = window
        self._drafts: dict[str, tuple[str, list[dict]]] = {}
        self._restored_retry_ids: dict[str, str] = {}
        self.excess_characters = 0

    def switch_draft(self, previous_id: str, session_id: str) -> None:
        window = self.window
        text = window.composer.toPlainText()
        if previous_id and (text or window.draft_image_attachments):
            self._drafts[previous_id] = (text, window.draft_image_attachments)
        text, window.draft_image_attachments = self._drafts.pop(session_id, ("", []))
        window.composer.setPlainText(text)
        window.composer.moveCursor(QTextCursor.MoveOperation.End)
        self.refresh_draft_attachments()

    def discard_unlisted_drafts(self, sessions: list[dict]) -> None:
        listed = {item["session_id"] for item in sessions if item.get("session_id")}
        for session_id in self._drafts.keys() - listed:
            del self._drafts[session_id]
        for session_id in self._restored_retry_ids.keys() - listed:
            del self._restored_retry_ids[session_id]

    def restore_failed_request(self, request: dict) -> None:
        window = self.window
        turn_id = request["turn_id"]
        session_id = window.active_session_id
        if self._restored_retry_ids.get(session_id) == turn_id:
            return
        self._restored_retry_ids[session_id] = turn_id
        if not window.composer.toPlainText() and not window.draft_image_attachments:
            window.composer.setPlainText(request.get("text", ""))
            window.composer.moveCursor(QTextCursor.MoveOperation.End)
            self.append_draft_image_attachments(request.get("attachments"))
        if request.get("outcome") == "stopped":
            window._clear_composer_notice()
            return
        message = request.get("message") or "The request failed."
        self.show_composer_notice(message, level="error")

    def on_text_changed(self) -> None:
        text = self.window.composer.toPlainText()
        excess = 0
        if len(text) > DEFAULT_USER_INPUT_LIMIT:
            excess = sanitize_user_text(text).excess_characters
        if excess != self.excess_characters:
            self.excess_characters = excess
            unit = "character" if excess == 1 else "characters"
            label = self.window.composer_limit_label
            label.setText(f"Remove {excess:,} {unit} to send (limit {DEFAULT_USER_INPUT_LIMIT:,})." if excess else "")
            label.setVisible(bool(excess))
        self.window._refresh_submit_controls()

    def queue_height_sync(self, *_args) -> None:
        if self.window._composer_height_sync_pending:
            return
        self.window._composer_height_sync_pending = True
        QTimer.singleShot(0, self.window._flush_composer_height_sync)

    def flush_height_sync(self) -> None:
        self.window._composer_height_sync_pending = False
        self.update_height()

    def composer_visual_line_count(self) -> int:
        block = self.window.composer.document().firstBlock()
        total_lines = 0
        while block.isValid():
            layout = block.layout()
            line_count = int(layout.lineCount()) if layout is not None else 0
            total_lines += max(1, line_count)
            block = block.next()
        return max(1, total_lines)

    def update_height(self, *_args) -> None:
        line_spacing = max(14, self.window.composer.fontMetrics().lineSpacing())
        visual_lines = self.composer_visual_line_count()
        doc_height = (visual_lines * line_spacing) + self.window._composer_height_padding
        new_height = max(self.window._composer_min_height, min(doc_height, self.window._composer_max_height))
        if self.window.composer.height() != new_height:
            self.window.composer.setFixedHeight(new_height)

    def composer_has_request_content(self) -> bool:
        return bool(self.window.composer.toPlainText().strip() or self.window.draft_image_attachments)

    def request_blocked_by_image_capability(self) -> bool:
        return bool(self.window.draft_image_attachments) and not self.window._active_model_supports_images()

    def show_composer_notice(self, message: str, *, level: str = "warning") -> None:
        self.window.composer_notice_label.setText(str(message or "").strip())
        self.window.composer_notice_label.setProperty("severity", level)
        self.window.composer_notice_label.style().unpolish(self.window.composer_notice_label)
        self.window.composer_notice_label.style().polish(self.window.composer_notice_label)
        self.window.composer_notice_label.setVisible(bool(message))

    def clear_composer_notice(self) -> None:
        self.window.composer_notice_label.clear()
        self.window.composer_notice_label.setProperty("severity", "")
        self.window.composer_notice_label.style().unpolish(self.window.composer_notice_label)
        self.window.composer_notice_label.style().polish(self.window.composer_notice_label)
        self.window.composer_notice_label.setVisible(False)

    def refresh_draft_attachments(self) -> None:
        self.window.composer_attachments_strip.set_attachments(self.window.draft_image_attachments)
        self.window._refresh_submit_controls()

    def clear_draft_image_attachments(self) -> None:
        self.window.draft_image_attachments = []
        self.refresh_draft_attachments()

    def append_draft_image_attachments(self, attachments: list[dict] | None) -> None:
        existing_paths = {str(item.get("path") or "").strip() for item in self.window.draft_image_attachments}
        for attachment in normalize_image_attachments(attachments):
            path = str(attachment.get("path") or "").strip()
            if path and path not in existing_paths:
                self.window.draft_image_attachments.append(attachment)
                existing_paths.add(path)
        self.refresh_draft_attachments()

    def remove_draft_attachment(self, attachment_id: str) -> None:
        target_id = str(attachment_id or "").strip()
        if not target_id:
            return
        self.window.draft_image_attachments = [
            item
            for item in self.window.draft_image_attachments
            if str(item.get("id") or "").strip() != target_id
        ]
        if not self.window.draft_image_attachments:
            self.clear_composer_notice()
        self.refresh_draft_attachments()

    def import_image_files(self, file_paths: list[str]) -> None:
        if not file_paths:
            return
        if not self.window._active_model_supports_images():
            self.show_composer_notice(
                "Current model does not support image input. Switch models or use Add files instead.",
                level="warning",
            )
            return
        imported: list[dict] = []
        for path in file_paths:
            try:
                imported.append(import_image_attachment_from_file(path, session_id=self.window.active_session_id))
            except ValueError as exc:
                self.show_composer_notice(str(exc), level="warning")
        if imported:
            self.append_draft_image_attachments(imported)
            self.clear_composer_notice()

    def handle_pasted_image(self, image: object) -> None:
        if not self.window._active_model_supports_images():
            self.show_composer_notice(
                "Current model does not support image input. Switch models or remove the pasted image.",
                level="warning",
            )
            return
        try:
            attachment = import_image_attachment_from_qimage(image, session_id=self.window.active_session_id)
        except ValueError as exc:
            self.show_composer_notice(str(exc), level="warning")
            return
        self.append_draft_image_attachments([attachment])
        self.clear_composer_notice()

    def handle_pasted_image_files(self, file_paths: object) -> None:
        self.import_image_files([str(path) for path in list(file_paths or []) if str(path or "").strip()])


class RunStatusController:
    def __init__(self, window) -> None:
        self.window = window
        self._started_request: dict | None = None

    def update_realtime_elapsed(self) -> None:
        if (
            self.window.current_turn is None
            or not self.window.current_turn.has_status()
            or self.window._run_start_time is None
            or not self.window.is_busy
            or self.window._current_status_phase == "success"
        ):
            return

        elapsed = time.time() - self.window._run_start_time
        elapsed_text = format_elapsed_seconds(int(elapsed))
        if self.window._last_rendered_elapsed_text == elapsed_text:
            return

        self.window._last_rendered_elapsed_text = elapsed_text
        self.window.current_turn.set_status(
            self.window._current_status_label,
            meta=elapsed_text,
            phase=self.window._current_status_phase,
        )
        self.window.transcript.notify_content_changed()

    def on_run_started(self, payload: dict) -> None:
        self._started_request = payload
        self.window._clear_user_choice_request()
        self.window._clear_approval_request()
        if self.window.current_turn is not None:
            # A finished turn must never keep a running status row: once the next turn
            # becomes current, that row can no longer be reached and would spin forever.
            self.window.current_turn.clear_status()
        self.window.current_turn = self.window.transcript.start_turn(
            payload.get("text", ""),
            attachments=list(payload.get("attachments", []) or []),
        )
        self.window._summarize_in_progress = False
        self.window._run_start_time = time.time()
        self.window._current_status_label = "Working..."
        self.window._current_status_phase = "working"

        if self.window.current_turn is not None:
            self.window.current_turn.set_status(
                self.window._current_status_label,
                phase=self.window._current_status_phase,
            )
            self.window.transcript.notify_content_changed(force=True)

        self.set_status_visual("Working...", busy=True)
        self.window._realtime_timer.start(100)

    def on_status_changed(self, payload: dict) -> None:
        label = payload.get("label")
        node = str(payload.get("node", "") or "")
        elapsed_text = str(payload.get("elapsed_text", "") or "")
        phase = str(payload.get("phase", "") or "")
        if not phase:
            phase = {
                "approval": "waiting",
                "recovery": "reviewing",
                "summarize": "system",
                "tools": "active",
            }.get(node, "working")
        if not label:
            return

        self.window._current_status_label = label
        self.window._current_status_phase = phase

        try:
            server_elapsed = float(payload.get("elapsed", 0.0) or 0.0)
            if server_elapsed <= 0.0 and elapsed_text.endswith("s") and "m" not in elapsed_text:
                server_elapsed = float(elapsed_text[:-1])
            if server_elapsed > 0.0:
                self.window._run_start_time = time.time() - server_elapsed
        except (TypeError, ValueError):
            pass

        self.set_status_visual(label, busy=node != "approval")
        if node == "summarize" or phase == "retrying":
            status_bar = self.window.statusBar()
            if status_bar is not None:
                status_bar.clearMessage()

        if self.window.current_turn is not None:
            current_elapsed = time.time() - self.window._run_start_time if self.window._run_start_time else 0.0
            self.window._last_rendered_elapsed_text = format_elapsed_seconds(int(current_elapsed))
            self.window.current_turn.set_status(label, meta=self.window._last_rendered_elapsed_text, phase=phase)

            if node == "summarize":
                self.window._summarize_in_progress = True
            elif self.window._summarize_in_progress:
                self.window._summarize_in_progress = False
            self.window.transcript.notify_content_changed()

    def on_run_finished(self, payload: dict) -> None:
        self._started_request = None
        self.window._realtime_timer.stop()
        if self.window.current_turn is not None:
            self.window.current_turn.complete(
                payload.get("stats", ""), duration=payload.get("duration"),
                has_final_answer=payload.get("has_final_answer", True),
                message=payload.get("message", ""),
            )
            self.window.transcript.notify_turn_finished(self.window.current_turn)
        self.set_status_visual("Ready", success=True)

    def on_run_failed(self, payload: dict) -> None:
        request, self._started_request = self._started_request, None
        self.window._realtime_timer.stop()
        message = str(payload.get("message", "Run failed") or "Run failed").strip()
        turn = self.window.current_turn
        simple_stop = message.casefold() in {"cancelled", "canceled", "stopped by user."}
        stopped = payload.get("outcome") == "stopped" or payload.get("forced") or simple_stop
        restored = (
            payload.get("retry_in_composer") and request is not None and request.get("turn_id")
            and request["turn_id"] == payload.get("turn_id")
            and turn is not None and not turn.finished and not (turn.assistant_segments or turn.tool_cards)
        )
        if restored:
            self.window.current_turn = None
            self.window.transcript.remove_turn(turn)
            self.window._composer_state.restore_failed_request({
                **request, "message": message, "outcome": "stopped" if stopped else "failed",
            })
        if stopped:
            if not restored and turn is not None and not turn.finished:
                turn.complete(outcome="stopped", duration=payload.get("duration"), message="" if simple_stop else message)
                self.window.transcript.notify_turn_finished(turn)
            self.set_status_visual("Ready", success=True)
            self.show_transient_status_message("Stopped")
            return
        if not restored:
            if turn is not None and not turn.finished:
                turn.complete(outcome="failed", duration=payload.get("duration"), message=message)
                self.window.transcript.notify_turn_finished(turn)
            else:
                self.window.transcript.add_global_notice(message, level="error")
        self.set_status_visual("Run failed", error=True)

    def on_chat_reset(self) -> None:
        self._started_request = None
        self.window._realtime_timer.stop()
        self.window.composer.reset_history_navigation()
        self.window.current_turn = None
        self.window.transcript.clear_transcript()
        self.window._clear_composer_notice()
        self.window._clear_user_choice_request()
        self.window._clear_approval_request()
        self.show_transient_status_message("Started a new session")

    def show_transient_status_message(self, label: str, timeout_ms: int = 1800) -> None:
        self.window._status_bar_manager.show_transient_status_message(label, timeout_ms=timeout_ms)

    def set_status_visual(self, label: str, *, busy: bool = False, success: bool = False, error: bool = False) -> None:
        self.window._status_bar_manager.set_status_visual(label, busy=busy, success=success, error=error)

    def _forget_finished_run_status(self) -> None:
        """Drop the finished run's status so the next run cannot repaint a stale row.

        ``busy_changed(True)`` arrives before ``run_started``, so the elapsed ticker would
        otherwise restart with the previous label on the already finished turn.
        """
        self.window._run_start_time = None
        self.window._current_status_label = ""
        self.window._current_status_phase = "working"
        self.window._last_rendered_elapsed_text = ""

    def handle_busy_changed(self, busy: bool) -> None:
        self.window.is_busy = busy

        if not busy:
            self.window._realtime_timer.stop()
            if self.window.current_turn is not None:
                self.window.current_turn.clear_status()
                self.window.transcript.notify_content_changed()
            self._forget_finished_run_status()
        elif self.window.current_turn is not None and not self.window._realtime_timer.isActive():
            self.window._realtime_timer.start(100)

        self.window.send_button.setVisible(not busy)
        self.window.stop_action_button.setVisible(busy)

        if busy:
            self.set_status_visual("Working...", busy=True)
        elif not self.window.awaiting_approval and not self.window.awaiting_user_choice:
            self.set_status_visual("Ready", success=True)
        self.window._set_input_enabled(True)
