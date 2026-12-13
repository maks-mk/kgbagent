import unittest

from PySide6.QtWidgets import QApplication

from ui.theme import build_stylesheet
from ui.widgets.transcript import ChatTranscriptWidget, ConversationTurnWidget


class TranscriptHistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_history_is_restored_in_batches_without_rebuilding_existing_turns(self):
        widget = ChatTranscriptWidget()
        payload = {"turns": [
            {"user_text": str(i), "blocks": [{"type": "assistant", "markdown": f"Answer {i}"}]}
            for i in range(55)
        ]}
        try:
            widget.load_transcript(payload)
            self.assertEqual(len(widget._older_turns), 45)
            last = widget.last_turn()
            def turns():
                return [widget.layout.itemAt(i).widget() for i in range(widget.layout.count())
                        if isinstance(widget.layout.itemAt(i).widget(), ConversationTurnWidget)]
            self.assertEqual(len(turns()), 10)
            widget.load_older_turns()
            self.assertEqual(len(turns()), 20)
            self.assertIs(widget.last_turn(), last)
            for expected_count in (30, 40, 50, 55):
                widget.load_older_turns()
                self.assertEqual(len(turns()), expected_count)
                self.assertIs(widget.last_turn(), last)
            self.assertFalse(widget._older_turns)
            self.assertTrue(widget._history_button.isHidden())
            widget.load_transcript({"turns": []})
            self.assertIsNone(widget.last_turn())
            self.assertFalse(widget._older_turns)
        finally:
            widget.close()
            widget.deleteLater()

    def test_loading_older_history_preserves_viewport_after_layout_settles(self):
        from PySide6.QtTest import QTest

        widget = ChatTranscriptWidget()
        widget.resize(800, 600)
        widget.show()
        try:
            widget.load_transcript({"turns": [
                {"user_text": str(i), "blocks": [
                    {"type": "assistant", "markdown": "long wrapped text " * 100}
                ]} for i in range(55)
            ]})
            QTest.qWait(200)
            scrollbar = widget.scroll.verticalScrollBar()
            for _ in range(5):
                scrollbar.setValue(0)
                anchor = widget.layout.itemAt(1).widget()
                before = anchor.mapTo(widget.scroll.viewport(), anchor.rect().topLeft()).y()
                widget._history_button.click()
                QTest.qWait(250)
                after = anchor.mapTo(widget.scroll.viewport(), anchor.rect().topLeft()).y()
                self.assertLessEqual(abs(after - before), 1)
                self.assertFalse(widget.auto_follow_enabled)
            scrollbar.setValue(max(0, scrollbar.value() - 100))
            self.assertIsNone(widget._history_anchor)
            widget.scroll_to_bottom()
            self.assertTrue(widget.auto_follow_enabled)
        finally:
            widget.close()
            widget.deleteLater()

    def test_opening_long_work_preserves_header_position_and_final_answer(self):
        from PySide6.QtTest import QTest

        widget = ChatTranscriptWidget()
        widget.resize(680, 400)
        widget.show()
        try:
            widget.load_transcript({"turns": [
                {"user_text": "Earlier", "blocks": [{"type": "assistant", "markdown": "Earlier text " * 400}]},
                {"user_text": "Inspect", "blocks": [
                    {"type": "assistant", "markdown": "Work log " * 800},
                    {"type": "assistant", "markdown": "Final answer"},
                ], "result": {"outcome": "completed", "duration": 97}},
            ]})
            QTest.qWait(200)
            turn = widget.last_turn()
            toggle = turn.work_section.toggle_button
            top = toggle.rect().topLeft()
            before = toggle.mapTo(widget.scroll.viewport(), top).y()
            toggle.click()
            QTest.qWait(250)
            after = toggle.mapTo(widget.scroll.viewport(), top).y()
            self.assertLessEqual(abs(before - after), 1)
            self.assertTrue(turn.assistant_segments[0].isVisible())
            self.assertIs(turn.assistant_segments[-1].parentWidget(), turn)
        finally:
            widget.close()
            widget.deleteLater()

    def test_restored_open_incomplete_and_direct_answers(self):
        for result, finished, disclosure in [
            ({"outcome": "open"}, False, False),
            ({"outcome": "completed", "has_final_answer": False}, True, True),
            ({"outcome": "completed", "has_final_answer": True}, True, False),
        ]:
            with self.subTest(result=result):
                turn = ConversationTurnWidget("Inspect")
                turn.restore_blocks([{"type": "assistant", "markdown": "One message"}], result)
                self.assertEqual(turn.finished, finished)
                self.assertEqual(turn.work_section is not None, disclosure)
                if disclosure:
                    self.assertTrue(turn.work_section.toggle_button.isChecked())
                    self.assertEqual(turn.work_section.toggle_button.text(), "No final answer")
                turn.deleteLater()

    def test_restored_answer_with_only_stats_has_a_static_header_above_the_answer(self):
        from PySide6.QtWidgets import QLabel, QWidget

        turn = ConversationTurnWidget("Inspect")
        try:
            turn.restore_blocks([
                {"type": "assistant", "markdown": "Done."},
                {"type": "stats", "stats": "27.3s  ↓ 53158  ↑ 1037"},
            ])
            self.assertIsNone(turn.work_section)
            row = turn.findChild(QWidget, "RunStatsRow")
            self.assertEqual(turn.layout().indexOf(row), 1)
            self.assertEqual(turn.layout().indexOf(turn.assistant_segments[0]), 2)
            self.assertEqual(row.findChild(QLabel, "TurnWorkLabel").text(), "Worked for 27.3s")
            stats = row.findChild(QLabel, "MetaText")
            check = row.findChild(QLabel, "RunStatsCheck")
            self.assertEqual(stats.text(), "↓ 53158  ↑ 1037")
            self.assertFalse(stats.wordWrap())
            turn.show()
            for width in (740, 320):
                turn.resize(width, turn.sizeHint().height())
                self.app.processEvents()
                self.assertTrue(stats.isVisible())
                self.assertGreaterEqual(stats.contentsRect().width(), stats.fontMetrics().horizontalAdvance(stats.text()))
                self.assertEqual(stats.mapTo(turn, stats.rect().topRight()).x(), width - 1)
                center_y = stats.mapTo(row, stats.rect().center()).y()
                self.assertLessEqual(abs(check.mapTo(row, check.rect().center()).y() - center_y), 1)
        finally:
            turn.close()
            turn.deleteLater()

    def test_narrow_work_header_keeps_both_token_counts_inside_the_viewport(self):
        from PySide6.QtWidgets import QLabel, QWidget

        view = ChatTranscriptWidget()
        view.resize(280, 300)
        view.show()
        try:
            turn = view.start_turn("Inspect")
            turn.finish_tool({"tool_id": "a", "name": "read_file", "content": "Missing file", "is_error": True})
            turn.add_assistant_message("Done.")
            turn.complete("1m 37s  ↓ 153158  ↑ 1037", duration=97)
            section = turn.work_section
            stats = section.findChild(QWidget, "RunStatsRow").findChild(QLabel, "MetaText")
            self.assertIn("1 tool error", section.toggle_button.text())
            viewport = view.scroll.viewport()
            for expanded in (False, True):
                section.set_expanded(expanded)
                self.app.processEvents()
                self.assertEqual(stats.text(), "↓ 153158  ↑ 1037")
                self.assertGreaterEqual(stats.contentsRect().width(), stats.fontMetrics().horizontalAdvance(stats.text()))
                self.assertEqual(stats.mapTo(viewport, stats.rect().topRight()).x(), viewport.rect().right())
        finally:
            view.close()
            view.deleteLater()

    def test_tool_group_aligns_with_assistant_content_before_and_after_restore(self):
        view = ChatTranscriptWidget()
        self.addCleanup(view.deleteLater)
        self.addCleanup(view.close)
        view.setStyleSheet(build_stylesheet())
        view.resize(800, 480)
        view.show()

        preamble = "Checking the changes."
        command = {
            "tool_id": "check",
            "name": "cli_exec",
            "args": {"command": "git diff -- " + "nested/" * 80 + "file.py"},
            "content": "Command finished.",
        }
        failed_command = {
            "tool_id": "failed",
            "name": "cli_exec",
            "args": {"command": "git status"},
            "content": "Command failed.",
            "is_error": True,
        }
        turn = view.start_turn("Inspect")
        turn.add_assistant_message(preamble)
        turn.finish_tool(command)
        turn.finish_tool(failed_command)

        for restored in (False, True):
            if restored:
                blocks = [
                    {"type": "assistant", "markdown": preamble},
                    {"type": "tool", "payload": command},
                    {"type": "tool", "payload": failed_command},
                    {"type": "assistant", "markdown": "Done."},
                ]
                view.load_transcript({"turns": [{"user_text": "Inspect", "blocks": blocks}]})
                turn = view.last_turn()
                turn.tool_group.expand()
                turn.work_section.set_expanded(True)

            paragraph = turn.assistant_segments[0].parts_widgets[0]
            group = turn.tool_group
            header = group.header_btn
            card = turn.tool_cards["check"]
            for width in (800, 280):
                with self.subTest(restored=restored, width=width):
                    view.resize(width, 480)
                    self.app.processEvents()
                    self.assertTrue(card.isVisible())
                    self.assertLessEqual(view.column.width(), view.scroll.viewport().width())
                    left = paragraph.mapTo(turn, paragraph.rect().topLeft()).x()
                    right = paragraph.mapTo(turn, paragraph.rect().topRight()).x()
                    self.assertEqual(header.mapTo(turn, header.rect().topLeft()).x(), left)
                    self.assertGreater(card.mapTo(turn, card.rect().topLeft()).x(), left)
                    self.assertLessEqual(card.mapTo(turn, card.rect().topRight()).x(), right)
                    error_count = group.error_count_label
                    self.assertTrue(error_count.isVisible())
                    self.assertLessEqual(error_count.mapTo(turn, error_count.rect().topRight()).x(), right)
                    if width == 280:
                        self.assertIn("…", card.action_label.text())

    def test_streaming_new_paragraphs_does_not_overshoot_their_final_height(self):
        from PySide6.QtTest import QTest

        widget = ChatTranscriptWidget()
        self.addCleanup(widget.deleteLater)
        self.addCleanup(widget.close)
        widget.setStyleSheet(build_stylesheet())
        widget.resize(520, 330)
        widget.show()
        turn = widget.start_turn("Stream a response")
        markdown = "\n\n".join(f"Paragraph {i}." for i in range(14))
        turn.set_assistant_markdown(markdown)
        QTest.qWait(100)
        scrollbar = widget.scroll.verticalScrollBar()
        self.assertGreater(scrollbar.maximum(), 0)
        ranges = [scrollbar.maximum()]
        scrollbar.rangeChanged.connect(lambda _, maximum: ranges.append(maximum))

        for chunk in ("\n\nA short paragraph.", "\n\nA longer paragraph " + "with wrapping " * 12):
            markdown += chunk
            turn.set_assistant_markdown(markdown)
            widget.notify_content_changed()
            QTest.qWait(100)

        self.assertGreater(ranges[-1], ranges[0])
        self.assertEqual(ranges, sorted(ranges))
        short, wrapped = turn.assistant_segments[-1].parts_widgets[-2:]
        self.assertGreater(wrapped.height(), short.height())
        self.assertGreaterEqual(wrapped.viewport().height(), wrapped.document().size().height())

    def test_wrapped_answer_grows_without_laying_out_an_empty_document(self):
        from PySide6.QtTest import QTest
        from ui.widgets.foundation import AutoTextBrowser

        body = AutoTextBrowser()
        self.addCleanup(body.deleteLater)
        self.addCleanup(body.close)
        body.resize(320, 100)
        body.show()
        text = "**Result** from `report.py` with several wrapped words. " * 4
        body.setMarkdown(text)
        QTest.qWait(50)
        layout = body.document().documentLayout()
        before = layout.documentSize().height()
        heights = []
        layout.documentSizeChanged.connect(lambda size: heights.append(size.height()))

        body.setMarkdown(text + "More words to wrap. " * 8)
        QTest.qWait(50)
        self.assertGreater(layout.documentSize().height(), before)
        self.assertTrue(heights)
        self.assertGreaterEqual(min(heights), before)

    def test_send_scroll_waits_for_the_new_turn_layout(self):
        from PySide6.QtTest import QTest

        widget = ChatTranscriptWidget()
        widget.resize(800, 600)
        widget.show()
        try:
            widget.load_transcript({"turns": [
                {"user_text": str(i), "blocks": [
                    {"type": "assistant", "markdown": "wrapped text " * 100}
                ]} for i in range(25)
            ]})
            QTest.qWait(200)
            scrollbar = widget.scroll.verticalScrollBar()
            self.assertGreater(scrollbar.maximum(), 0)
            scrollbar.setValue(scrollbar.maximum() // 2)
            previous_value = scrollbar.value()

            turn = widget.start_turn("Latest request")
            turn.set_status("Working...")
            widget.notify_content_changed(force=True)

            self.assertEqual(scrollbar.value(), previous_value)
            QTest.qWait(100)
            self.assertEqual(scrollbar.value(), scrollbar.maximum())
        finally:
            widget.close()
            widget.deleteLater()

    def test_finishing_long_answer_settles_work_header_and_scrollbar_together(self):
        from PySide6.QtTest import QTest

        view = ChatTranscriptWidget()
        self.addCleanup(view.deleteLater)
        self.addCleanup(view.close)
        view.resize(520, 360)
        view.show()
        turn = view.start_turn("Question")
        turn.set_status("Working...")
        turn.add_assistant_message("Work detail. " * 90)
        final = turn.add_assistant_message("Final answer. " * 120)
        view.notify_content_changed(force=True)
        QTest.qWait(100)
        bar = view.scroll.verticalScrollBar()
        old_maximum = bar.maximum()

        turn.complete("2s  In: 20  Out: 40", duration=2)
        view.notify_turn_finished(turn)
        final_y = final.mapTo(view.scroll.viewport(), final.rect().topLeft()).y()
        maximum = bar.maximum()
        self.assertLess(maximum, old_maximum)
        self.assertEqual(bar.value(), maximum)
        QTest.qWait(100)
        self.assertEqual(bar.maximum(), maximum)
        self.assertEqual(final.mapTo(view.scroll.viewport(), final.rect().topLeft()).y(), final_y)

    def test_pending_follow_is_cancelled_when_loading_older_history(self):
        from PySide6.QtTest import QTest

        widget = ChatTranscriptWidget()
        widget.resize(800, 600)
        widget.show()
        try:
            widget.load_transcript({"turns": [
                {"user_text": str(i), "blocks": [
                    {"type": "assistant", "markdown": "wrapped text " * 100}
                ]} for i in range(45)
            ]})
            QTest.qWait(200)
            scrollbar = widget.scroll.verticalScrollBar()
            widget.notify_content_changed()
            scrollbar.setMaximum(scrollbar.maximum() + 120)
            self.assertLess(scrollbar.value(), scrollbar.maximum())
            anchor = widget.layout.itemAt(1).widget()
            before = anchor.mapTo(widget.scroll.viewport(), anchor.rect().topLeft()).y()
            widget.load_older_turns()
            QTest.qWait(250)
            after = anchor.mapTo(widget.scroll.viewport(), anchor.rect().topLeft()).y()
            self.assertLessEqual(abs(after - before), 1)
            self.assertFalse(widget.auto_follow_enabled)
        finally:
            widget.close()
            widget.deleteLater()

    def test_deferred_follow_does_not_access_deleted_widget(self):
        from PySide6.QtCore import QCoreApplication, QEvent
        from PySide6.QtTest import QTest
        from shiboken6 import isValid

        widget = ChatTranscriptWidget()
        widget.notify_content_changed()
        widget.scroll.verticalScrollBar().setMaximum(120)
        widget.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertFalse(isValid(widget))
        QTest.qWait(120)

    def test_layout_range_clamping_does_not_enable_follow_or_release_anchor(self):
        from PySide6.QtTest import QTest

        widget = ChatTranscriptWidget()
        widget.resize(800, 600)
        widget.show()
        try:
            widget.load_transcript({"turns": [
                {"user_text": str(i), "blocks": [
                    {"type": "assistant", "markdown": "wrapped text " * 100}
                ]} for i in range(25)
            ]})
            QTest.qWait(200)
            scrollbar = widget.scroll.verticalScrollBar()
            scrollbar.setValue(0)
            widget.load_older_turns()
            QTest.qWait(200)
            anchor = widget._history_anchor
            # A layout range shrink clamps the value, emitting valueChanged
            # without any wheel, keyboard or scrollbar interaction.
            scrollbar.setRange(0, 0)
            self.assertIs(widget._history_anchor, anchor)
            self.assertFalse(widget.auto_follow_enabled)
            widget.notify_content_changed(force=True)
            QTest.qWait(200)
            self.assertIs(widget._history_anchor, anchor)
            self.assertFalse(widget.auto_follow_enabled)
        finally:
            widget.close()
            widget.deleteLater()

    def test_history_button_paints_loading_state_before_inserting_turns(self):
        from unittest import mock
        from PySide6.QtCore import QEvent, QObject
        from PySide6.QtTest import QTest

        painted_labels = []

        class PaintObserver(QObject):
            def eventFilter(self, watched, event):
                if event.type() == QEvent.Type.Paint:
                    painted_labels.append(watched.text())
                return False

        widget = ChatTranscriptWidget()
        widget.resize(800, 600)
        widget.show()
        try:
            widget.load_transcript({"turns": [{"user_text": str(i)} for i in range(25)]})
            QTest.qWait(200)
            widget.scroll.verticalScrollBar().setValue(0)
            QTest.qWait(50)
            button = widget._history_button
            observer = PaintObserver(button)
            button.installEventFilter(observer)
            insert = widget._insert_restored_turn

            def insert_while_loading(data, index):
                self.assertEqual(button.text(), "Loading earlier messages…")
                self.assertIn(button.text(), painted_labels)
                self.assertFalse(button.isEnabled())
                # Repeated requests during the same batch are ignored.
                widget.load_older_turns()
                insert(data, index)

            with mock.patch.object(widget, "_insert_restored_turn", side_effect=insert_while_loading) as restored:
                button.click()
            self.assertEqual(restored.call_count, 10)
            self.assertEqual(button.text(), "Load earlier messages (5)")
            self.assertTrue(button.isEnabled())
            self.assertFalse(widget._loading_history)
            button.click()
            self.assertTrue(button.isHidden())
            self.assertFalse(widget._loading_history)
        finally:
            widget.close()
            widget.deleteLater()

    def test_history_button_leaves_loading_state_on_restore_error(self):
        from unittest import mock

        widget = ChatTranscriptWidget()
        try:
            widget.load_transcript({"turns": [{"user_text": str(i)} for i in range(35)]})
            with mock.patch.object(widget, "_insert_restored_turn", side_effect=RuntimeError("restore failed")):
                with self.assertRaisesRegex(RuntimeError, "restore failed"):
                    widget.load_older_turns()
            self.assertFalse(widget._loading_history)
            self.assertTrue(widget._history_button.isEnabled())
            self.assertTrue(widget._history_button.text().startswith("Load earlier messages ("))
            self.assertTrue(widget.updatesEnabled())
        finally:
            widget.close()
            widget.deleteLater()

    def test_history_batch_size_is_configurable_per_widget(self):
        widget = ChatTranscriptWidget(history_batch_size=5)
        try:
            widget.load_transcript({"turns": [
                {"user_text": str(i), "blocks": [{"type": "assistant", "markdown": f"Answer {i}"}]}
                for i in range(23)
            ]})
            self.assertEqual(len(widget._older_turns), 18)
            widget.load_older_turns()
            self.assertEqual(len(widget._older_turns), 13)
            widget.load_older_turns()
            self.assertEqual(len(widget._older_turns), 8)
        finally:
            widget.close()
            widget.deleteLater()

    def test_history_batch_size_falls_back_to_default_for_invalid_values(self):
        for bad in (0, -3, "abc", None):
            widget = ChatTranscriptWidget(history_batch_size=bad)
            try:
                self.assertEqual(widget.history_batch_size, 10)
            finally:
                widget.close()
                widget.deleteLater()
        widget = ChatTranscriptWidget(history_batch_size=999)
        try:
            self.assertEqual(widget.history_batch_size, 200)
        finally:
            widget.close()
            widget.deleteLater()

    def test_history_batch_size_reads_from_agent_config_env(self):
        widget = ChatTranscriptWidget(history_batch_size=3)
        try:
            self.assertEqual(widget.history_batch_size, 3)
        finally:
            widget.close()
            widget.deleteLater()
        from core.config import AgentConfig
        cfg = AgentConfig(HISTORY_BATCH_SIZE=25)
        self.assertEqual(cfg.history_batch_size, 25)
        cfg = AgentConfig(HISTORY_BATCH_SIZE=0)
        self.assertEqual(cfg.history_batch_size, 10)
        cfg = AgentConfig(HISTORY_BATCH_SIZE=1000)
        self.assertEqual(cfg.history_batch_size, 200)
