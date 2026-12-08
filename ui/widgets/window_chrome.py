from __future__ import annotations

from html import escape

from PySide6.QtCore import QEvent, QObject, QPoint, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPaintEvent
from PySide6.QtWidgets import (
    QApplication, QDialog, QFileDialog, QHBoxLayout, QLabel,
    QStyle, QToolButton, QWidget,
)

from ui.theme import SURFACE_DIALOG, TEXT_PRIMARY, TEXT_SECONDARY, build_stylesheet
from ui.widgets.foundation import _fa_icon


def _style_file_dialog_navigation(dialog: QFileDialog) -> None:
    # Qt's built-in file-dialog arrows assume a light palette. QSS text colors
    # do not recolor those pixmaps, including the auto-generated disabled state.
    for name, glyph in (
        ("backButton", "fa5s.arrow-left"),
        ("forwardButton", "fa5s.arrow-right"),
        ("toParentButton", "fa5s.arrow-up"),
    ):
        button = dialog.findChild(QToolButton, name)
        if button is None:
            continue
        size = max(16, button.iconSize().width())
        icon = _fa_icon(glyph, color=TEXT_PRIMARY, size=size)
        disabled = _fa_icon(glyph, color=TEXT_SECONDARY, size=size)
        icon.addPixmap(disabled.pixmap(size, size), QIcon.Mode.Disabled)
        button.setIcon(icon)


class _DialogTitleBar(QWidget):
    """Client-side window controls for the application's secondary dialogs."""

    def __init__(self, dialog: QWidget) -> None:
        super().__init__(dialog)
        self.setObjectName("DialogTitleBar")
        self._dialog = dialog
        self._drag_offset: QPoint | None = None
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 6, 6, 6)
        self._title = QLabel()
        self._title.setObjectName("DialogWindowTitle")
        self._title.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._update_title_label(dialog.windowTitle())
        dialog.windowTitleChanged.connect(self._update_title_label)
        layout.addWidget(self._title, 1)
        self._close_button = QToolButton()
        self._close_button.setObjectName("SidebarGhostButton")
        self._close_button.setText("×")
        self._close_button.setAccessibleName("Close dialog")
        self._close_button.setToolTip("Close")
        self._close_button.clicked.connect(dialog.close)
        layout.addWidget(self._close_button)

    def _update_title_label(self, title: str) -> None:
        self._title.setText(title)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            handle = self._dialog.windowHandle()
            if handle is None or not handle.startSystemMove():
                self._drag_offset = event.globalPosition().toPoint() - self._dialog.pos()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self._dialog.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._drag_offset = None
        super().mouseReleaseEvent(event)


class MainWindowTitleBar(_DialogTitleBar):
    """Frameless main-window caption with the usual three window controls."""

    def __init__(self, window: QWidget, left_controls: QWidget | None = None, right_buttons: QWidget | None = None) -> None:
        super().__init__(window)
        self.setObjectName("MainWindowTitleBar")
        layout = self.layout()
        close = self._close_button
        close.setObjectName("WindowCloseButton")
        close.setText("")
        close.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_TitleBarCloseButton))
        close.setAccessibleName("Close window")
        self.minimize_button = QToolButton()
        self.minimize_button.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_TitleBarMinButton))
        self.minimize_button.setAccessibleName("Minimize window")
        self.minimize_button.setToolTip("Minimize")
        self.minimize_button.clicked.connect(window.showMinimized)
        self.maximize_button = QToolButton()
        self.maximize_button.clicked.connect(self._toggle_maximized)
        for button in (self.minimize_button, self.maximize_button, close):
            button.setFixedSize(42, 28)

        layout.setContentsMargins(4, 0, 4, 0)
        layout.setSpacing(8)
        layout.setStretchFactor(self._title, 0)
        layout.setAlignment(self._title, Qt.AlignVCenter)
        self._title.setAlignment(Qt.AlignCenter)
        layout.removeWidget(close)

        leading = QHBoxLayout()
        if left_controls is not None:
            leading.addWidget(left_controls, 0, Qt.AlignVCenter)
        leading.addStretch(1)
        layout.insertLayout(0, leading, 1)

        trailing = QHBoxLayout()
        trailing.setSpacing(4)
        trailing.addStretch(1)
        if right_buttons is not None:
            trailing.addWidget(right_buttons, 0, Qt.AlignVCenter)
            trailing.addSpacing(8)
        for button in (self.minimize_button, self.maximize_button, close):
            trailing.addWidget(button, 0, Qt.AlignVCenter)
        layout.addLayout(trailing, 1)

        window.installEventFilter(self)
        self._sync_window_state()

    def _update_title_label(self, title: str) -> None:
        self._title.setAccessibleName(title)
        name, _, version = title.rpartition(" ")
        if not name or not version.startswith("v") or not version[1:2].isdigit():
            self._title.setTextFormat(Qt.TextFormat.PlainText)
            super()._update_title_label(title)
            return

        self._title.setTextFormat(Qt.TextFormat.RichText)
        self._title.setText(
            f"{escape(name)}&nbsp;&nbsp;"
            f'<span style="color:{TEXT_SECONDARY};font-size:9pt;font-weight:400">{escape(version)}</span>'
        )

    def paintEvent(self, event: QPaintEvent) -> None:
        # Keep the caption strip identical to the chat canvas; the QSS rule for
        # this custom QWidget subclass is not applied reliably by Qt.
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(SURFACE_DIALOG))
        super().paintEvent(event)

    def _toggle_maximized(self) -> None:
        if self._dialog.isMaximized():
            self._dialog.showNormal()
        else:
            self._dialog.showMaximized()

    def _sync_window_state(self) -> None:
        maximized = self._dialog.isMaximized()
        icon = QStyle.StandardPixmap.SP_TitleBarNormalButton if maximized else QStyle.StandardPixmap.SP_TitleBarMaxButton
        self.maximize_button.setIcon(self.style().standardIcon(icon))
        label = "Restore window" if maximized else "Maximize window"
        self.maximize_button.setAccessibleName(label)
        self.maximize_button.setToolTip(label)

    def eventFilter(self, watched, event) -> bool:
        if watched is self._dialog and event.type() == QEvent.Type.WindowStateChange:
            self._sync_window_state()
        return False

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = None
            self._toggle_maximized()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class _DialogChromeFilter(QObject):
    def eventFilter(self, watched, event) -> bool:
        # Polish runs after construction and before first display. Changing
        # flags on Show would hide a dialog that is already being displayed.
        if (
            event.type() == QEvent.Type.Polish
            and isinstance(watched, QDialog)
            and watched.isWindow()
            and not watched.windowFlags() & Qt.WindowType.FramelessWindowHint
        ):
            watched.setWindowFlag(Qt.WindowType.FramelessWindowHint)
            watched.setProperty("applicationDialog", True)
            watched.setStyleSheet(build_stylesheet())
            layout = watched.layout()
            if layout is not None and layout.menuBar() is None:
                layout.setMenuBar(_DialogTitleBar(watched))
            if isinstance(watched, QFileDialog):
                watched.setSizeGripEnabled(True)
                _style_file_dialog_navigation(watched)
        return False


def install_dialog_chrome(app: QApplication) -> None:
    """Include static QMessageBox/QFileDialog helpers without replacing their APIs."""
    if getattr(app, "_dialog_chrome_filter", None) is not None:
        return
    app.setAttribute(Qt.ApplicationAttribute.AA_DontUseNativeDialogs)
    event_filter = _DialogChromeFilter(app)
    app.installEventFilter(event_filter)
    app._dialog_chrome_filter = event_filter
