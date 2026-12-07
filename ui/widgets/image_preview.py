from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QEvent, QSize, Qt
from PySide6.QtGui import QImage, QImageReader, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import QDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QToolButton, QVBoxLayout, QWidget

from .foundation import ElidedLabel, _fa_icon


def image_file_name(image: dict[str, Any]) -> str:
    return str(image.get("file_name") or Path(str(image.get("path") or "")).name or "Image")


def read_preview_image(path: str, *, thumbnail_edge: int = 0) -> QImage:
    if not path:
        return QImage()
    reader = QImageReader(path)
    reader.setAutoTransform(True)
    if thumbnail_edge:
        size = reader.size()
        if max(size.width(), size.height()) > thumbnail_edge:
            fitted = size.scaled(QSize(thumbnail_edge, thumbnail_edge), Qt.KeepAspectRatio)
            reader.setScaledSize(fitted.expandedTo(QSize(1, 1)))
    return reader.read()


class ImagePreviewDialog(QDialog):
    def __init__(self, images: list[dict[str, Any]], index: int, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("ImagePreviewDialog")
        self.setWindowTitle("Image preview")
        self.setAttribute(Qt.WA_DeleteOnClose)
        self._images = images
        self._index = index
        self._fit = True
        self._pixmap = QPixmap()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 6, 12, 12)
        layout.setSpacing(8)
        controls = QHBoxLayout()
        controls.setSpacing(8)
        layout.addLayout(controls)
        self.file_label = ElidedLabel(self)
        controls.addWidget(self.file_label, 1)

        self.actual_size_button = QPushButton("Actual size", self)
        self.actual_size_button.setToolTip("Show the image at 100%")
        self.actual_size_button.clicked.connect(self._toggle_fit)
        controls.addWidget(self.actual_size_button)
        self.previous_button = self._navigation_button("Previous image", "left", Qt.Key_Left, -1)
        self.next_button = self._navigation_button("Next image", "right", Qt.Key_Right, 1)
        self.position_label = QLabel(self)
        self.position_label.setObjectName("MetaText")
        controls.addWidget(self.previous_button)
        controls.addWidget(self.position_label)
        controls.addWidget(self.next_button)
        if len(images) == 1:
            self.position_label.hide()
            self.previous_button.hide()
            self.next_button.hide()

        self.scroll = QScrollArea(self)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setAlignment(Qt.AlignCenter)
        self.scroll.viewport().setObjectName("ImagePreviewViewport")
        self.scroll.viewport().setAttribute(Qt.WA_StyledBackground)
        self.canvas = QLabel()
        self.canvas.setObjectName("ImagePreviewCanvas")
        self.canvas.setAlignment(Qt.AlignCenter)
        self.canvas.setTextFormat(Qt.PlainText)
        self.scroll.setWidget(self.canvas)
        layout.addWidget(self.scroll, 1)
        self.scroll.viewport().installEventFilter(self)

        available = parent.screen().availableGeometry()
        self.resize(min(1080, int(available.width() * 0.82)), min(760, int(available.height() * 0.82)))
        self.setMinimumSize(310, 220)
        self._load_current()

    def _navigation_button(self, label: str, direction: str, key: Qt.Key, step: int) -> QToolButton:
        button = QToolButton(self)
        button.setIcon(_fa_icon(f"fa5s.chevron-{direction}", size=12))
        button.setToolTip(label)
        button.setAccessibleName(label)
        button.clicked.connect(lambda: self._move(step))
        shortcut = QShortcut(QKeySequence(key), self)
        shortcut.activated.connect(lambda: self._move(step))
        return button

    def _move(self, step: int) -> None:
        index = self._index + step
        if 0 <= index < len(self._images):
            self._index = index
            self._load_current()

    def _load_current(self) -> None:
        image = self._images[self._index]
        name = image_file_name(image)
        self._pixmap = QPixmap.fromImage(read_preview_image(str(image.get("path") or "")))
        label = name
        if not self._pixmap.isNull():
            label = f"{name}  ·  {self._pixmap.width()} × {self._pixmap.height()}"
        self.file_label.set_full_text(label)
        self.canvas.setAccessibleName(name)
        self.position_label.setText(f"{self._index + 1} / {len(self._images)}")
        self.previous_button.setEnabled(self._index > 0)
        self.next_button.setEnabled(self._index + 1 < len(self._images))
        self.actual_size_button.setEnabled(not self._pixmap.isNull())
        self._render_current()
        self.scroll.horizontalScrollBar().setValue(0)
        self.scroll.verticalScrollBar().setValue(0)

    def _toggle_fit(self) -> None:
        self._fit = not self._fit
        self.actual_size_button.setText("Actual size" if self._fit else "Fit to window")
        self.actual_size_button.setToolTip("Show the image at 100%" if self._fit else "Show the whole image")
        self._render_current()

    def _render_current(self) -> None:
        unavailable = self._pixmap.isNull()
        policy = Qt.ScrollBarAlwaysOff if self._fit or unavailable else Qt.ScrollBarAsNeeded
        self.scroll.setHorizontalScrollBarPolicy(policy)
        self.scroll.setVerticalScrollBarPolicy(policy)
        available = self.scroll.viewport().size().expandedTo(QSize(1, 1))
        if unavailable:
            self.canvas.setText("Image unavailable. The file may have moved or been deleted.")
            self.canvas.setWordWrap(True)
            self.canvas.setFixedSize(available)
            return
        dpr = self.devicePixelRatioF()
        pixmap = (
            self._pixmap.scaled(available * dpr, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            if self._fit else QPixmap(self._pixmap)
        )
        pixmap.setDevicePixelRatio(dpr)
        self.canvas.setPixmap(pixmap)
        self.canvas.setFixedSize(pixmap.deviceIndependentSize().toSize().expandedTo(QSize(1, 1)))

    def eventFilter(self, watched, event) -> bool:
        if watched is self.scroll.viewport() and event.type() == QEvent.Resize and (self._fit or self._pixmap.isNull()):
            self._render_current()
        return super().eventFilter(watched, event)
