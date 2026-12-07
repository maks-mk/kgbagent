from __future__ import annotations

from typing import Any

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QScrollArea, QSizePolicy, QToolButton, QVBoxLayout, QWidget

from .foundation import _fa_icon
from .image_preview import ImagePreviewDialog, image_file_name, read_preview_image


def _attachment_tooltip(attachment: dict[str, Any]) -> str:
    file_name = image_file_name(attachment)
    width = int(attachment.get("width") or 0)
    height = int(attachment.get("height") or 0)
    size_bytes = int(attachment.get("size_bytes") or 0)
    tooltip_parts = [file_name]
    if width > 0 and height > 0:
        tooltip_parts.append(f"{width} x {height}")
    if size_bytes > 0:
        tooltip_parts.append(f"{size_bytes // 1024} KB" if size_bytes >= 1024 else f"{size_bytes} B")
    return "\n".join(tooltip_parts)


class ImageAttachmentChipWidget(QFrame):
    remove_requested = Signal(str)

    def __init__(
        self,
        attachment: dict[str, Any],
        *,
        thumb_size: int,
        removable: bool,
        gallery: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.attachment_id = str(attachment.get("id") or "").strip()
        self.setObjectName("ImageAttachmentCard")
        self.setFrameShape(QFrame.NoFrame)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

        shell = QGridLayout(self)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setHorizontalSpacing(0)
        shell.setVerticalSpacing(0)

        self.thumb = QToolButton(self)
        self.thumb.setObjectName("ImageAttachmentThumb")
        self.thumb.setCursor(Qt.PointingHandCursor)
        self.thumb.setFocusPolicy(Qt.StrongFocus)
        self.thumb.setAccessibleName(f"Preview {image_file_name(attachment)}")
        self._set_thumbnail(attachment, thumb_size, gallery=gallery)
        shell.addWidget(self.thumb, 0, 0)

        self.remove_button = QToolButton(self)
        self.remove_button.setObjectName("ImageAttachmentRemoveButton")
        self.remove_button.setAutoRaise(True)
        self.remove_button.setCursor(Qt.PointingHandCursor)
        self.remove_button.setIcon(_fa_icon("fa5s.times", size=10))
        self.remove_button.setToolTip("Remove image")
        self.remove_button.setAccessibleName(f"Remove {image_file_name(attachment)}")
        self.remove_button.setVisible(removable)
        self.remove_button.clicked.connect(self._emit_remove)
        shell.addWidget(self.remove_button, 0, 0, Qt.AlignTop | Qt.AlignRight)

    def _emit_remove(self) -> None:
        if self.attachment_id:
            self.remove_requested.emit(self.attachment_id)

    def _set_thumbnail(self, attachment: dict[str, Any], thumb_size: int, *, gallery: bool) -> None:
        max_width = 160 if gallery else thumb_size
        dpr = self.devicePixelRatioF()
        path = str(attachment.get("path") or "")
        image = read_preview_image(path, thumbnail_edge=round(max_width * dpr))
        tooltip = _attachment_tooltip(attachment)
        width = thumb_size
        if image.isNull():
            self.thumb.setIcon(_fa_icon("fa5s.image", size=20))
            self.thumb.setIconSize(QSize(20, 20))
            tooltip += "\nImage unavailable"
        else:
            fitted = image.size().scaled(QSize(max_width - 4, thumb_size - 4), Qt.KeepAspectRatio)
            fitted = fitted.expandedTo(QSize(1, 1))
            if gallery:
                width = max(42, fitted.width() + 4)
            pixmap = QPixmap.fromImage(image.scaled(fitted * dpr, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            pixmap.setDevicePixelRatio(dpr)
            self.thumb.setIcon(QIcon(pixmap))
            self.thumb.setIconSize(fitted)
        if gallery and path:
            tooltip += f"\n{path}"
        self.thumb.setToolTip(tooltip)
        self.thumb.setFixedSize(width, thumb_size)


class ImageAttachmentStripWidget(QWidget):
    attachment_remove_requested = Signal(str)

    def __init__(
        self, *, thumb_size: int = 52, removable: bool = False, gallery: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._thumb_size = thumb_size
        self._removable = removable
        self._gallery = gallery
        self._attachments: list[dict[str, Any]] = []
        self._chips: list[ImageAttachmentChipWidget] = []

        row = self
        if gallery:
            self.setObjectName("ToolImageGallery")
            self.setAttribute(Qt.WA_StyledBackground)
            self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            shell = QVBoxLayout(self)
            shell.setContentsMargins(8, 3, 0, 4)
            scroll = QScrollArea(self)
            scroll.setObjectName("ImageGalleryScroll")
            scroll.viewport().setObjectName("ImageGalleryViewport")
            scroll.setFrameShape(QFrame.NoFrame)
            scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            scroll.setWidgetResizable(True)
            scroll.setFixedHeight(thumb_size)
            row = QWidget()
            row.setObjectName("ImageGalleryRow")
            scroll.setWidget(row)
            shell.addWidget(scroll)
            scrollbar = scroll.horizontalScrollBar()
            scrollbar.rangeChanged.connect(
                lambda minimum, maximum: scroll.setFixedHeight(
                    thumb_size + (scrollbar.sizeHint().height() if maximum > minimum else 0)
                )
            )

        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self._layout = layout
        self.setVisible(False)

    def set_attachments(self, attachments: list[dict[str, Any]] | None) -> None:
        normalized = [item for item in attachments or [] if isinstance(item, dict)]
        if normalized == self._attachments:
            return
        self._attachments = normalized
        while self._layout.count():
            item = self._layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        self._chips.clear()

        if not normalized:
            self.setVisible(False)
            return

        for index, attachment in enumerate(normalized):
            chip = ImageAttachmentChipWidget(
                attachment,
                thumb_size=self._thumb_size,
                removable=self._removable,
                gallery=self._gallery,
            )
            chip.remove_requested.connect(self.attachment_remove_requested.emit)
            chip.thumb.clicked.connect(lambda _checked=False, index=index: self._open_preview(index))
            self._layout.addWidget(chip, 0, Qt.AlignLeft | Qt.AlignTop)
            self._chips.append(chip)
        self._layout.addStretch(1)
        self.setVisible(True)

    def _open_preview(self, index: int) -> None:
        dialog = ImagePreviewDialog(self._attachments, index, self.window())
        dialog.open()
