from __future__ import annotations

from PySide6.QtCore import QSettings
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QComboBox, QTabWidget, QWidget


LANGUAGE_KEY = "ui/language"
DEFAULT_LANGUAGE = "en"

# English is the source language so translations can be reversed when switching
# back without rebuilding the widget tree.
_RU = {
    "Settings": "Настройки",
    "Models": "Модели",
    "Advanced": "Дополнительно",
    "Active": "Активна",
    "none": "нет",
    "Close": "Закрыть",
    "Close settings": "Закрыть настройки",
    "Settings tabs": "Вкладки настроек",
    "Switch between model, skills, and advanced settings": "Переключение между настройками моделей, навыков и дополнительными настройками",
    "Models settings": "Настройки моделей",
    "Advanced settings": "Дополнительные настройки",
    "Session memory": "Память сессии",
    "SESSION_SIZE — estimated input context tokens before the agent summarizes older history. Higher values keep more live context; lower values compress sooner.": "SESSION_SIZE — примерное количество токенов контекста до суммаризации старой истории. Большое значение сохраняет больше контекста, малое запускает сжатие раньше.",
    "Session size": "Размер контекста",
    "Adjust SESSION_SIZE from 10k to 256k estimated context tokens": "Изменить SESSION_SIZE от 10k до 256k токенов контекста",
    "LLM API mode": "Режим API языковой модели",
    "LLM_API_MODE — switch between the chat completions API (unchecked) and the responses API (checked) for OpenAI-compatible providers.": "LLM_API_MODE — переключение между Chat Completions API (выключено) и Responses API (включено) для совместимых с OpenAI провайдеров.",
    "Use responses API (LLM_API_MODE=responses)": "Использовать Responses API (LLM_API_MODE=responses)",
    "Enable the responses API; disable to use the chat completions API": "Включить Responses API; выключить для Chat Completions API",
    "API key pool": "Пул API-ключей",
    "Additional settings": "Дополнительные параметры",
    "Save": "Сохранить",
    "Cancel": "Отмена",
    "Name": "Название",
    "Provider": "Провайдер",
    "Model": "Модель",
    "API key": "API-ключ",
    "Base URL": "Базовый URL",
    "Images": "Изображения",
    "Add profile": "Добавить профиль",
    "Delete profile": "Удалить профиль",
    "Duplicate profile": "Дублировать профиль",
    "Search models": "Поиск моделей",
    "No models found": "Модели не найдены",
    "Open Settings": "Открыть настройки",
    "Toggle Sidebar": "Показать или скрыть боковую панель",
    "New Session": "Новая сессия",
    "Toggle Inspector": "Показать или скрыть инспектор",
    "Quit": "Выход",
    "File": "Файл",
    "View": "Вид",
    "Open new project folder": "Открыть папку нового проекта",
    "Select a new working directory for the agent": "Выбрать рабочую папку агента",
    "Show or hide chat history (Ctrl+B)": "Показать или скрыть историю чата (Ctrl+B)",
    "Start a new session (Ctrl+N)": "Начать новую сессию (Ctrl+N)",
    "Show or hide the inspector (Ctrl+I)": "Показать или скрыть инспектор (Ctrl+I)",
    "Agent": "Агент",
    "Inspector": "Инспектор",
    "History": "История",
    "Send": "Отправить",
    "Stop": "Остановить",
    "Attach": "Прикрепить",
    "Working…": "Работает…",
    "Initializing runtime…": "Запуск…",
    "You": "Вы",
    "Thinking": "Думает",
    "Tools": "Инструменты",
    "Reading": "Чтение",
    "Read": "Прочитано",
    "Writing": "Запись",
    "Wrote": "Записано",
    "Editing": "Редактирование",
    "Edited": "Отредактировано",
    "Deleting": "Удаление",
    "Deleted": "Удалено",
    "Listing": "Просмотр содержимого",
    "Listed": "Содержимое просмотрено",
    "Searching": "Ищет",
    "Searched": "Поиск завершён",
    "Finding": "Поиск",
    "Fetching": "Получение",
    "Fetched": "Получено",
    "Crawling": "Обход сайта",
    "Crawled": "Сайт обработан",
    "Downloading": "Скачивание",
    "Downloaded": "Скачано",
    "Running": "Выполнение",
    "Ran": "Выполнено",
    "Preparing": "Подготовка",
    "Preparing file read": "Подготовка к чтению файла",
    "Preparing file write": "Подготовка к записи файла",
    "Preparing edit": "Подготовка к редактированию",
    "Preparing file deletion": "Подготовка к удалению файла",
    "Preparing directory deletion": "Подготовка к удалению папки",
    "Preparing image read": "Подготовка к чтению изображений",
    "Preparing directory listing": "Подготовка к просмотру папки",
    "Preparing search": "Подготовка к поиску",
    "Preparing file search": "Подготовка к поиску файлов",
    "Preparing fetch": "Подготовка к получению данных",
    "Preparing crawl": "Подготовка к обходу сайта",
    "Preparing download": "Подготовка к скачиванию",
    "Preparing command": "Подготовка команды",
    "Preparing skills read": "Подготовка к чтению навыков",
    "Waiting for arguments…": "Ожидание аргументов…",
    "Resolving arguments…": "Обработка аргументов…",
    "Reading file": "Чтение файла",
    "Writing file": "Запись файла",
    "Editing file": "Редактирование файла",
    "Deleting file": "Удаление файла",
    "Deleting directory": "Удаление папки",
    "Reading images": "Чтение изображений",
    "Listing directory": "Просмотр папки",
    "Searching web": "Поиск в интернете",
    "Searching files": "Поиск файлов",
    "Fetching URL": "Получение URL",
    "Fetching content": "Получение содержимого",
    "Running command": "Выполнение команды",
    "Requesting input": "Запрос ввода",
    "Requested input": "Ввод запрошен",
    "Reading images failed": "Не удалось прочитать изображения",
    "Requesting input failed": "Не удалось запросить ввод",
    "Reading failed": "Не удалось прочитать",
    "Writing failed": "Не удалось записать",
    "Editing failed": "Не удалось отредактировать",
    "Deleting failed": "Не удалось удалить",
    "Listing failed": "Не удалось просмотреть",
    "Searching failed": "Не удалось выполнить поиск",
    "Fetching failed": "Не удалось получить данные",
    "Crawling failed": "Не удалось обработать сайт",
    "Downloading failed": "Не удалось скачать",
    "Running failed": "Не удалось выполнить",
    "Tool failed": "Ошибка инструмента",
    "Partially edited": "Отредактировано частично",
    "file": "файл",
    "files": "файлов",
    "image": "изображение",
    "images": "изображений",
    "command": "команда",
    "commands": "команд",
    "tool": "инструмент",
    "tools": "инструментов",
    "Completed": "Завершено",
    "with": "с",
    "errors": "ошибками",
    "Copy": "Копировать",
    "Retry": "Повторить",
    "Search": "Поиск",
    "New project": "Новый проект",
    "Select language": "Язык интерфейса",
    "Interface language": "Язык интерфейса",
    "Run details, tools, and help": "Сведения о запуске, инструменты и справка",
    "Inspector tabs": "Вкладки инспектора",
    "Switch between run details, tools, and help": "Переключение между сведениями о запуске, инструментами и справкой",
    "Run details": "Сведения о запуске",
    "Tools panel": "Панель инструментов",
    "Help content": "Содержимое справки",
    "Run": "Запуск",
    "Help": "Справка",
    "Backend": "Среда выполнения",
    "Session": "Сессия",
    "Thread": "Поток",
    "Approvals": "Подтверждения",
    "MCP On": "MCP включён",
    "MCP Off": "MCP выключен",
    "MCP Error": "Ошибка MCP",
    "Status": "Состояние",
    "Config": "Конфигурация",
    "Applying…": "Применение…",
    "Waiting for the tool runtime to finish reinitializing.": "Ожидание завершения перезапуска среды выполнения инструментов.",
    "Failed to apply": "Не удалось применить",
    "Profiles": "Профили",
    "Search by name, provider, or model": "Поиск по названию, провайдеру или модели",
    "Filter profiles by name, provider, or model": "Фильтровать профили по названию, провайдеру или модели",
    "Profile search": "Поиск профиля",
    "Profile list": "Список профилей",
    "Select a model profile to edit": "Выберите профиль модели для редактирования",
    "New Profile": "Новый профиль",
    "Remove": "Удалить",
    "No profile selected": "Профиль не выбран",
    "Duplicate": "Дублировать",
    "Add a profile to start configuring models.": "Добавьте профиль, чтобы настроить модели.",
    "Enter a model name manually": "Введите название модели вручную",
    "Retry loading models": "Повторить загрузку моделей",
    "Show model list": "Показать список моделей",
    "Skills settings": "Настройки Skills",
    "Available skills": "Доступные Skills",
    "Refresh": "Обновить",
    "Refresh skills": "Обновить Skills",
    "Rescan the skills folder without restarting the agent": "Повторно просканировать папку Skills без перезапуска агента",
    "Enable or disable individual skills, then press Save to apply. After copying a new skill folder containing SKILL.md, press Refresh.": "Включайте или отключайте отдельные Skills, затем нажмите «Сохранить». После копирования новой папки Skills с файлом SKILL.md нажмите «Обновить».",
    "Approval required": "Требуется подтверждение",
    "Protected action review": "Проверка защищённого действия",
    "The agent is paused. Review {count} protected {noun}.": "Агент приостановлен. Проверьте защищённые действия: {count}.",
    "Will affect: {items}": "Затронет: {items}",
    "Details": "Подробности",
    "Approve": "Разрешить",
    "Always allow": "Всегда разрешать",
    "Deny": "Запретить",
}

_EN = {translated: source for source, translated in _RU.items()}


def current_language() -> str:
    value = str(QSettings().value(LANGUAGE_KEY, DEFAULT_LANGUAGE) or DEFAULT_LANGUAGE).lower()
    return value if value in {"en", "ru"} else DEFAULT_LANGUAGE


def set_language(language: str) -> str:
    normalized = str(language or DEFAULT_LANGUAGE).lower()
    if normalized not in {"en", "ru"}:
        normalized = DEFAULT_LANGUAGE
    settings = QSettings()
    settings.setValue(LANGUAGE_KEY, normalized)
    settings.sync()
    return normalized


def translate_text(text: str, language: str) -> str:
    if language == "ru":
        return _RU.get(text, text)
    return _EN.get(text, text)


def apply_language(root: QWidget, language: str) -> None:
    """Translate known UI strings in an existing widget tree in place."""
    if root.windowTitle():
        root.setWindowTitle(translate_text(root.windowTitle(), language))
    for widget in (root, *root.findChildren(QWidget)):
        if isinstance(widget, QComboBox) and widget.objectName() == "UiLanguageComboBox":
            continue
        if hasattr(widget, "text") and hasattr(widget, "setText"):
            text = widget.text()
            translated = translate_text(text, language) if isinstance(text, str) else text
            if translated != text:
                widget.setText(translated)
        for method in ("toolTip", "statusTip", "accessibleName", "accessibleDescription", "placeholderText"):
            getter = getattr(widget, method, None)
            setter = getattr(widget, "set" + method[0].upper() + method[1:], None)
            if getter is None or setter is None:
                continue
            text = getter()
            if isinstance(text, str) and text:
                setter(translate_text(text, language))
        if isinstance(widget, QTabWidget):
            for index in range(widget.count()):
                widget.setTabText(index, translate_text(widget.tabText(index), language))
    for action in root.findChildren(QAction):
        action.setText(translate_text(action.text(), language))
        action.setToolTip(translate_text(action.toolTip(), language))
        action.setStatusTip(translate_text(action.statusTip(), language))
