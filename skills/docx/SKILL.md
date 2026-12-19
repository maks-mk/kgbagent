---
name: docx
description: Use this skill whenever the user asks to read, create, edit, format, analyze, convert or check Word documents (.docx, .dotx) — including tables, images, headers/footers, page numbers, table of contents, comments, tracked changes, find-and-replace in a contract or template, and rendering a .docx to check its layout. Русские запросы - Word, ворд, документ docx, договор, шаблон, правки, примечания/комментарии, исправления. Do NOT use for PDF files (use the pdf skill), spreadsheets, presentations or Google Docs.
---

> Derived from Anthropic Skills (`anthropics/skills`, Apache License 2.0) and modified; see `UPSTREAM_ATTRIBUTION.md`.

# Word DOCX Skill

Работай с `.docx` и `.dotx` как с ZIP-пакетами OOXML. Сначала определи операцию и проверь её зависимости. Не устанавливай всё окружение ради простого чтения или правки.

## Обязательный порядок

1. Определи задачу: `read`, `create`, `edit`, `render`, `comments`, `track-changes`, `legacy`, `create-js` или `all`.
2. Проверь зависимости тем же Python, которым запускаешь скрипты:

   ```powershell
   python "<skill-dir>\scripts\check_dependencies.py" --task read
   ```

3. Если не хватает Python-пакетов, поставь только их (с разрешения пользователя, если окружение не изолировано):

   ```powershell
   python "<skill-dir>\scripts\install_dependencies.py" --task create
   ```

   Установщик пропускает уже установленное; в виртуальном окружении ставит в него, иначе — в пользовательскую область. После установки повтори проверку. Внешние программы (LibreOffice, Pandoc, Node.js) автоматически не ставятся.
4. Недоверенный входной файл сначала проверь `scripts/validate_docx.py`; распаковывай только через `scripts/safe_extract_docx.py` (не `extractall()` и не обычный `unzip`).
5. Исходник не трогай: результат пиши в новый файл. Перезапись оригинала — только по явной просьбе и после резервной копии.
6. Результат проверь `scripts/validate_docx.py`; для важных документов дополнительно `scripts/render_docx.py` и просмотр страниц как изображений.

## Скрипты

| Скрипт | Назначение |
|---|---|
| `inspect_docx.py in.docx` | Текст в порядке чтения (абзацы и таблицы, колонтитулы) + отчёт о том, что обычное чтение пропускает: tracked changes, текстовые поля, комментарии, сноски, поля, макросы |
| `replace_text_docx.py in.docx out.docx --old A --new B` | Замена текста, даже если фраза разбита на несколько runs; тело, таблицы, текстовые поля, колонтитулы. Сам проверяет неоднозначность: при нескольких совпадениях требует `--all` или `--count N`. `--dry-run` показывает совпадения |
| `safe_extract_docx.py in.docx dir` | Безопасная распаковка (пути, symlink, размеры, дубликаты) |
| `pack_docx.py dir out.docx [--reference in.docx]` | Сборка ZIP в правильном порядке и сразу проверка; при ошибках файл не сохраняется |
| `validate_docx.py file.docx` | ZIP/CRC, XML, content types, relationships, комментарии, tracked changes, пустые ячейки таблиц, пробелы без `xml:space="preserve"` |
| `render_docx.py file.docx` | DOCX → PDF (LibreOffice, изолированный профиль, таймаут) → PNG-страницы |

## Выбор метода

| Операция | Метод | Зависимости |
|---|---|---|
| Прочитать структуру и текст | `inspect_docx.py` | `python-docx` |
| Создать DOCX | `python-docx` (рецепты в `REFERENCE.md`) | `python-docx` |
| Заменить текст, поправить абзацы/таблицы | `replace_text_docx.py` или `python-docx` | `python-docx` |
| Править сложный исходник с сохранением вёрстки | точечная правка XML: распаковать → изменить → `pack_docx.py` | Python |
| Комментарии | `python-docx` ≥ 1.2 (`Document.add_comment`), иначе прямой OOXML | `python-docx` |
| Tracked changes (`w:ins`/`w:del`) | прямой OOXML, рецепт в `REFERENCE.md` | `python-docx` или Python |
| `.doc` → `.docx` | LibreOffice headless | `soffice` |
| Визуальная проверка | `render_docx.py` | `soffice`, `pypdfium2`, `pillow` |
| Генерация на JavaScript | npm-пакет `docx` — только если Node.js уже есть | Node.js/npm |

## Чтение

Запускай `inspect_docx.py`: он не только печатает текст, но и сообщает, чего в этом тексте нет (удалённый текст из tracked changes, текстовые поля, комментарии, сноски). Передай пользователю существенные предупреждения. Если нужна полнота (юридический текст, комментарии, колонтитулы), изучи нужные части OOXML: `word/document.xml`, `header*.xml`, `footer*.xml`, `footnotes.xml`, `comments.xml`.

## Создание

- Предпочитай `python-docx`. Явно задавай размер страницы, поля, стили, интервалы и ширины таблиц.
- **Язык**: в шаблоне `python-docx` язык по умолчанию `en-US`, и русский текст будет подчёркнут как ошибка. Для русских документов ставь `ru-RU` (рецепт в `REFERENCE.md`).
- Заголовки — только настоящие стили `Heading 1…`; списки — стили `List Bullet`/`List Number`, а не символы `•`; номера страниц и оглавление — поля Word, а не набранный текст.
- Шрифт задавай установленный на целевой системе. Стили заголовков в шаблоне имеют собственный шрифт и цвет: задай их отдельно от `Normal`.
- Поля (`PAGE`, `TOC`) показывают результат только после обновления в Word; LibreOffice при рендере их пересчитывает. Скажи об этом пользователю, если создал оглавление.

## Редактирование

1. Простая замена текста — `replace_text_docx.py`. Сначала `--dry-run`, потом настоящая замена. Скрипт сохраняет форматирование первого run совпадения; совпадения внутри сносок, примечаний и полей он не меняет и сообщит о них.
2. Не заменяй все совпадения автоматически, если фраза может встречаться в разных смыслах: покажи совпадения и уточни.
3. Для договоров, официальных форм и сложной вёрстки правь XML точечно: `safe_extract_docx.py` → минимальная правка → `pack_docx.py --reference исходник.docx` → визуальное сравнение. Не пересериализуй весь `document.xml` без необходимости: можно потерять префиксы, поля и расширения.
4. Присваивание `paragraph.text` стирает форматирование внутри абзаца, гиперссылки и поля. Не используй его для абзацев со смешанным форматированием.
5. Удалять неизвестные части пакета нельзя только потому, что они непонятны.

## Комментарии и отслеживание изменений

- **Комментарии**: если `check_dependencies.py --task comments` пишет, что comments API доступен, используй `Document.add_comment(runs=..., text=..., author=..., initials=...)`. Иначе правь OOXML: нужны `word/comments.xml`, relationship, content type и маркеры `commentRangeStart/End` + `commentReference` с одним id. `validate_docx.py` проверяет согласованность.
- **Tracked changes**: `python-docx` их не создаёт. Используй `w:ins`/`w:del` с уникальным `w:id`, автором и датой; удалённый текст — `w:delText`. Не имитируй правки цветом или зачёркиванием. Если не можешь создать и проверить настоящие ревизии, предложи отдельную версию с пометками и честно скажи, что Track Changes не включён.
- LibreOffice при рендере показывает вставки и удаления вместе; это нормально.

## Визуальная проверка

```powershell
python "<skill-dir>\scripts\render_docx.py" result.docx --outdir rendered --pages 1-5
```

Открой PNG и проверь: обрезанный текст, разрывы страниц, пустые страницы, ширины таблиц, списки, колонтитулы, нумерацию, положение изображений, кириллицу. Это рендер LibreOffice, а не Word: шрифты и разбиение на страницы могут слегка отличаться. Если LibreOffice нет, не утверждай, что файл проверен визуально: выполни только структурную проверку и скажи об этом.

## Безопасность

- Недоверенный DOCX — это архив: не используй `extractall()`; `safe_extract_docx.py` проверяет пути, symlink, число и размер элементов.
- Не выполняй макросы, внешние ссылки, OLE-вложения и встроенный код. `validate_docx.py` предупреждает о `vbaProject.bin`, OLE и внешних relationship.
- XML с DTD/entity-объявлениями считается ошибкой: Word-файлам они не нужны.
- Простая проверка пакета — не полноценная XSD-валидация WordprocessingML; так её и называй.

## Завершение задачи

Сообщи, что изменено, где лежит результат и какая проверка выполнена: структурная (`validate_docx.py`), через `python-docx` или визуальная после рендера. Если что-то из ожидаемого не удалось (поля не обновлены, текст в сносках не заменён, LibreOffice отсутствует), скажи об этом прямо.
