import asyncio
import json
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from pydantic import ValidationError

from core.nodes.tool_preflight import ToolPreflightMixin
from core.safety_policy import SafetyPolicy
from core.tool_policy import ToolMetadata
from core.tool_results import parse_tool_execution_result
from core.utils import truncate_output
from tools import filesystem
from tools.filesystem_impl import editing
from tools.filesystem_impl.manager import FilesystemManager
from tools.filesystem_impl.pathing import atomic_write_text, count_file_lines, is_binary_path


@pytest.fixture
def workspace():
    root = Path(__file__).resolve().parents[1] / ".tmp_tests"
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="filesystem-regression-", dir=root) as name:
        yield Path(name)


@pytest.fixture
def manager(workspace):
    backend = FilesystemManager(workspace)
    backend.set_policy(SafetyPolicy(max_tool_output=15000, max_read_lines=2000))
    return backend


@pytest.fixture
def tools(manager):
    with mock.patch.object(filesystem, "_get_synced_backend", return_value=manager):
        yield filesystem


@pytest.mark.parametrize("mode", ["exact", "indentation"])
def test_edit_does_not_match_different_internal_whitespace(workspace, mode):
    target = workspace / "sample.py"
    original = b'value = "hello world"\n'
    target.write_bytes(original)
    result = editing.edit_text_file(target, "sample.py", 'value="helloworld"', 'value="changed"', match_mode=mode)
    assert result.startswith("ERROR[VALIDATION]")
    assert target.read_bytes() == original


def test_edit_rejects_invalid_utf8_without_writing(workspace):
    target = workspace / "sample.txt"
    original = b'\xff\nvalue=1\n'
    target.write_bytes(original)
    with mock.patch.object(editing, "atomic_write_text") as write:
        result = editing.edit_text_file(target, "sample.txt", "value=1", "value=2")
    assert "not valid UTF-8" in result
    write.assert_not_called()
    assert target.read_bytes() == original


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_explicit_indentation_preserves_nested_indentation(workspace, newline):
    target = workspace / "sample.py"
    target.write_bytes(newline.join(["def run():", "    if True:", "        old()", "    end()", ""]).encode())
    result = editing.edit_text_file(target, "sample.py", "if True:\n    old()\n", "if True:\n    new()\n", match_mode="indentation")
    assert result.startswith("Success:")
    assert "Explicit indentation" in result
    assert target.read_bytes() == newline.join(["def run():", "    if True:", "        new()", "    end()", ""]).encode()


@pytest.mark.parametrize("old", ["if True:\n  old()", "if True: \n    old()", "if  True:\n    old()"])
def test_indentation_mode_does_not_ignore_relative_or_trailing_whitespace(workspace, old):
    target = workspace / "sample.py"
    original = b"def run():\n    if True:\n        old()\n"
    target.write_bytes(original)
    result = editing.edit_text_file(target, "sample.py", old, "new()", match_mode="indentation")
    assert result.startswith("ERROR[VALIDATION]")
    assert target.read_bytes() == original


@pytest.mark.parametrize("original,old", [
    (b"first()\nsecond()\n", "    first()\nsecond()"),
    (b"\tfirst()\nsecond()\n", "    first()\nsecond()"),
    (b"    first()\n   second()\n", "\tfirst()\n\tsecond()"),
])
def test_indentation_rejects_unrepresentable_relative_dedent(workspace, original, old):
    target = workspace / "sample.py"
    target.write_bytes(original)
    with mock.patch.object(editing, "atomic_write_text") as write:
        result = editing.edit_text_file(target, "sample.py", old, "changed()", match_mode="indentation")
    assert result.startswith("ERROR[VALIDATION]")
    write.assert_not_called()
    assert target.read_bytes() == original


def test_indentation_preserves_tab_nested_and_blank_lines(workspace):
    target = workspace / "sample.py"
    target.write_bytes(b"\tif True:\n\t\told()  \n\t\n")
    result = editing.edit_text_file(
        target, "sample.py", "if True:\n\told()  ", "if True:\n\tnew()  ",
        match_mode="indentation",
    )
    assert result.startswith("Success:")
    assert target.read_bytes() == b"\tif True:\n\t\tnew()  \n\t\n"


def test_indentation_skips_unsafe_candidate_before_valid_block(workspace):
    target = workspace / "sample.py"
    target.write_bytes(b"first()\nsecond()\n\n        first()\n    second()\n")
    result = editing.edit_text_file(
        target, "sample.py", "    first()\nsecond()", "    changed()\nend()",
        match_mode="indentation",
    )
    assert result.startswith("Success:")
    assert target.read_bytes() == b"first()\nsecond()\n\n        changed()\n    end()\n"


def test_indentation_rejects_unrepresentable_replacement(workspace):
    target = workspace / "sample.py"
    original = b"  first()\n  second()\n"
    target.write_bytes(original)
    with mock.patch.object(editing, "atomic_write_text") as write:
        result = editing.edit_text_file(
            target, "sample.py", "first()\nsecond()", "    changed()\nend()",
            match_mode="indentation",
        )
    assert result.startswith("ERROR[VALIDATION]")
    write.assert_not_called()
    assert target.read_bytes() == original


@pytest.mark.parametrize("on_mismatch", ["abort", "skip"])
def test_batch_edits_are_ordered_and_write_once(workspace, on_mismatch):
    target = workspace / "sample.txt"
    original = b"first\nsecond\n"
    target.write_bytes(original)
    operations = [
        {"old_string": "first", "new_string": "intermediate"},
        {"old_string": "intermediate", "new_string": "final"},
        {"old_string": "second\n", "new_string": ""},
    ]
    with mock.patch.object(editing, "atomic_write_text", wraps=atomic_write_text) as write:
        result = editing.edit_text_file(target, "sample.txt", edits=operations, on_mismatch=on_mismatch)
    assert "3 replacement(s)" in result
    write.assert_called_once_with(target, "final\n", expected_content=original)
    assert target.read_bytes() == b"final\n"


@pytest.mark.parametrize("late_edit", [
    {"old_string": "missing", "new_string": "x"},
    {"old_string": "second", "new_string": None},
    {"old_string": "", "new_string": "x"},
    {"old_string": "second", "new_string": "x", "path": "other.txt"},
])
def test_late_invalid_edit_writes_nothing(workspace, late_edit):
    target = workspace / "sample.txt"
    original = b"first\nsecond\n"
    target.write_bytes(original)
    with mock.patch.object(editing, "atomic_write_text") as write:
        result = editing.edit_text_file(target, "sample.txt", edits=[{"old_string": "first", "new_string": "changed"}, late_edit])
    assert result.startswith("ERROR[VALIDATION]")
    write.assert_not_called()
    assert target.read_bytes() == original


def test_skip_commits_matches_on_both_sides_of_failure_and_retries_only_failed_edit(tools, workspace):
    target = workspace / "sample.txt"
    original = b"first\nmiddle\nlast\n"
    target.write_bytes(original)
    operations = [
        {"old_string": "first", "new_string": "first checked"},
        {"old_string": "stale", "new_string": "fixed"},
        {"old_string": "last", "new_string": "end"},
    ]
    with mock.patch.object(editing, "atomic_write_text", wraps=atomic_write_text) as write:
        result = tools.edit_file_tool.invoke({"path": "sample.txt", "edits": operations, "on_mismatch": "skip"})
    write.assert_called_once_with(target, "first checked\nmiddle\nend\n", expected_content=original)
    parsed = parse_tool_execution_result(result)
    assert parsed.error_type == "PARTIAL" and not parsed.retryable
    summary, diff = result.split("\n\nDiff:\n")
    assert "2/3 edits matched. Fix and retry only #2." in summary
    assert "Edit 2: No exact match" in summary
    assert "+first checked" in diff and "+end" in diff and "fixed" not in diff
    retry = tools.edit_file_tool.invoke({"path": "sample.txt", "edits": [dict(operations[1], old_string="middle")]})
    assert retry.startswith("Success:")
    assert target.read_bytes() == b"first checked\nfixed\nend\n"


def test_batch_rebases_stale_context_when_line_changes_are_independent(workspace):
    target = workspace / "sample.txt"
    original = b"header\r\nvalue=1\r\ntail\r\n"
    target.write_bytes(original)
    result = editing.edit_text_file(target, "sample.txt", edits=[
        {"old_string": "header", "new_string": "revised"},
        {"old_string": "header\nvalue=1", "new_string": "header\nvalue=2"},
    ])
    assert result.startswith("Success:")
    assert "safely reconciled with earlier changes" in result
    assert target.read_bytes() == b"revised\r\nvalue=2\r\ntail\r\n"


def test_batch_rebase_keeps_conflicting_changes_atomic(workspace):
    target = workspace / "sample.txt"
    original = b"value=1\n"
    target.write_bytes(original)
    result = editing.edit_text_file(target, "sample.txt", edits=[
        {"old_string": "value=1", "new_string": "value=2"},
        {"old_string": "value=1", "new_string": "value=3"},
    ])
    assert result.startswith("ERROR[VALIDATION]")
    assert "An earlier edit changed the original match" in result
    assert "No changes were written" in result
    assert target.read_bytes() == original


def test_atomic_failure_identifies_target_removed_by_an_earlier_edit(workspace):
    target = workspace / "sample.txt"
    target.write_bytes(b"alpha\n")
    result = editing.edit_text_file(target, "sample.txt", edits=[
        {"old_string": "alpha", "new_string": "beta"},
        {"old_string": "alpha", "new_string": "gamma"},
    ])
    assert "Edit 2/2" in result and "An earlier edit changed the original match" in result
    assert target.read_bytes() == b"alpha\n"


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("add_newline", [False, True])
def test_partial_diff_shows_change_to_final_newline(workspace, newline, add_newline):
    target = workspace / "sample.txt"
    before, after = ("tail", "tail" + newline) if add_newline else ("tail" + newline, "tail")
    target.write_bytes(("head" + newline + before).encode())
    result = editing.edit_text_file(target, "sample.txt", on_mismatch="skip", edits=[
        {"old_string": "missing", "new_string": ""},
        {"old_string": before, "new_string": after},
    ])
    assert result.startswith("ERROR[PARTIAL]")
    diff_text = result.split("\n\nDiff:\n")[1]
    assert "\r" not in diff_text
    diff = diff_text.splitlines()
    unterminated_line = "-tail" if add_newline else "+tail"
    assert diff[diff.index(unterminated_line) + 1] == r"\ No newline at end of file"
    assert target.read_bytes() == ("head" + newline + after).encode()


@pytest.mark.parametrize("matching_edits", [
    [],
    [{"old_string": "end", "new_string": "end"}],
    [{"old_string": "end", "new_string": "temp"}, {"old_string": "temp", "new_string": "end"}],
])
def test_skip_reports_failures_when_net_content_is_unchanged(workspace, matching_edits):
    target = workspace / "sample.txt"
    original = b"repeat repeat end"
    target.write_bytes(original)
    edits = [
        {"old_string": "repeat", "new_string": "one"},
        {"old_string": "missing", "new_string": "two"},
        *matching_edits,
    ]
    with mock.patch.object(editing, "atomic_write_text") as write:
        result = editing.edit_text_file(target, "sample.txt", edits=edits, on_mismatch="skip")
    assert result.startswith("ERROR[VALIDATION]: No changes were written.")
    assert f"{len(matching_edits)}/{len(edits)} edits matched. Fix and retry only #1, #2." in result
    assert "Edit 1: Found 2 identical occurrences" in result
    assert "Edit 2: No exact match" in result
    assert "Diff:" not in result
    write.assert_not_called()
    assert target.read_bytes() == original


@pytest.mark.parametrize("last_edit, expected_error", [
    ({"old_string": "missing", "new_string": "2"}, "invalid JSON"),
    ({"old_string": "   ", "new_string": "2"}, "old_string must be a non-empty string"),
])
def test_skip_still_aborts_on_invalid_json_or_invalid_edit(tools, workspace, last_edit, expected_error):
    target = workspace / "sample.json"
    original = b'{"a": 1}'
    target.write_bytes(original)
    with mock.patch.object(editing, "atomic_write_text") as write:
        result = tools.edit_file_tool.invoke({
            "path": "sample.json", "on_mismatch": "skip",
            "edits": [{"old_string": "1", "new_string": "TEMP"}, last_edit],
        })
    assert result.startswith("ERROR[VALIDATION]")
    assert expected_error in result and "No changes were written" in result
    write.assert_not_called()
    assert target.read_bytes() == original


def test_batch_checks_only_final_json(workspace):
    target = workspace / "sample.json"
    target.write_bytes(b'{"a": 1}')
    result = editing.edit_text_file(target, "sample.json", edits=[
        {"old_string": "1", "new_string": "TEMP"},
        {"old_string": "TEMP", "new_string": "2"},
    ])
    assert result.startswith("Success:")
    assert json.loads(target.read_bytes()) == {"a": 2}
    before = target.read_bytes()
    result = editing.edit_text_file(target, "sample.json", "2", "INVALID")
    assert "invalid JSON" in result
    assert target.read_bytes() == before


@pytest.mark.parametrize("edit_args", [
    {"old_string": "original", "new_string": "ours"},
    {"on_mismatch": "skip", "edits": [
        {"old_string": "original", "new_string": "ours"}, {"old_string": "missing", "new_string": "other"},
    ]},
])
def test_concurrent_change_is_not_overwritten(workspace, edit_args):
    target = workspace / "sample.txt"
    target.write_bytes(b"original")

    def concurrent_write(path, content, **kwargs):
        path.write_bytes(b"external change")
        atomic_write_text(path, content, **kwargs)

    with mock.patch.object(editing, "atomic_write_text", side_effect=concurrent_write):
        result = editing.edit_text_file(target, "sample.txt", **edit_args)
    assert result.startswith("ERROR[VALIDATION]")
    assert "File changed" in result
    assert target.read_bytes() == b"external change"
    assert sorted(path.name for path in workspace.iterdir()) == ["sample.txt"]


def test_edit_preserves_bom_and_untouched_mixed_newlines(workspace):
    target = workspace / "sample.txt"
    original = b"\xef\xbb\xbfhead\r\nvalue=1\ntail\r\n"
    target.write_bytes(original)
    result = editing.edit_text_file(target, "sample.txt", "value=1", "value=2")
    assert result.startswith("Success:")
    assert target.read_bytes() == original.replace(b"value=1", b"value=2")


@pytest.mark.parametrize("mode", ["exact", "indentation"])
def test_edit_preserves_endings_inside_match_with_insertions(workspace, mode):
    target = workspace / "mixed.txt"
    target.write_bytes(b"\xef\xbb\xbfstart\r\n  keep\r\n  old\n  tail\r\nend\n")
    indent = "  " if mode == "exact" else "\t"
    old = f"{indent}keep\n{indent}old\n{indent}tail\n"
    new = f"{indent}keep\n{indent}new\n{indent}added\n{indent}tail\n"
    result = editing.edit_text_file(target, target.name, old, new, match_mode=mode)
    assert result.startswith("Success")
    assert target.read_bytes() == b"\xef\xbb\xbfstart\r\n  keep\r\n  new\n  added\r\n  tail\r\nend\n"


def test_edit_uses_dominant_endings_for_insertion_and_each_match(workspace):
    target = workspace / "mixed.txt"
    target.write_bytes(b"first\r\nold\r\nold\nend\nlast\n")
    editing.edit_text_file(target, target.name, "old\n", "new\n", replace_all=True)
    editing.edit_text_file(target, target.name, "last", "extra\nlast")
    assert target.read_bytes() == b"first\r\nnew\r\nnew\nend\nextra\nlast\n"


def test_edit_line_ending_only_requires_literal_match(workspace):
    target = workspace / "mixed.txt"
    target.write_bytes(b"a\r\na\n")
    result = editing.edit_text_file(target, target.name, "a\n", "a\r\n")
    assert result.startswith("Success")
    assert target.read_bytes() == b"a\r\na\r\n"
    assert editing.edit_text_file(target, target.name, "a\n", "a\r\n").startswith("ERROR")
    assert target.read_bytes() == b"a\r\na\r\n"


def test_edit_never_splits_crlf_on_leading_lf(manager, workspace):
    target = workspace / "mixed.txt"
    target.write_bytes(b"a\r\nb\nc")
    assert manager.edit_file(target.name, "\nb", "\r\nb").startswith("ERROR")
    assert manager.edit_file(target.name, "\nc", "\r\nc").startswith("Success")
    assert target.read_bytes() == b"a\r\nb\r\nc"


def test_identical_typographic_arguments_cannot_normalize_content(manager, workspace):
    target = workspace / "quotes.txt"
    target.write_bytes("a—b".encode())
    result = manager.edit_file(target.name, "a-b", "a-b", match_mode="typographic")
    assert result.startswith("ERROR")
    assert target.read_bytes() == "a—b".encode()


def test_typographic_edit_is_opt_in_and_prefers_exact_matches(tools, workspace):
    target = workspace / "quotes.txt"
    target.write_bytes('“one” — two\r\n"one" - two\n'.encode())
    payload = {"path": target.name, "old_string": '"one" - two', "new_string": "literal"}
    result = tools.edit_file_tool.invoke({**payload, "match_mode": "typographic"})
    assert result.startswith("Success") and "Warning" not in result
    assert target.read_bytes() == '“one” — two\r\nliteral\n'.encode()
    assert tools.edit_file_tool.invoke(payload).startswith("ERROR")
    result = tools.edit_file_tool.invoke({"path": target.name, "edits": [{
        "old_string": payload["old_string"], "new_string": "changed", "match_mode": "typographic",
    }]})
    assert "Warning" in result and "typographic" in result
    assert target.read_bytes() == b"changed\r\nliteral\n"


def test_typographic_match_checks_uniqueness_and_whole_line_trailing_spaces(manager, workspace):
    target = workspace / "quotes.txt"
    original = "  it’s\u00a0ok  \r\n  it‘s ok\t\n  it's  ok \n".encode()
    target.write_bytes(original)
    args = (target.name, "  it's ok\n", "  done\n")
    assert manager.edit_file(*args, match_mode="typographic").startswith("ERROR")
    assert target.read_bytes() == original
    result = manager.edit_file(*args, match_mode="typographic", replace_all=True)
    assert "2 replacement(s)" in result
    assert target.read_bytes() == b"  done\r\n  done\n  it's  ok \n"


def test_edit_miss_reports_already_applied_without_writing(manager, workspace):
    target = workspace / "code.txt"
    target.write_bytes(b"unique replacement already present\r\n")
    result = manager.edit_file(target.name, "missing", "unique replacement already present\n")
    assert result.startswith("ERROR") and "already applied" in result
    assert target.read_bytes() == b"unique replacement already present\r\n"


def test_edit_rejects_nul_content(manager, workspace):
    target = workspace / "data.txt"
    target.write_bytes(b"old\x00text")
    assert manager.edit_file(target.name, "old", "new").startswith("ERROR")
    assert target.read_bytes() == b"old\x00text"


def test_repeated_matches_need_replace_all(workspace):
    target = workspace / "sample.txt"
    target.write_bytes(b"same same")
    result = editing.edit_text_file(target, "sample.txt", "same", "new")
    assert result.startswith("ERROR[VALIDATION]")
    assert target.read_bytes() == b"same same"
    result = editing.edit_text_file(target, "sample.txt", "same", "new", replace_all=True)
    assert "2 replacement(s)" in result
    assert target.read_bytes() == b"new new"


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
@pytest.mark.parametrize("replace_all", [False, True])
def test_exact_match_starting_with_newline(workspace, newline, replace_all):
    target = workspace / "sample.txt"
    original = b"head" + newline + b"old"
    if replace_all:
        original += newline + b"old"
    target.write_bytes(original)
    result = editing.edit_text_file(
        target, "sample.txt", "\nold", "\nnew", replace_all=replace_all,
    )
    assert result.startswith("Success:")
    assert target.read_bytes() == original.replace(b"old", b"new")


@pytest.mark.parametrize("replace_all", [False, True])
def test_overlapping_exact_matches_are_rejected(workspace, replace_all):
    target = workspace / "sample.txt"
    target.write_bytes(b"aaa")
    result = editing.edit_text_file(target, "sample.txt", "aa", "b", replace_all=replace_all)
    assert result.startswith("ERROR[VALIDATION]")
    assert target.read_bytes() == b"aaa"


def test_numbered_read_can_be_edited(tools, workspace):
    target = workspace / "sample.py"
    target.write_bytes(b"def run():\n    old()\n")
    result = tools.edit_file_tool.invoke({"path": "sample.py", "edits": [{
        "old_string": "     1  def run():\n     2      old()",
        "new_string": "     1  def run():\n     2      new()",
    }]})
    assert "line-number prefixes were removed" in result
    assert target.read_bytes() == b"def run():\n    new()\n"


@pytest.mark.parametrize("original,replacement", [
    ("1  old\n", "2  new\n"),
    ("     1  old()\n", "     2  new()\n"),
    ("42  old\nplain\n", "43  new\nplain\n"),
])
def test_literal_numbered_text_is_matched_before_prefix_stripping(workspace, original, replacement):
    target = workspace / "sample.txt"
    target.write_bytes(original.encode())
    result = editing.edit_text_file(target, "sample.txt", original, replacement)
    assert result.startswith("Success:")
    assert "line-number prefixes" not in result
    assert target.read_bytes() == replacement.encode()


@pytest.mark.parametrize("replacement", ["123  value\nplain\n", "     1  literal\n", "1  first\n2  second\n"])
def test_plain_edit_preserves_numeric_replacement(workspace, replacement):
    target = workspace / "sample.txt"
    target.write_bytes(b"old\n")
    result = editing.edit_text_file(target, "sample.txt", "old\n", replacement)
    assert result.startswith("Success:")
    assert "line-number prefixes" not in result
    assert target.read_bytes() == replacement.encode()


def test_literal_numbered_match_is_not_confused_with_unnumbered_occurrence(workspace):
    target = workspace / "sample.txt"
    target.write_bytes(b"     1  old()\nold()\n")
    result = editing.edit_text_file(target, "sample.txt", "     1  old()", "changed()")
    assert result.startswith("Success:")
    assert target.read_bytes() == b"changed()\nold()\n"


@pytest.mark.parametrize("old", [
    "1  old()\n2  next()\n",
    "     1  old()\n     3  next()\n",
    "     1  old()\nnext()\n",
    "     1\t\told()\n     2\t\tnext()\n",
])
def test_incomplete_or_nonstandard_numbering_is_not_stripped(workspace, old):
    target = workspace / "sample.txt"
    original = b"old()\nnext()\n"
    target.write_bytes(original)
    with mock.patch.object(editing, "atomic_write_text") as write:
        result = editing.edit_text_file(target, "sample.txt", old, "changed()\n")
    assert result.startswith("ERROR[VALIDATION]")
    write.assert_not_called()
    assert target.read_bytes() == original


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_numbered_read_preserves_blank_lines_and_plain_replacement(workspace, newline):
    target = workspace / "sample.txt"
    target.write_bytes(newline.join(["head", "old()", "", "next()", ""]).encode())
    result = editing.edit_text_file(
        target, "sample.txt", newline.join(["     2  old()", "     3  ", "     4  next()", ""]),
        "123  literal\n\nchanged()\n",
    )
    assert result.startswith("Success:")
    assert "line-number prefixes were removed" in result
    assert target.read_bytes() == newline.join(["head", "123  literal", "", "changed()", ""]).encode()


@pytest.mark.parametrize("mode", ["exact", "indentation"])
@pytest.mark.parametrize("actual,requested", [
    ('value = "hello world"', 'value="helloworld"'),
    ("\told()  ", "\told()"),
])
def test_match_failure_reports_whitespace_difference_without_writing(workspace, mode, actual, requested):
    target = workspace / "sample.py"
    original = ("head\r\n" + actual + "\r\n").encode()
    target.write_bytes(original)
    with mock.patch.object(editing, "atomic_write_text") as write:
        result = editing.edit_text_file(target, "sample.py", requested + "\n", "changed()\n", match_mode=mode)
    assert result.startswith("ERROR[VALIDATION]")
    assert "Possible target starts at line 2" in result
    assert repr(requested) in result
    assert repr(actual) in result
    assert "show_line_numbers=false" in result
    write.assert_not_called()
    assert target.read_bytes() == original


def test_match_failure_reports_leading_indentation_without_enabling_fallback(workspace):
    target = workspace / "sample.py"
    original = b"def run():\n\tif True:\n\t\told()\n"
    target.write_bytes(original)
    result = editing.edit_text_file(target, "sample.py", "if True:\n\told()\n", "changed()\n")
    assert result.startswith("ERROR[VALIDATION]")
    assert "Possible target starts at line 2" in result
    assert repr("\tif True:") in result
    assert target.read_bytes() == original


def test_match_failure_explains_missing_final_newline(workspace):
    target = workspace / "sample.txt"
    target.write_bytes(b"old()")
    result = editing.edit_text_file(target, "sample.txt", "old()\n", "new()\n")
    assert result.startswith("ERROR[VALIDATION]")
    assert "file=<EOF>" in result
    assert "possibly a missing final newline" in result
    assert target.read_bytes() == b"old()"


def test_match_failure_does_not_choose_between_similar_blocks(workspace):
    target = workspace / "sample.py"
    original = b"    old()\n    old()\n"
    target.write_bytes(original)
    result = editing.edit_text_file(target, "sample.py", "old()\n\n", "new()\n")
    assert result.startswith("ERROR[VALIDATION]")
    assert "Possible target blocks start at lines 1, 2" in result
    assert target.read_bytes() == original


@pytest.mark.parametrize("replace_all", [False, True])
def test_numbered_read_still_requires_unique_match_or_replace_all(workspace, replace_all):
    target = workspace / "sample.txt"
    original = b"old()\nold()\n"
    target.write_bytes(original)
    result = editing.edit_text_file(
        target, "sample.txt", "     1  old()", "     1  new()", replace_all=replace_all,
    )
    if replace_all:
        assert "2 replacement(s)" in result
        assert target.read_bytes() == b"new()\nnew()\n"
    else:
        assert result.startswith("ERROR[VALIDATION]")
        assert "2 identical occurrences" in result
        assert target.read_bytes() == original


def test_stale_block_hint_shows_changed_code_without_applying_it(workspace):
    target = workspace / "sample.py"
    original = b"# header\ndef calculate_total():\n    return 2\n"
    target.write_bytes(original)
    result = editing.edit_text_file(
        target, "sample.py", "def calculate_total():\n    return 1\n", "def calculate_total():\n    return 3\n",
    )
    assert result.startswith("ERROR[VALIDATION]")
    assert "Possible target starts at line 2" in result
    assert "First differing line 3" in result
    assert "old_string='    return 1'; file='    return 2'" in result
    assert target.read_bytes() == original


def test_stale_longest_line_uses_another_anchor_without_writing(workspace):
    target = workspace / "sample.py"
    original = b"# header\ndef run():\n    return calculate_total(current_values)\n"
    target.write_bytes(original)
    with mock.patch.object(editing, "atomic_write_text") as write:
        result = editing.edit_text_file(
            target, "sample.py", "def run():\n    return calculate_total(stale_values)\n", "def run():\n    return 0\n",
        )
    assert result.startswith("ERROR[VALIDATION]")
    assert "Possible target starts at line 2" in result
    assert "First differing line 3" in result
    assert "stale_values" in result and "current_values" in result
    write.assert_not_called()
    assert target.read_bytes() == original


def test_stale_first_line_uses_later_anchor_without_writing(workspace):
    target = workspace / "sample.py"
    original = b"# header\ndef renamed_function():\n    return 1\n"
    target.write_bytes(original)
    with mock.patch.object(editing, "atomic_write_text") as write:
        result = editing.edit_text_file(
            target, "sample.py", "def original_function():\n    return 1\n", "def new_function():\n    return 2\n",
        )
    assert "Possible target starts at line 2" in result
    assert "First differing line 2" in result
    assert "original_function" in result and "renamed_function" in result
    write.assert_not_called()
    assert target.read_bytes() == original


@pytest.mark.parametrize("mode", ["exact", "indentation"])
@pytest.mark.parametrize("actual,requested,column,expected_character,actual_character", [
    ("\told()", " old()", 1, "' ' (U+0020)", "'\\t' (U+0009)"),
    ("old()  ", "old()", 6, "<end of line>", "' ' (U+0020)"),
    ("value = 1", "value=1", 6, "'=' (U+003D)", "' ' (U+0020)"),
    ("value = '\u00a0'", "value = ' '", 10, "' ' (U+0020)", "'\\xa0' (U+00A0)"),
    ("value = '\u200b'", "value = ''", 10, "\"'\" (U+0027)", "'\\u200b' (U+200B)"),
])
def test_match_failure_identifies_first_differing_character(
    workspace, mode, actual, requested, column, expected_character, actual_character,
):
    target = workspace / "sample.py"
    original = (actual + "\n# unchanged context\n").encode("utf-8")
    target.write_bytes(original)
    with mock.patch.object(editing, "atomic_write_text") as write:
        result = editing.edit_text_file(
            target, "sample.py", requested + "\n# unchanged context\n", "changed()\n", match_mode=mode,
        )
    assert result.startswith("ERROR[VALIDATION]")
    assert f"First differing column {column}: old_string={expected_character}; file={actual_character}" in result
    write.assert_not_called()
    assert target.read_bytes() == original


def test_long_line_preview_centers_on_difference(workspace):
    target = workspace / "sample.txt"
    prefix = "x" * 10000
    original = (prefix + "CURRENT\nanchor\n").encode()
    target.write_bytes(original)
    with mock.patch.object(editing, "atomic_write_text") as write:
        result = editing.edit_text_file(target, "sample.txt", prefix + "STALE\nanchor\n", "new\n")
    assert "First differing column 10001" in result
    assert "STALE" in result and "CURRENT" in result
    assert len(result) < 1500
    write.assert_not_called()
    assert target.read_bytes() == original


def test_fallback_anchor_keeps_ambiguous_locations_bounded(workspace):
    target = workspace / "sample.py"
    original = b"".join(f"def run():\n    return value_{i}\n".encode() for i in range(10))
    target.write_bytes(original)
    with mock.patch.object(editing, "atomic_write_text") as write:
        result = editing.edit_text_file(target, "sample.py", "def run():\n    return stale_value\n", "changed()\n")
    assert "Possible target blocks start at lines 1, 3, 5 (up to 3 shown)" in result
    assert "no block was selected" in result
    assert result.count("Near line ") == 3
    for i in range(3):
        assert f"found '    return value_{i}'" in result
    assert "First differing" not in result
    write.assert_not_called()
    assert target.read_bytes() == original


def test_missing_anchor_requests_reread_without_inventing_a_location(workspace):
    target = workspace / "sample.txt"
    target.write_bytes(b"unrelated text\n")
    result = editing.edit_text_file(target, "sample.txt", "missing text\n", "new text\n")
    assert result.startswith("ERROR[VALIDATION]")
    assert "show_line_numbers=false" in result
    assert "Possible target" not in result
    assert target.read_bytes() == b"unrelated text\n"


def test_match_failure_diagnostics_are_bounded(workspace):
    target = workspace / "sample.txt"
    original = ("head\n" + "x" * 10000 + "  \n").encode()
    target.write_bytes(original)
    result = editing.edit_text_file(target, "sample.txt", "x" * 10000 + "\n", "new\n")
    assert result.startswith("ERROR[VALIDATION]")
    assert "Possible target starts at line 2" in result
    assert len(result) < 1500
    assert target.read_bytes() == original


def test_batch_mismatch_detects_overlapping_edits_even_with_shared_lines(workspace):
    target = workspace / "sample.py"
    original = b"def a():\r\n    return compute_result()\r\ndef b():\r\n    return compute_result()\r\n"
    target.write_bytes(original)
    result = editing.edit_text_file(target, target.name, edits=[
        {"old_string": "def b():", "new_string": "def c():"},
        {"old_string": "def b():\n    return compute_result()", "new_string": "changed"},
    ])
    assert "An earlier edit changed the original match" in result
    assert "Possible starts" not in result
    assert target.read_bytes() == original


def test_stale_batch_uses_distinctive_line_over_long_repeated_line(workspace):
    target = workspace / "sample.py"
    original = b"def a():\n    log_current_state()\n    first()\ndef b():\n    log_current_state()\n    second()\n"
    target.write_bytes(original)
    result = editing.edit_text_file(target, target.name, edits=[
        {"old_string": "def b():\n    log_current_state()\n    stale()", "new_string": "changed"},
    ])
    assert "line 6, column 6" in result and "found '    second()'" in result
    assert target.read_bytes() == original


def test_batch_stale_tied_blocks_show_bounded_differences(workspace):
    target = workspace / "sample.py"
    original = b"log_current_state()\nfirst()\nlog_current_state()\nsecond()\n"
    target.write_bytes(original)
    result = editing.edit_text_file(target, target.name, edits=[
        {"old_string": "log_current_state()\nstale()", "new_string": "changed"},
    ])
    assert "Possible starts at lines 1, 3" in result
    assert "first()" in result and "second()" in result and len(result) < 600
    assert target.read_bytes() == original


def test_late_match_failure_diagnostics_describe_unwritten_batch_state(tools, workspace):
    target = workspace / "sample.py"
    original = b"first()\n    old()\n"
    target.write_bytes(original)
    with mock.patch.object(editing, "atomic_write_text") as write:
        result = tools.edit_file_tool.invoke({"path": "sample.py", "edits": [
            {"old_string": "first()", "new_string": "first()\ninserted()"},
            {"old_string": "old()", "new_string": "staged()"},
            {"old_string": "inserted()\n    wrong()", "new_string": "changed()\n"},
        ]})
    assert result.startswith("ERROR[VALIDATION]: Edit 3/3")
    assert "line 3, column 5" in result and "found '    staged()'" in result
    assert "after preceding edits in memory" in result
    assert "No changes were written" in result
    assert "Retry the full batch" in result and len(result) < 250
    write.assert_not_called()
    assert target.read_bytes() == original


@pytest.mark.parametrize("alias", ["old_text", "search_text", "from", "from_"])
def test_nested_edit_aliases(tools, workspace, alias):
    target = workspace / "sample.txt"
    target.write_bytes(b"old")
    result = tools.edit_file_tool.invoke({"file_path": "sample.txt", "edits": [{alias: "old", "new_text": "new"}]})
    assert result.startswith("Success:")
    assert target.read_bytes() == b"new"


def test_single_and_batch_read_aliases(tools, workspace):
    (workspace / "sample.txt").write_bytes(b"first\nsecond\nthird\n")
    assert tools.read_file_tool.invoke({"file_path": "sample.txt"}).startswith("first\nsecond\nthird")
    result = tools.read_file_tool.invoke({"requests": [{"filepath": "sample.txt", "offset": 1, "limit": 1, "show_line_numbers": True}]})
    assert "     2  second" in result
    assert "lines=2-2 of 3" in result
    assert 'offset=2' in result
    assert "status=OK" in result and "Range complete" in result
    assert "To continue:" not in result


@pytest.mark.parametrize("separator", [b"\n", b"\r", b"\r\n"])
@pytest.mark.parametrize("trailing", [False, True])
def test_read_newlines_and_continuation(manager, workspace, separator, trailing):
    target = workspace / "sample.txt"
    target.write_bytes(separator.join([b"first", b"second", b"third"]) + (separator if trailing else b""))
    assert count_file_lines(target) == 3
    result = manager.read_file("sample.txt", limit=1, show_line_numbers=True)
    assert "     1  first" in result
    assert "of 3" in result and "offset=1" in result
    result = manager.read_file("sample.txt", offset=1, show_line_numbers=True)
    assert result.startswith("     2  second\n     3  third")
    assert "[EOF] Lines 2-3 of 3" in result
    result = manager.read_files([{"path": "sample.txt", "offset": 1, "limit": 1}])
    assert "lines=2-2 of 3" in result and "offset=2" in result


@pytest.mark.parametrize("prefix_size", [65534, 65535, 65536])
def test_line_count_normalizes_crlf_across_chunk_boundary(workspace, prefix_size):
    target = workspace / "sample.txt"
    target.write_bytes(b"x" * prefix_size + b"\r\nsecond\rthird\n")
    assert count_file_lines(target) == 3


@pytest.mark.parametrize("separator", [b"\n", b"\r", b"\r\n"])
def test_read_blank_lines_preserves_offsets(manager, workspace, separator):
    target = workspace / "sample.txt"
    target.write_bytes(separator * 2 + b"last")
    assert count_file_lines(target) == 3
    result = manager.read_file("sample.txt", limit=2, show_line_numbers=True)
    assert result.startswith("     1  \n     2  ")
    assert "offset=2" in result
    assert manager.read_file("sample.txt", offset=2).startswith("last")


def test_read_multibyte_utf8_across_chunk_boundary(manager, workspace):
    text = "x" * 65535 + "Привет\nlast"
    target = workspace / "sample.txt"
    target.write_bytes(text.encode("utf-8"))
    assert count_file_lines(target) == 2
    assert manager.read_file("sample.txt", offset=1).startswith("last")


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("prefix_size", [9000, 70000])
def test_read_rejects_late_binary_content(manager, workspace, batch, prefix_size):
    (workspace / "sample.txt").write_bytes(b"first\n" + b"x" * prefix_size + b"\x00")
    result = manager.read_files([{"path": "sample.txt", "limit": 1}]) if batch else manager.read_file("sample.txt", limit=1)
    assert result.startswith("ERROR[VALIDATION]")
    assert "NUL bytes" in result


@pytest.mark.parametrize("batch", [False, True])
def test_read_svg_as_text(manager, workspace, batch):
    text = '<svg xmlns="http://www.w3.org/2000/svg"><text>hello</text></svg>'
    (workspace / "sample.svg").write_bytes(text.encode())
    result = manager.read_files([{"path": "sample.svg"}]) if batch else manager.read_file("sample.svg")
    assert text in result
    assert not result.startswith("ERROR")


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("data", [b"\xff\ntext", b"text\n" + b"a" * 9000 + b"\xff", b"text\n" + b"a" * 70000 + b"\xff", "Привет".encode("cp1251")], ids=["invalid-first-line", "invalid-later-line", "invalid-later-chunk", "cp1251"])
def test_read_invalid_utf8_is_explicit_error(manager, workspace, batch, data):
    (workspace / "sample.txt").write_bytes(data)
    result = manager.read_files([{"path": "sample.txt", "limit": 1}]) if batch else manager.read_file("sample.txt", limit=1)
    assert result.startswith("ERROR[VALIDATION]")
    assert "not valid UTF-8" in result
    assert "\ufffd" not in result


def test_binary_detection_refreshes_after_rewrite(manager, workspace):
    target = workspace / "sample.unknown"
    target.write_bytes(b"\x00binary")
    assert is_binary_path(str(target))
    target.write_bytes(b"text")
    assert manager.read_file("sample.unknown") == "text"
    target.write_bytes(b"\x00binary")
    assert manager.read_file("sample.unknown").startswith("ERROR[VALIDATION]")


def test_binary_content_with_text_extension_is_rejected(manager, workspace):
    (workspace / "sample.txt").write_bytes(b"\x00binary")
    assert manager.read_file("sample.txt").startswith("ERROR[VALIDATION]")


@pytest.mark.parametrize("budget", [100, 500, 5000])
@pytest.mark.parametrize("numbered", [False, True])
def test_single_read_keeps_metadata_within_budget(manager, workspace, budget, numbered):
    manager.set_policy(SafetyPolicy(max_tool_output=budget))
    (workspace / "sample.txt").write_bytes(b"x" * 20000 + b"\nnext\n")
    result = manager.read_file("sample.txt", show_line_numbers=numbered)
    assert len(result) <= budget
    if budget == 100:
        assert result.startswith("ERROR[LIMIT_EXCEEDED]")
    else:
        assert "[TRUNCATED LINE]" in result
        assert "To continue:" in result and "offset=1" in result
        assert "[EOF]" not in result


@pytest.mark.parametrize("batch", [False, True])
def test_long_line_size_excludes_number_prefix_and_counts_unicode(manager, workspace, batch):
    manager.set_policy(SafetyPolicy(max_tool_output=1000))
    (workspace / "long.txt").write_bytes(("first\r\n" + "я" * 5000 + "\r\nnext").encode())
    request = {"path": "long.txt", "offset": 1, "show_line_numbers": True}
    result = manager.read_files([request]) if batch else manager.read_file(**request)
    assert "[TRUNCATED LINE]" in result and "5000 chars" in result
    assert "offset=2" in result and len(result) <= 1000


def test_directory_pages_use_read_offsets_and_shared_budget(tools, workspace):
    (workspace / "z-dir").mkdir()
    for name in ("b.txt", "A.txt", ".hidden"):
        (workspace / name).write_bytes(b"line one\nline two")
    page = tools.read_file_tool.invoke({"path": ".", "limit": 2})
    assert "[DIR] z-dir\n[FILE] A.txt" in page and "offset=2" in page
    assert "b.txt" not in page and ".hidden" not in page
    result = tools.read_file_tool.invoke({"limit": 2, "requests": [
        {"path": ".", "offset": 2, "show_line_numbers": True}, {"path": "A.txt"},
    ]})
    assert "     3  [FILE] b.txt" in result and "line one" in result and "line two" not in result
    assert "[FILE] A.txt" not in result and ".hidden" not in result
    assert "empty directory" in tools.read_file_tool.invoke({"path": "z-dir"}).lower()
    assert tools.read_file_tool.invoke({"path": ".", "offset": 3}).startswith("ERROR[VALIDATION]")


def test_missing_path_suggestions_are_bounded_and_do_not_read_alternatives(manager, workspace):
    folder = workspace / "sources"
    folder.mkdir()
    for name in ["config1.py", "config2.py", "config3.py", "config4.py", ".config.py"]:
        (folder / name).write_bytes(b"file contents")
    result = manager.read_file("sources/config.py")
    assert result.startswith("ERROR[NOT_FOUND]") and "Did you mean" in result
    assert len(re.findall(r"config[1-4]\.py", result)) == 3
    assert "file contents" not in result and ".config.py" not in result
    result = manager.read_files([{"path": "sorces/config.py"}, {"path": "sources/config1.py"}])
    assert "Did you mean" in result and "sources" in result.split("--- End request 1")[0]
    assert "status=OK" in result
    assert "Did you mean" not in manager.read_file("../outside/config.py")


def test_single_read_truncates_at_complete_line_boundary(manager, workspace):
    manager.set_policy(SafetyPolicy(max_tool_output=500))
    (workspace / "sample.txt").write_bytes(("a" * 100 + "\n").encode() * 10)
    result = manager.read_file("sample.txt")
    content = result.split("\n\n[TRUNCATED]", 1)[0]
    assert all(line == "a" * 100 for line in content.split("\n"))
    assert f"offset={len(content.splitlines())}" in result
    assert "[TRUNCATED LINE]" not in result
    assert len(result) <= 500


def test_last_truncated_line_does_not_report_eof(manager, workspace):
    manager.set_policy(SafetyPolicy(max_tool_output=500))
    (workspace / "sample.txt").write_bytes(b"x" * 20000)
    result = manager.read_file("sample.txt", show_line_numbers=True)
    assert "[TRUNCATED LINE]" in result
    assert "[EOF]" not in result
    assert len(result) <= 500


def test_small_complete_file_needs_no_metadata_reserve(manager, workspace):
    manager.set_policy(SafetyPolicy(max_tool_output=5))
    (workspace / "sample.txt").write_bytes(b"hello")
    assert manager.read_file("sample.txt") == "hello"


def test_single_read_errors_fit_budget(manager, workspace):
    manager.set_policy(SafetyPolicy(max_tool_output=100))
    result = manager.read_file("x" * 150 + ".txt")
    assert result.startswith("ERROR[NOT_FOUND]")
    assert len(result) <= 100


def test_line_count_io_error_is_not_an_empty_file(manager, workspace):
    (workspace / "sample.txt").write_bytes(b"text")
    with mock.patch.object(FilesystemManager, "_count_lines", side_effect=OSError("cannot read")):
        result = manager.read_file("sample.txt")
    assert result.startswith("ERROR[EXECUTION]")


@pytest.mark.parametrize("budget", [-1, 0, 5, 100])
def test_truncation_marker_is_included_in_budget(budget):
    result = truncate_output("x" * 200, budget, source="read_file")
    assert len(result) <= max(0, budget)
    if budget == 100:
        assert "[TRUNCATED from 200 chars | source=read_file]" in result


def test_tiny_truncation_preserves_error_prefix():
    text = "ERROR[LIMIT_EXCEEDED]: " + "x" * 200
    result = truncate_output(text, 32, source="read_file")
    assert result == text[:32]


@pytest.mark.parametrize("budget", [0, 5, 32, 100])
@pytest.mark.parametrize("requests,limit", [
    ([{"path": "sample.txt"}], 2000),
    ([], 2000),
    ([{"path": "sample.txt"}], 0),
    ([{}], 2000),
    ([{"path": "sample.txt", "unexpected": True}], 2000),
    ([None], 2000),
])
def test_batch_errors_fit_small_budget(manager, workspace, budget, requests, limit):
    manager.set_policy(SafetyPolicy(max_tool_output=budget))
    (workspace / "sample.txt").write_bytes(b"text")
    result = manager.read_files(requests, limit=limit)
    assert len(result) <= budget
    if budget >= 32:
        assert result.startswith("ERROR[")


def test_batch_top_level_limit_is_shared(tools, workspace):
    (workspace / "sample.txt").write_bytes(b"a\nb\nc\nd\ne\nf\n")
    result = tools.read_file_tool.invoke({"limit": 4, "requests": [{"path": "sample.txt"}] * 2})
    assert not result.startswith("ERROR")
    ranges = re.findall(r"lines=(\d+)-(\d+) of", result)
    assert len(ranges) == 2
    assert sum(int(end) - int(start) + 1 for start, end in ranges) == 4
    assert result.count("To continue:") == 2


@pytest.mark.parametrize("method", ["invoke", "ainvoke"])
def test_batch_read_accepts_redundant_top_level_numbering(tools, manager, workspace, method):
    (workspace / "src").mkdir()
    (workspace / "src/agent.rs").write_bytes(b"line\n" * 1600)
    (workspace / "build.rs").write_bytes(b"build\n" * 40)
    (workspace / ".gitignore").write_bytes(b"target/\n" * 40)
    requests = [
        {"path": "src/agent.rs", "offset": 195, "limit": 250, "show_line_numbers": True},
        {"path": "src/agent.rs", "offset": 473, "limit": 350, "show_line_numbers": True},
        {"path": "src/agent.rs", "offset": 884, "limit": 325, "show_line_numbers": True},
        {"path": "src/agent.rs", "offset": 1207, "limit": 336, "show_line_numbers": True},
        {"path": "build.rs", "offset": 0, "limit": 40, "show_line_numbers": True},
        {"path": ".gitignore", "offset": 0, "limit": 40, "show_line_numbers": True},
    ]
    payload = {"path": None, "offset": 0, "limit": 1350, "show_line_numbers": True, "requests": requests}
    result = getattr(tools.read_file_tool, method)(payload)
    if method == "ainvoke":
        result = asyncio.run(result)
    assert result.startswith("Batch read:")
    assert result.count("status=") == 6
    assert result.count("--- End request") == 6
    assert len(result) <= manager._tool_limit()
    ranges = re.findall(r"lines=(\d+)-(\d+) of", result)
    assert [int(start) for start, _ in ranges] == [196, 474, 885, 1208, 1, 1]
    assert sum(int(end) - int(start) + 1 for start, end in ranges) <= 1350
    for start in (196, 474, 885, 1208):
        assert f"{start:6}  line" in result


@pytest.mark.parametrize("overrides,start,content", [
    ({}, 2, "     2  second\n     3  third"),
    ({"offset": 0}, 1, "     1  first\n     2  second\n     3  third"),
    ({"show_line_numbers": False}, 2, "second\nthird"),
    ({"offset": 0, "show_line_numbers": False}, 1, "first\nsecond\nthird"),
    ({"offset": 2, "show_line_numbers": True}, 3, "     3  third"),
])
def test_batch_read_defaults_preserve_explicit_item_values(tools, workspace, overrides, start, content):
    (workspace / "sample.txt").write_bytes(b"first\nsecond\nthird\n")
    request = {"filepath": "sample.txt", **overrides}
    original = dict(request)
    result = tools.read_file_tool.invoke({
        "offset": 1, "show_line_numbers": True, "requests": [request],
    })
    assert result.startswith("Batch read: OK")
    assert f"status=OK; lines={start}-3 of 3" in result
    assert f"\n{content}\n" in result
    assert request == original


@pytest.mark.parametrize("as_model", [False, True])
def test_batch_read_normalizes_each_request_without_mutating_it(tools, manager, as_model):
    requests = [
        {"path": "first.txt"},
        {"path": "second.txt", "offset": 0, "show_line_numbers": False, "limit": 2},
    ]
    if as_model:
        requests = [filesystem.ReadFileRequest(**item) for item in requests]
    with mock.patch.object(manager.__class__, "read_files", return_value="batch") as read:
        assert tools.read_file_tool.func(offset=3, show_line_numbers=True, limit=7, requests=requests) == "batch"
    read.assert_called_once_with([
        {"path": "first.txt", "offset": 3, "show_line_numbers": True},
        {"path": "second.txt", "offset": 0, "show_line_numbers": False, "limit": 2},
    ], limit=7)
    first = requests[0].model_dump(exclude_unset=True) if as_model else requests[0]
    assert first == {"path": "first.txt"}


@pytest.mark.parametrize("path", [None, "", "  "])
def test_batch_read_accepts_empty_top_level_path(tools, workspace, path):
    (workspace / "sample.txt").write_bytes(b"text")
    result = tools.read_file_tool.invoke({"path": path, "requests": [{"path": "sample.txt"}]})
    assert result.startswith("Batch read: OK")
    assert "\ntext\n" in result


def test_file_tool_schemas_explain_batch_modes_and_safe_edit_context(tools):
    read_schema = tools.read_file_tool.get_input_schema().model_json_schema()["properties"]
    edit_schema = tools.edit_file_tool.get_input_schema().model_json_schema()["properties"]
    assert "For a batch, set path=null" in read_schema["path"]["description"]
    assert "Each item needs its own path" in read_schema["requests"]["description"]
    assert "function header" in edit_schema["old_string"]["description"]
    assert "Each sees text produced by earlier edits" in edit_schema["edits"]["description"]
    assert "independent line changes are safely rebased" in edit_schema["edits"]["description"]
    assert "Merge overlapping changes into one edit" in tools.edit_file_tool.description


@pytest.mark.parametrize("alias", ["path", "file_path", "filepath"])
def test_batch_read_ignores_repeated_path_without_adding_a_range(tools, workspace, alias):
    (workspace / "a.txt").write_bytes(b"a1\na2\n")
    (workspace / "b.txt").write_bytes(b"b1\nb2\n")
    payload = {"offset": 1, "show_line_numbers": True, "requests": [
        {"path": "a.txt"}, {"filepath": "b.txt", "offset": 0, "show_line_numbers": False},
    ]}
    expected = tools.read_file_tool.invoke(payload)
    assert expected.count("status=OK") == 2 and "\nb1\nb2\n" in expected
    assert tools.read_file_tool.invoke({alias: "b.txt", **payload}) == expected


def test_batch_read_repeated_path_must_use_same_scope(tools, manager):
    payload = {"path": "a.txt", "skill": "guide", "requests": [{"path": "a.txt", "skill": None}]}
    with mock.patch.object(manager.__class__, "read_files", return_value="batch") as read:
        result = tools.read_file_tool.invoke(payload)
        assert result.startswith("ERROR[VALIDATION]") and "path=null" in result
        read.assert_not_called()
        assert tools.read_file_tool.invoke({**payload, "requests": [{"path": "a.txt"}]}) == "batch"
    read.assert_called_once_with([{"path": "a.txt", "skill": "guide", "offset": 0, "show_line_numbers": False}], limit=2000)


@pytest.mark.parametrize("tool_name,payload", [
    ("read_file_tool", {"path": "other.txt", "requests": [{"path": "sample.txt"}]}),
    ("read_file_tool", {"file_path": "other.txt", "requests": [{"path": "sample.txt"}]}),
    ("edit_file_tool", {"path": "sample.txt", "old_string": "old", "edits": [{"old_string": "old", "new_string": "new"}]}),
    ("edit_file_tool", {"path": "sample.txt", "match_mode": "indentation", "edits": [{"old_string": "old", "new_string": "new"}]}),
    ("edit_file_tool", {"path": "sample.txt", "old_string": "old", "new_string": "new", "on_mismatch": "skip"}),
])
def test_conflicting_batch_arguments_are_rejected(tools, tool_name, payload):
    result = getattr(tools, tool_name).invoke(payload)
    assert result.startswith("ERROR[VALIDATION]")


@pytest.mark.parametrize("tool_name,payload", [
    ("read_file_tool", {"requests": []}),
    ("read_file_tool", {"requests": [{"path": "a.txt"}] * 9}),
    ("read_file_tool", {"requests": [{"offset": 0}]}),
    ("read_file_tool", {"requests": [{"path": "a.txt", "offset": -1}]}),
    ("edit_file_tool", {"path": "a.txt", "edits": []}),
    ("edit_file_tool", {"path": "a.txt", "edits": [{"old_string": "a", "new_string": "b"}], "on_mismatch": "unknown"}),
    ("edit_file_tool", {"path": "a.txt", "edits": [{"old_string": "a", "new_string": "b"}] * 21}),
    ("edit_file_tool", {"path": "a.txt", "edits": [{"old_string": "a"}]}),
    ("edit_file_tool", {"path": "a.txt", "edits": [{"old_string": "a", "new_string": "b", "path": "other.txt"}]}),
])
def test_nested_schema_validation(tools, tool_name, payload):
    with pytest.raises(ValidationError):
        getattr(tools, tool_name).invoke(payload)


def test_eight_read_requests_have_independent_statuses(manager, workspace):
    (workspace / "sample.txt").write_bytes(b"one\ntwo\n")
    result = manager.read_files([{"path": "sample.txt", "limit": 1}] * 8)
    assert result.startswith("Batch read: OK")
    assert result.count("status=OK") == 8
    assert result.count("Range complete.") == 8
    assert "To continue:" not in result
    assert len(result) <= manager._tool_limit()


def test_range_completion_and_missing_lines(manager, workspace):
    (workspace / "sample.txt").write_bytes(b"hello\n" * 50)
    result = manager.read_file("sample.txt", offset=10, limit=5)
    assert "[RANGE COMPLETE] Lines 11-15 of 50" in result
    assert "TRUNCATED" not in result
    manager.set_policy(SafetyPolicy(max_read_lines=3))
    result = manager.read_file("sample.txt", offset=10, limit=5)
    assert "[TRUNCATED]" in result and "offset=13, limit=2" in result
    result = manager.read_files([{"path": "sample.txt", "offset": 10, "limit": 5}])
    assert "status=TRUNCATED" in result and "offset=13, limit=2" in result


@pytest.mark.parametrize("reverse", [True, False])
def test_batch_reuses_spare_chars_and_lines(manager, workspace, reverse):
    manager.set_policy(SafetyPolicy(max_tool_output=500, max_read_chars=4200, max_read_lines=32))
    (workspace / "long.txt").write_bytes((b"x" * 100 + b"\n") * 30)
    (workspace / "tiny.txt").write_bytes(b"short")
    requests = [{"path": "long.txt"}, {"path": "tiny.txt"}]
    if reverse:
        requests.reverse()
    result = manager.read_files(requests)
    assert result.startswith("Batch read: OK")
    assert result.count("x" * 100) == 30 and "short" in result
    assert result.index(requests[0]["path"]) < result.index(requests[1]["path"])
    assert 3000 < len(result) <= 4200
    assert len(manager.read_file("long.txt")) > 3000


def test_batch_returns_all_ranges_when_combined_line_count_fits(manager, workspace):
    manager.set_policy(SafetyPolicy(max_read_lines=30, max_read_chars=5000))
    (workspace / "sample.txt").write_bytes(b"hello\n" * 30)
    requests = [{"path": "sample.txt", "offset": start, "limit": size}
                for start, size in [(0, 17), (17, 12), (29, 1)]]
    result = manager.read_files(requests)
    assert result.startswith("Batch read: OK")
    assert result.count("hello") == 30
    assert "lines=1-17" in result and "lines=18-29" in result and "lines=30-30" in result


def test_batch_reuses_validation_only_within_one_call(manager, workspace):
    target = workspace / "sample.txt"
    target.write_bytes(b"one\ntwo\nthree\n")
    requests = [{"path": "sample.txt", "offset": i, "limit": 1} for i in range(3)]
    with mock.patch("tools.filesystem_impl.manager.count_file_lines", wraps=count_file_lines) as count:
        result = manager.read_files(requests)
        assert count.call_count == 1
        assert result.count("Range complete.") == 2 and "three" in result
        target.write_bytes(b"changed\n")
        assert "changed" in manager.read_files(requests[:1])
        assert count.call_count == 2


def test_ambiguous_html_batch_can_retry_with_unique_context(tools, workspace):
    target = workspace / "index.html"
    lines = [f"<p>{i}</p>" for i in range(1, 191)]
    lines[6:8] = ["<header>", "<button>Go</button>"]
    lines[188:190] = ["<footer>", "<button>Go</button>"]
    original = "\r\n".join(lines).encode()
    target.write_bytes(original)
    edits = [{"old_string": "<button>Go</button>", "new_string": "<button>Start</button>"}]
    edits.extend({"old_string": f"<p>{i}</p>", "new_string": f"<b>{i}</b>"} for i in range(10, 19))
    result = tools.edit_file_tool.invoke({"path": target.name, "edits": edits})
    assert result.startswith("ERROR[VALIDATION]: Edit 1/10 failed")
    assert "No changes were written. Retry the full batch" in result
    assert "Match lines (up to 3): 8, 190" in result
    assert '<header>\\n"' in result and '<footer>\\n"' in result
    assert "preserve it in new_string" in result and "only if every match" in result
    assert target.read_bytes() == original

    edits[0] = {key: "<footer>\n" + value for key, value in edits[0].items()}
    result = tools.edit_file_tool.invoke({"path": target.name, "edits": edits})
    assert "10 replacement(s)" in result
    lines[189] = "<button>Start</button>"
    lines[9:18] = [f"<b>{i}</b>" for i in range(10, 19)]
    assert target.read_bytes() == "\r\n".join(lines).encode()


def test_ambiguous_edits_expand_identical_nearby_context(workspace):
    target = workspace / "sample.py"
    common = "    # " + "x" * 60 + "\n    run()\n" + " " * 60
    original = ("def first():\n" + common + "\ndef second():\n" + common).encode()
    target.write_bytes(original)
    result = editing.edit_text_file(target, target.name, "run()", "go()")
    assert "Found 2 identical occurrences" in result
    assert "def first()" in result and "def second()" in result and len(result) < 1100
    assert target.read_bytes() == original


def test_ambiguous_same_line_shows_bounded_staged_context(workspace):
    target = workspace / "sample.txt"
    original = b"head\nfoo foo foo foo" + b"x" * 10000
    target.write_bytes(original)
    result = editing.edit_text_file(target, target.name, edits=[
        {"old_string": "head", "new_string": "staged\nextra"},
        {"old_string": "foo", "new_string": "bar"},
    ])
    assert "Found 4 identical occurrences" in result
    assert '3:1 before="staged\\nextra\\n"' in result
    assert '3:5 before=' in result and '3:9 before=' in result
    assert result.count(' before=') == 3 and len(result) < 1000
    assert target.read_bytes() == original


def test_skip_ambiguous_indentation_shows_matching_spans(manager, workspace):
    target = workspace / "sample.py"
    original = b"a:\r\n    run()\r\nb:\r\n  run()\r\nend"
    target.write_bytes(original)
    result = manager.edit_file(target.name, on_mismatch="skip", edits=[
        {"old_string": "\trun()\n", "new_string": "\tgo()\n", "match_mode": "indentation"},
        {"old_string": "end", "new_string": "done"},
    ])
    assert result.startswith("ERROR[PARTIAL]: File updated. 1/2 edits matched. Fix and retry only #1.")
    assert "Match lines (up to 3): 2, 4" in result
    assert '2:1 before="a:\\n" after="b:' in result
    assert '4:1 before=' in result and 'after="end"' in result
    assert target.read_bytes() == original.replace(b"end", b"done")


def test_edit_mismatch_includes_short_current_block_and_ambiguous_lines(manager, workspace):
    original = b"def run():\r\n    return 2\r\n\r\nother()\r\nother()\r\n"
    target = workspace / "sample.py"
    target.write_bytes(original)
    result = manager.edit_file("sample.py", "def run():\n    return 1\n", "new")
    assert json.dumps("def run():\n    return 2\n") in result
    assert "other()" not in result
    result = manager.edit_file("sample.py", "other()", "new")
    assert "Match lines (up to 3): 4, 5" in result
    assert target.read_bytes() == original


def test_read_batch_shares_line_budget(manager, workspace):
    manager.set_policy(SafetyPolicy(max_tool_output=15000, max_read_lines=6))
    (workspace / "sample.txt").write_bytes(b"a\nb\nc\nd\ne\nf\ng\n")
    result = manager.read_files([{"path": "sample.txt"}] * 3)
    ranges = re.findall(r"lines=(\d+)-(\d+) of", result)
    assert len(ranges) == 3
    assert sum(int(end) - int(start) + 1 for start, end in ranges) == 6
    assert result.count("To continue:") == 3


@pytest.mark.parametrize("budget", [5000, 15000])
def test_batch_output_including_metadata_fits_character_budget(manager, workspace, budget):
    manager.set_policy(SafetyPolicy(max_tool_output=budget))
    (workspace / "sample.txt").write_bytes(("x" * 20000 + "\nnext\n").encode())
    result = manager.read_files([{"path": "sample.txt", "show_line_numbers": True}] * 8)
    assert not result.startswith("ERROR")
    assert len(result) <= budget
    assert result.count("status=TRUNCATED") == 8
    assert result.count("[TRUNCATED LINE]") == 8
    assert result.count("--- End request") == 8


def test_batch_partial_failure_reaches_result_parser(manager, workspace):
    (workspace / "sample.txt").write_bytes(b"readable")
    result = manager.read_files([{"path": "missing.txt"}, {"path": "sample.txt"}])
    parsed = parse_tool_execution_result(result)
    assert not parsed.ok
    assert parsed.error_type == "NOT_FOUND"
    assert "status=ERROR" in result
    assert "status=OK" in result
    assert "readable" in result


@pytest.mark.parametrize("offset", [0, 7])
def test_batch_empty_file_and_exhausted_line_budget(manager, workspace, offset):
    manager.set_policy(SafetyPolicy(max_tool_output=15000, max_read_lines=1))
    (workspace / "sample.txt").write_bytes(b"text")
    result = manager.read_files([{"path": "sample.txt"}, {"path": "sample.txt", "limit": 2, "show_line_numbers": True}])
    assert result.index("status=OK") < result.index("status=SKIPPED")
    assert 'Retry read_file(path="sample.txt", offset=0, limit=2, show_line_numbers=True)' in result
    (workspace / "empty.txt").write_bytes(b"")
    result = manager.read_files([{"path": "empty.txt", "offset": offset}])
    assert "status=OK; lines=0-0 of 0" in result
    assert "empty contents" in result


@pytest.mark.parametrize("range_args", [
    {"path": "sample.txt", "limit": 0},
    {"path": "sample.txt", "limit": "bad"},
    {"path": "sample.txt", "limit": True},
    {"path": "sample.txt", "offset": -1},
])
def test_backend_batch_invalid_ranges_return_errors(manager, workspace, range_args):
    (workspace / "sample.txt").write_bytes(b"text")
    result = manager.read_files([range_args, {"path": "sample.txt"}])
    assert result.startswith("ERROR[VALIDATION]")
    assert "status=OK" in result


def test_batch_paths_stay_within_allowed_roots(manager, workspace):
    result = manager.read_files([{"path": "../outside.txt"}])
    assert "ACCESS DENIED" in result
    assert not parse_tool_execution_result(result).ok


def test_preflight_enumerates_nested_paths_and_missing_fields():
    preflight = ToolPreflightMixin()
    preflight.tools_map = {"read_file": filesystem.read_file_tool, "edit_file": filesystem.edit_file_tool}
    preflight._required_fields_cache = {}
    assert preflight._iter_path_like_targets({"requests": [{"path": "one.txt"}, {"filepath": "../two.txt"}]}) == [
        ("requests[0].path", "one.txt"), ("requests[1].filepath", "../two.txt"),
    ]
    assert preflight._missing_required_tool_fields("read_file", {}) == ["path"]
    assert preflight._missing_required_tool_fields("read_file", {"requests": [{"path": "one.txt"}]}) == []
    assert preflight._missing_required_tool_fields("read_file", {"requests": [{}]}) == ["requests.0.path"]
    assert preflight._missing_required_tool_fields("edit_file", {"path": "one.txt", "edits": [{"old_string": "a"}]}) == ["edits.0.new_string"]
    assert preflight._missing_required_tool_fields("edit_file", {"path": "one.txt", "edits": [{"old_string": "a", "new_string": ""}]}) == []


@pytest.mark.parametrize("tool_name", ["read_file", "edit_file"])
def test_preflight_preserves_tools_without_batch_schemas(tool_name):
    from pydantic import BaseModel

    class SinglePathInput(BaseModel):
        path: str

    preflight = ToolPreflightMixin()
    preflight.tools_map = {
        tool_name: SimpleNamespace(get_input_schema=lambda: SinglePathInput),
    }
    preflight._required_fields_cache = {}
    assert preflight._missing_required_tool_fields(tool_name, {"path": "one.txt"}) == []
    assert preflight._missing_required_tool_fields(tool_name, {}) == ["path"]
    preflight.tools_map = {}
    preflight._required_fields_cache = {}
    assert preflight._missing_required_tool_fields(tool_name, {}) == []


def test_batch_edit_does_not_bypass_approval():
    preflight = ToolPreflightMixin()
    preflight.config = SimpleNamespace(enable_approvals=True)
    preflight.tool_metadata = {
        "edit_file": ToolMetadata(name="edit_file", mutating=True, requires_approval=True),
        "read_file": ToolMetadata(name="read_file", read_only=True),
    }
    assert preflight._tool_requires_approval("edit_file", {"path": "one.txt", "edits": [{"old_string": "a", "new_string": "b"}]})
    assert not preflight._tool_requires_approval("read_file", {"requests": [{"path": "one.txt"}]})


@pytest.mark.parametrize("budget,count", [(800, 1), (1500, 2), (5000, 8)])
def test_long_errors_keep_every_status_within_budget(manager, budget, count):
    manager.set_policy(SafetyPolicy(max_tool_output=budget))
    with mock.patch.object(FilesystemManager, "_read_file_page", return_value={"error": "ERROR[EXECUTION]: " + "e" * 10000}):
        result = manager.read_files([{"path": "a.txt"}] * count)
    assert len(result) <= budget
    assert result.startswith("ERROR[EXECUTION]")
    assert result.count("status=ERROR") == count
    assert result.count("--- End request") == count


def test_metadata_budget_rejects_before_reading(manager):
    manager.set_policy(SafetyPolicy(max_tool_output=500))
    with mock.patch.object(FilesystemManager, "_read_file_page") as read:
        result = manager.read_files([{"path": "a.txt"}] * 8)
    assert result.startswith("ERROR[LIMIT_EXCEEDED]")
    assert len(result) <= 500
    read.assert_not_called()


def test_invalid_late_range_is_not_hidden_by_exhausted_budget(manager, workspace):
    manager.set_policy(SafetyPolicy(max_tool_output=15000, max_read_lines=1))
    (workspace / "sample.txt").write_bytes(b"text")
    result = manager.read_files([{"path": "sample.txt"}, {"path": "sample.txt", "limit": "bad"}])
    assert result.startswith("ERROR[VALIDATION]")
    assert "status=ERROR" in result


def test_single_edit_aliases_allow_deletion(tools, workspace):
    target = workspace / "sample.txt"
    target.write_bytes(b"old remaining")
    result = tools.edit_file_tool.invoke({"filepath": "sample.txt", "search_text": "old ", "new_text": ""})
    assert result.startswith("Success:")
    assert target.read_bytes() == b"remaining"
