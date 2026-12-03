from __future__ import annotations

import pytest

from app.ai.apply_patch import (
    ApplyPatchError,
    apply_v4a_update,
    changed_line_spans,
    paths_refer_to_same_file,
)


def test_apply_openrouter_update_example() -> None:
    original = 'function main() {\n  console.log("old");\n}\n'
    diff = '@@ function main() {\n-  console.log("old");\n+  console.log("new");\n }\n'
    assert apply_v4a_update(original, diff) == (
        'function main() {\n  console.log("new");\n}\n'
    )


def test_apply_several_hunks_and_keeps_trailing_newline() -> None:
    original = "function main() {\n  return 1;\n}\n\nfunction other() {\n  return 1;\n}\n"
    diff = (
        "@@ function main() {\n"
        "-  return 1;\n"
        "+  return 2;\n"
        " }\n"
        "@@ function other() {\n"
        "-  return 1;\n"
        "+  return 3;\n"
        " }\n"
    )
    updated = apply_v4a_update(original, diff)
    assert "return 2;" in updated
    assert "return 3;" in updated
    assert updated.endswith("\n")
    spans = changed_line_spans(original, updated)
    assert [(span[0], span[2], span[3]) for span in spans] == [
        (2, "  return 1;", "  return 2;"),
        (6, "  return 1;", "  return 3;"),
    ]


def test_apply_end_of_file_insertion_borrows_the_last_line() -> None:
    original = "alpha\nomega\n"
    diff = "@@\n+beta\n*** End of File\n"
    updated = apply_v4a_update(original, diff)
    assert updated == "alpha\nomega\nbeta\n"
    assert changed_line_spans(original, updated) == [(2, 2, "omega", "omega\nbeta")]


def test_apply_wrapped_patch() -> None:
    original = "alpha\nomega\n"
    diff = (
        "*** Begin Patch\n"
        "*** Update File: main.tex\n"
        "@@ alpha\n"
        "-omega\n"
        "+omega!\n"
        "*** End Patch\n"
    )
    assert apply_v4a_update(original, diff) == "alpha\nomega!\n"


def test_apply_matches_trailing_whitespace_before_giving_up() -> None:
    original = "alpha\nomega \n"
    diff = "@@ alpha\n-omega\n+omega!\n"
    assert apply_v4a_update(original, diff) == "alpha\nomega!\n"


def test_apply_rejects_a_missing_context_and_a_rename() -> None:
    with pytest.raises(ApplyPatchError, match="could not find"):
        apply_v4a_update("alpha\n", "@@ missing\n-alpha\n+beta\n")
    with pytest.raises(ApplyPatchError, match="renames"):
        apply_v4a_update(
            "alpha\n",
            "*** Begin Patch\n*** Update File: a.tex\n*** Move to: b.tex\n@@\n-alpha\n+beta\n*** End Patch\n",
        )


def test_paths_accept_a_prefix_but_not_a_shorter_name() -> None:
    assert paths_refer_to_same_file("main.tex", "/workspace/main.tex")
    assert paths_refer_to_same_file("chapters/main.tex", "chapters/main.tex")
    assert not paths_refer_to_same_file("chapters/main.tex", "main.tex")


def test_insertion_at_the_start_borrows_the_following_line() -> None:
    original = "alpha\nomega\n"
    diff = "@@\n+intro\n"
    updated = apply_v4a_update(original, diff)
    assert updated == "intro\nalpha\nomega\n"
    assert changed_line_spans(original, updated) == [(1, 1, "alpha", "intro\nalpha")]


def test_paths_reject_cross_file_suffix_when_known_to_project() -> None:
    known = ["main.tex", "sub/main.tex"]
    assert not paths_refer_to_same_file("sub/main.tex", "main.tex", project_files=known)
    assert not paths_refer_to_same_file("./sub/main.tex", "main.tex", project_files=known)
    assert paths_refer_to_same_file("./sub//main.tex", "sub/main.tex", project_files=known)
    assert paths_refer_to_same_file("sub\\main.tex", "sub/main.tex", project_files=known)
    assert paths_refer_to_same_file("/workspace/main.tex", "./main.tex", project_files=known)


def test_apply_v4a_update_and_changed_line_spans_preserve_crlf() -> None:
    original = "line one\r\nline old\r\nline three\r\n"
    diff = "@@ line one\r\n-line old\r\n+line new\r\n"
    updated = apply_v4a_update(original, diff)
    assert updated == "line one\r\nline new\r\nline three\r\n"
    spans = changed_line_spans(original, updated)
    assert spans == [(2, 2, "line old", "line new")]


def test_apply_v4a_update_handles_multi_line_crlf_changed_spans() -> None:
    original = "a\r\nb\r\nc\r\nd\r\n"
    diff = "@@ a\r\n-b\r\n-c\r\n+B\r\n+C\r\n"
    updated = apply_v4a_update(original, diff)
    assert updated == "a\r\nB\r\nC\r\nd\r\n"
    spans = changed_line_spans(original, updated)
    assert spans == [(2, 3, "b\r\nc", "B\r\nC")]


def test_apply_v4a_update_out_of_order_hunks_and_line_hint_insertion() -> None:
    original = "\\documentclass{article}\n\\begin{document}\nHello world.\n\\end{document}\n"
    diff = (
        "@@ \\begin{document}\n"
        "-Hello world.\n"
        "+Hello fixed world.\n"
        "@@ \\documentclass{article}\n"
        " \\documentclass{article}\n"
        "+\\usepackage{amsmath}\n"
    )
    updated = apply_v4a_update(original, diff)
    assert "\\usepackage{amsmath}\n\\begin{document}\nHello fixed world.\n" in updated

    inserted = apply_v4a_update(
        "first\nthird\n",
        "@@ -2,0 +2,1 @@\n+second\n",
    )
    assert inserted == "first\nsecond\nthird\n"


def test_apply_v4a_update_accepts_repeated_anchor_line_as_context() -> None:
    original = "\\section{Intro}\nold body\n\\section{Outro}\n"
    diff = "@@ \\section{Intro}\n \\section{Intro}\n-old body\n+new body\n"
    updated = apply_v4a_update(original, diff)
    assert updated == "\\section{Intro}\nnew body\n\\section{Outro}\n"


def test_changed_line_spans_preserves_blank_line_deletion() -> None:
    original = "alpha\n\nomega\n"
    updated = apply_v4a_update(original, "@@ alpha\n alpha\n-\n omega\n")
    assert updated == "alpha\nomega\n"
    spans = changed_line_spans(original, updated)
    assert len(spans) == 1
    s_ln, e_ln, orig_text, repl_text = spans[0]
    assert orig_text != ""
    assert orig_text != repl_text
    assert s_ln <= e_ln


def test_apply_v4a_update_unified_headers_trailing_space_and_blank_lines() -> None:
    original = "alpha\nbeta\ngamma\ndelta\n"
    diff = (
        "\n"
        "--- a/main.tex\n"
        "+++ b/main.tex\n"
        "@@ -1,3 +1,3 @@\n"
        " alpha\n"
        "-beta\n"
        "+BETA\n"
        " gamma\n"
        "\n"
        "@@ \n"
        "-delta\n"
        "+DELTA\n"
    )
    updated = apply_v4a_update(original, diff)
    assert updated == "alpha\nBETA\ngamma\nDELTA\n"


def test_changed_line_spans_stops_borrowing_across_insert_and_preserves_blank_deletions() -> None:
    # Deleting a blank line separated by a kept blank from a pure insertion must not drop "b".
    before = "\n \nb\n"
    after = " \nINS\nb\n"
    spans = changed_line_spans(before, after)
    assert spans == [(1, 3, "\n \nb", " \nINS\nb")]

    # Symmetric backward insert boundary must not drop "a".
    before_back = "a\n \n\n"
    after_back = "a\nINS\n \n"
    spans_back = changed_line_spans(before_back, after_back)
    assert spans_back == [(1, 3, "a\n \n", "a\nINS\n ")]

    # Blank deletion separated by a kept blank from an edit at EOF is preserved.
    spans_eof = changed_line_spans("a\n\n\n", "A\n\n")
    assert spans_eof == [(1, 3, "a\n\n", "A\n")]


def test_apply_v4a_update_unified_multi_hunk_new_start_and_optional_suffix() -> None:
    original = "dup\nline2\nline3\ndup\ntail\n"
    diff = (
        "@@ -2,1 +2,4 @@ ignored_truncated_hdr(\n"
        "-line2\n"
        "+line2a\n"
        "+line2b\n"
        "+line2c\n"
        "+line2d\n"
        "@@ -4,1 +7,1 @@ still_missing_hdr\n"
        "-dup\n"
        "+DUP_SECOND\n"
    )
    updated = apply_v4a_update(original, diff)
    assert updated == "dup\nline2a\nline2b\nline2c\nline2d\nline3\nDUP_SECOND\ntail\n"

    # Pure insertion with unified @@ ... @@ header uses new_start line_hint, not header suffix line.
    src = "\\section{Intro}\nbody 1\nbody 2\n"
    ins_diff = "@@ -2,0 +3,1 @@ \\section{Intro}\n+inserted between 1 and 2\n"
    assert apply_v4a_update(src, ins_diff) == "\\section{Intro}\nbody 1\ninserted between 1 and 2\nbody 2\n"

    # Optional suffix disambiguates equidistant duplicate matches when line_hint ties.
    dup_sections = "\\section{A}\nx = 1\n\\section{B}\nx = 1\n"
    tie_diff = "@@ -3,1 +3,1 @@ \\section{B}\n-x = 1\n+x = 2\n"
    assert apply_v4a_update(dup_sections, tie_diff) == "\\section{A}\nx = 1\n\\section{B}\nx = 2\n"


def test_apply_v4a_update_out_of_order_unified_hunk_prefers_line_hint_over_post_cursor_dup() -> None:
    original = "x = 1\nmiddle\ntarget\nx = 1\n"
    diff = (
        "@@ -3,1 +3,1 @@\n"
        "-target\n"
        "+TARGET\n"
        "@@ -1,1 +1,1 @@\n"
        "-x = 1\n"
        "+x = 99\n"
    )
    updated = apply_v4a_update(original, diff)
    assert updated == "x = 99\nmiddle\nTARGET\nx = 1\n"
