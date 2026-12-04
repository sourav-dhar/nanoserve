import pytest

from scripts.readme_sync import MarkerError, build_sources, main, render_sections

README = "a\n<!-- BEGIN:progress -->\nold\n<!-- END:progress -->\nb\n"


def test_replaces_section():
    out = render_sections(README, {"progress": "new"})
    assert "<!-- BEGIN:progress -->\nnew\n<!-- END:progress -->" in out


def test_idempotent():
    once = render_sections(README, {"progress": "new"})
    assert render_sections(once, {"progress": "new"}) == once


def test_missing_marker_errors():
    with pytest.raises(MarkerError, match="results"):
        render_sections(README, {"results": "x"})


def test_duplicate_marker_errors():
    with pytest.raises(MarkerError, match="progress"):
        render_sections(README + README, {"progress": "x"})


def test_results_placeholder_when_no_runs(tmp_path):
    src = build_sources({"milestones": [], "stack": []}, tmp_path)
    assert "measure with the harness" in src["results"]


def test_check_detects_drift(tmp_path, capsys):
    # main(argv, root) reads root/README.md, root/docs/progress.yml, root/bench/results
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/progress.yml").write_text("milestones: []\nstack: []\n")
    (tmp_path / "README.md").write_text(
        "<!-- BEGIN:progress -->\nstale\n<!-- END:progress -->\n"
        "<!-- BEGIN:results -->\n<!-- END:results -->\n"
        "<!-- BEGIN:stack -->\n<!-- END:stack -->\n"
    )
    assert main(["--check"], root=tmp_path) == 1
    assert "README section 'progress' is out of date" in capsys.readouterr().err


def _overlapping(kind: str, first: str, second: str) -> str:
    b1, e1 = f"<!-- BEGIN:{first} -->", f"<!-- END:{first} -->"
    b2, e2 = f"<!-- BEGIN:{second} -->", f"<!-- END:{second} -->"
    if kind == "nested":
        return f"{b1}\n{b2}\nx\n{e2}\n{e1}\n"
    if kind == "crossing":
        return f"{b1}\n{b2}\nx\n{e1}\n{e2}\n"
    # zero gap: the second BEGIN is written directly against the first END
    return f"{b1}\nkeep\n{b2}{e1}\nhand-written\n{e2}\n"


OVERLAPS = [
    pytest.param(kind, first, second, id=f"{kind}-{first}-first")
    for kind in ("nested", "crossing", "zero-gap-crossing")
    for first, second in (("progress", "results"), ("results", "progress"))
]


@pytest.mark.parametrize(("kind", "first", "second"), OVERLAPS)
def test_overlapping_markers_error_names_both_sections(kind, first, second):
    readme = _overlapping(kind, first, second)
    with pytest.raises(MarkerError) as err:
        render_sections(readme, {"progress": "a", "results": "b"})
    assert "progress" in str(err.value)
    assert "results" in str(err.value)


def _overlap_repo(root, kind, first, second):
    (root / "docs").mkdir()
    (root / "docs/progress.yml").write_text("milestones: []\nstack: []\n")
    readme = _overlapping(kind, first, second) + "<!-- BEGIN:stack -->\n<!-- END:stack -->\n"
    (root / "README.md").write_text(readme)
    return readme


@pytest.mark.parametrize(("kind", "first", "second"), OVERLAPS)
def test_write_mode_leaves_overlapping_readme_untouched(tmp_path, kind, first, second):
    readme = _overlap_repo(tmp_path, kind, first, second)
    assert main([], root=tmp_path) == 2
    assert (tmp_path / "README.md").read_bytes() == readme.encode()


@pytest.mark.parametrize(("kind", "first", "second"), OVERLAPS)
def test_check_returns_2_for_overlapping_markers(tmp_path, kind, first, second):
    _overlap_repo(tmp_path, kind, first, second)
    assert main(["--check"], root=tmp_path) == 2


def test_adjacent_pairs_with_no_gap_still_render():
    readme = "<!-- BEGIN:progress -->\nold\n<!-- END:progress --><!-- BEGIN:results -->\nold\n<!-- END:results -->\n"
    out = render_sections(readme, {"progress": "a", "results": "b"})
    assert out == (
        "<!-- BEGIN:progress -->\na\n<!-- END:progress --><!-- BEGIN:results -->\nb\n"
        "<!-- END:results -->\n"
    )
