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


def _two_sections(first_end_after_second: bool) -> str:
    if first_end_after_second:  # nested: results sits inside progress
        return (
            "<!-- BEGIN:progress -->\n<!-- BEGIN:results -->\nx\n"
            "<!-- END:results -->\n<!-- END:progress -->\n"
        )
    # crossing: progress ends inside results
    return (
        "<!-- BEGIN:progress -->\n<!-- BEGIN:results -->\nx\n"
        "<!-- END:progress -->\n<!-- END:results -->\n"
    )


@pytest.mark.parametrize("nested", [True, False])
def test_overlapping_markers_error_names_both_sections(nested):
    readme = _two_sections(nested)
    with pytest.raises(MarkerError) as err:
        render_sections(readme, {"progress": "a", "results": "b"})
    assert "progress" in str(err.value)
    assert "results" in str(err.value)


def _overlap_repo(root, nested):
    (root / "docs").mkdir()
    (root / "docs/progress.yml").write_text("milestones: []\nstack: []\n")
    readme = _two_sections(nested) + "<!-- BEGIN:stack -->\n<!-- END:stack -->\n"
    (root / "README.md").write_text(readme)
    return readme


@pytest.mark.parametrize("nested", [True, False])
def test_write_mode_leaves_overlapping_readme_untouched(tmp_path, nested):
    readme = _overlap_repo(tmp_path, nested)
    before = (tmp_path / "README.md").read_bytes()
    assert main([], root=tmp_path) == 2
    assert (tmp_path / "README.md").read_bytes() == before == readme.encode()


@pytest.mark.parametrize("nested", [True, False])
def test_check_returns_2_for_overlapping_markers(tmp_path, nested):
    _overlap_repo(tmp_path, nested)
    assert main(["--check"], root=tmp_path) == 2
