from pathlib import Path
from types import SimpleNamespace

import pytest

from ragtime import desktop_indexer_utils as utils


def test_normalize_patterns_and_limits():
    assert utils.normalize_glob_patterns([" ./src\\*.py ", "/src/*.py", "", "**/*.md"]) == ("src/*.py", "**/*.md")
    assert utils.normalize_glob_patterns(None) == ()
    for patterns in (["bad\0name"], ["x" * 257], ["x"] * 129):
        with pytest.raises(ValueError):
            utils.normalize_glob_patterns(patterns)


def test_matching_and_sound_pruning():
    def matches(path, includes=(), excludes=(), code=True):
        return utils.matches_source_filters(
            path, include_code=code, file_patterns=includes, exclude_patterns=excludes,
            allowed_doc_suffixes={".md"}, allowed_code_suffixes={".py"},
        )

    assert matches("a.py", ("**/*.py",))
    assert matches("sub/A.PY", ("**/*.py",))
    assert not matches("sub/a.py", ("**/*.py",), ("sub/*",))
    assert not matches("a.py", code=False)
    assert not matches(".git/config.md")
    assert utils.is_prunable_directory("foo", ("**/foo/**",))
    assert utils.is_prunable_directory("a/foo", ("**/foo/**",))
    assert not utils.is_prunable_directory("foo", ("foo/*.py",))
    assert not utils.is_prunable_directory("a/foo", ("foo/**",))
    assert utils.is_prunable_directory(".git", ())
    paths = ["foo/a.py", "foo/b.md", "bar/a.py", "a/foo/c.py"]
    excludes = ("**/foo/**",)
    unpruned = {p for p in paths if matches(p, excludes=excludes)}
    pruned = {p for p in paths if not any(utils.is_prunable_directory("/".join(p.split("/")[:i]), excludes)
                                           for i in range(1, len(p.split("/")))) and matches(p, excludes=excludes)}
    assert pruned == unpruned


def test_location_warnings_are_private_and_use_longest_mount(monkeypatch):
    partitions = [
        SimpleNamespace(mountpoint="/", fstype="nfs", opts="", device="secret-host"),
        SimpleNamespace(mountpoint=str(Path("/home").resolve()), fstype="ext4", opts="", device="local"),
        SimpleNamespace(mountpoint=str(Path("/home/alice/share").resolve()), fstype="cifs", opts="", device="secret-host"),
    ]
    monkeypatch.setattr(utils.psutil, "disk_partitions", lambda all: partitions)
    network, warnings = utils.detect_location_warnings(Path("/home/alice/share/OneDrive"))
    assert network and len(warnings) >= 2
    assert "alice" not in str(warnings) and "secret-host" not in str(warnings) and "/home" not in str(warnings)
    assert not utils.detect_location_warnings(Path("/home/alice/local"))[0]
    assert utils.detect_location_warnings(Path("/run/user/123/gvfs/mount"))[0]


def test_remote_mount_option_and_cloud_names(monkeypatch, tmp_path):
    partitions = [SimpleNamespace(mountpoint=str(tmp_path), fstype="other", opts="rw,remote", device="private")]
    monkeypatch.setattr(utils.psutil, "disk_partitions", lambda all: partitions)
    network, warnings = utils.detect_location_warnings(tmp_path / "Mobile Documents")
    assert network and any("iCloud Drive" in warning for warning in warnings)
    assert str(tmp_path) not in str(warnings) and "private" not in str(warnings)


@pytest.mark.parametrize("flags,attributes,expected", [(0, 0, False), (0x40000000, 0, True), (0, 0x1000, True), (0, 0x400000, True)])
def test_offline_flags(flags, attributes, expected):
    assert utils.is_dataless_or_offline_stat(SimpleNamespace(st_flags=flags, st_file_attributes=attributes)) is expected


def test_suggestions_and_existing_exclusions():
    suggestions = utils.suggest_exclusions({"project/node_modules", "build", "other"}, {".map": 5, ".log": 2}, ("**/build/**",))
    assert "**/node_modules/**" in suggestions
    assert "**/build/**" not in suggestions
    assert "**/*.map" in suggestions


@pytest.mark.parametrize(
    "files,entries,chunks,elapsed,truncated,needle",
    [(1000, 1, 0, 0, False, "performance"), (0, 5000, 0, 0, False, "performance"),
     (0, 1, 4097, 0, False, "capacity"), (0, 1, 8193, 0, False, "limit"),
     (0, 1, 0, 0, True, "limit"), (0, 100, 0, 0.501, False, "slow")],
)
def test_analysis_warning_thresholds(files, entries, chunks, elapsed, truncated, needle):
    warnings = utils.build_analysis_warnings(total_files=files, scanned_entries=entries, estimated_chunks=chunks,
                                             elapsed_seconds=elapsed, truncated=truncated, location_warnings=[])
    assert any(needle in warning.lower() for warning in warnings)


def test_truncated_warning_is_distinct_from_over_limit_warning():
    common = {"total_files": 0, "scanned_entries": 1, "elapsed_seconds": 0, "location_warnings": []}
    truncated = utils.build_analysis_warnings(estimated_chunks=0, truncated=True, **common)
    over_limit = utils.build_analysis_warnings(estimated_chunks=8193, truncated=False, **common)
    assert truncated != over_limit
    assert any("too many entries" in warning for warning in truncated)
    assert any("exceeds the 8,192-chunk limit" in warning for warning in over_limit)


def test_warnings_deduplicate_locations_and_suppress_slow():
    warnings = utils.build_analysis_warnings(total_files=0, scanned_entries=100, estimated_chunks=4096,
                                             elapsed_seconds=1, location_warnings=["cloud", "cloud"])
    assert warnings == ["cloud"]
    assert not utils.build_analysis_warnings(total_files=999, scanned_entries=100, estimated_chunks=4096,
                                             elapsed_seconds=0.5, location_warnings=[])


def test_analysis_result_estimates_and_metadata():
    result = utils.build_analysis_result(label="Example", entries=[("a.py", 1401), ("b.md", 1400), ("c.py", 1)],
                                         seen_dirs={"src", "build"}, skipped_files=2, scanned_entries=5,
                                         location_warnings=[], is_network=False, elapsed_seconds=0.2,
                                         review_token="nonce", branch="main", commit_sha="abc")
    assert result["estimated_chunks"] == 4
    assert result["total_files"] == 3 and result["total_size_bytes"] == 2802
    assert result["file_type_stats"][0] == {"extension": ".py", "file_count": 2, "total_size_bytes": 1402, "estimated_chunks": 3}
    assert result["review_token"] == "nonce" and result["branch"] == "main"
    assert result["directories_scanned"] == 2 and result["commit_history"] is None
    assert not result["over_limit"]
    truncated = utils.build_analysis_result(label="x", entries=[], seen_dirs=set(), skipped_files=0, scanned_entries=0,
                                            location_warnings=[], is_network=False, elapsed_seconds=0, truncated=True)
    assert truncated["over_limit"] and truncated["truncated"]
