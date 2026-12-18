import datetime as dt
import re
import subprocess
import tomllib

import pytest

import fraud_triage
from fraud_triage import data

CHANGELOG = data.REPO_ROOT / "CHANGELOG.md"
PULL = "https://github.com/SameerIndrayan/fraud-triage/pull/"
HEADING = re.compile(r"^## \[(Unreleased|\d+\.\d+\.\d+)\](?: - (\d{4}-\d{2}-\d{2}))?$")  # keep a changelog version line


def headings(text):
    return [HEADING.match(l).groups() for l in text.splitlines() if HEADING.match(l)]  # (name, date or none) top to bottom


def pr_refs(text):
    body = text.split("\n[")[0]  # link definitions sit at the bottom
    return {int(n) for n in re.findall(r"\(\[#(\d+)\]\)", body)}


def merged_prs():
    git = ["git", "-C", str(data.REPO_ROOT)]
    try:
        shallow = subprocess.run(git + ["rev-parse", "--is-shallow-repository"], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None  # no git here
    if shallow.stdout.strip() != "false":
        return None  # ci checks out one commit so older merges are missing
    log = subprocess.run(git + ["log", "--merges", "--format=%s"], capture_output=True, text=True, check=True).stdout
    return {int(n) for n in re.findall(r"^Merge pull request #(\d+) ", log, re.M)}


def test_parsers_on_a_hand_written_changelog():
    text = (
        "# Changelog\n\n## [Unreleased]\n\n- b ([#3])\n- c ([#4])\n\n"
        "## [0.2.0] - 2026-01-02\n\n- a ([#1])\n### Added\n## 0.1.0 no brackets\n\n"
        "[#1]: x\n[#3]: y\n"
    )
    assert headings(text) == [("Unreleased", None), ("0.2.0", "2026-01-02")]  # the unbracketed line is not a version
    assert pr_refs(text) == {1, 3, 4}  # link definitions are not counted as uses


def test_package_version_has_a_dated_heading():
    pyproject = tomllib.loads((data.REPO_ROOT / "pyproject.toml").read_text())["project"]["version"]
    assert pyproject == fraud_triage.__version__  # test_version.py has the release checks
    found = dict(headings(CHANGELOG.read_text()))
    assert fraud_triage.__version__ in found
    dt.date.fromisoformat(found[fraud_triage.__version__])  # a real date not a placeholder


def test_unreleased_first_then_versions_newest_first():
    hs = headings(CHANGELOG.read_text())
    assert hs[0] == ("Unreleased", None)
    assert [h for h, _ in hs].count("Unreleased") == 1
    dates = [dt.date.fromisoformat(d) for _, d in hs[1:]]  # every release heading needs a date
    versions = [tuple(map(int, v.split("."))) for v, _ in hs[1:]]
    assert dates == sorted(dates, reverse=True)
    assert versions == sorted(versions, reverse=True) and len(set(versions)) == len(versions)


def test_every_bullet_sits_under_a_version_heading():
    lines = CHANGELOG.read_text().splitlines()
    first = next(i for i, l in enumerate(lines) if HEADING.match(l))
    assert not [l for l in lines[:first] if l.startswith("- ")]  # nothing above unreleased


def test_every_reference_and_heading_has_a_link():
    text = CHANGELOG.read_text()
    for n in pr_refs(text):
        assert f"\n[#{n}]: {PULL}{n}\n" in text, n
    for name, _ in headings(text):
        assert re.search(rf"^\[{re.escape(name)}\]: https://github\.com/SameerIndrayan/fraud-triage/", text, re.M), name


def test_every_merged_pull_request_is_listed():
    merged = merged_prs()
    if merged is None:
        pytest.skip("no full git history here")
    missing = sorted(merged - pr_refs(CHANGELOG.read_text()))
    assert not missing, f"merged pull requests without a changelog bullet: {missing}"
