import re
import tomllib

import fraud_triage
from fraud_triage import data

CHANGELOG = data.REPO_ROOT / "CHANGELOG.md"


def pyproject_version():
    return tomllib.loads((data.REPO_ROOT / "pyproject.toml").read_text())["project"]["version"]


def release_section(text, version):
    start = text.index(f"## [{version}] - ")  # the dated heading line
    rest = text[start:].split("\n", 1)[1]
    nxt = re.search(r"^(## \[|\[[^\]]+\]: )", rest, re.M)  # next version heading or the link block
    return rest[: nxt.start()] if nxt else rest


def test_pyproject_and_package_versions_agree():
    assert pyproject_version() == fraud_triage.__version__


def test_this_is_the_1_0_0_release():
    assert fraud_triage.__version__ == "1.0.0"
    assert re.fullmatch(r"\d+\.\d+\.\d+", pyproject_version())  # plain semver no suffix


def test_release_section_finder_on_a_hand_written_changelog():
    text = "## [Unreleased]\n\n## [1.0.0] - 2026-01-03\n\nsum\n\n- a\n\n## [0.1.0] - 2026-01-01\n\n- b\n\n[1.0.0]: x\n"
    assert release_section(text, "1.0.0") == "\nsum\n\n- a\n\n"  # stops at the 0.1.0 heading
    assert release_section(text, "0.1.0") == "\n- b\n\n"  # stops at the link block


def test_release_section_has_a_summary_and_bullets():
    sec = release_section(CHANGELOG.read_text(), fraud_triage.__version__)
    assert [l for l in sec.splitlines() if l.strip() and not l.startswith(("-", "#"))]  # a summary paragraph
    assert sum(l.startswith("- ") for l in sec.splitlines()) >= 10  # the merged pull requests moved here
