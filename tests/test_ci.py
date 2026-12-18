from fraud_triage import data

CI = data.REPO_ROOT / ".github" / "workflows" / "ci.yml"
README = data.REPO_ROOT / "README.md"
BADGE = "https://github.com/SameerIndrayan/fraud-triage/actions/workflows/ci.yml/badge.svg"


def _steps(text):
    return text.split("      - ")[1:]  # every step starts at the same indent


def test_ci_runs_on_push_and_pull_request():
    lines = CI.read_text().splitlines()
    on = lines[lines.index("on:") + 1: lines.index("on:") + 3]
    assert on == ["  push:", "  pull_request:"]


def test_ci_benchmark_writes_the_job_summary():
    bench = [s for s in _steps(CI.read_text()) if s.startswith("name: benchmark on full data")]
    assert len(bench) == 1
    assert "python -m fraud_triage.bench --data full --windows 3 --summary\n" in bench[0]  # no path so it uses GITHUB_STEP_SUMMARY


def test_ci_caches_pip_and_the_dataset():
    text = CI.read_text()
    assert "cache: pip" in text
    cache = [s for s in _steps(text) if s.startswith("name: cache full dataset")][0]
    assert "path: data/raw" in cache
    names = [s.splitlines()[0] for s in _steps(text)]
    assert names.index("name: cache full dataset") < names.index("name: fetch full dataset")  # restore before fetch


def test_readme_badge_points_at_this_workflow():
    first = README.read_text().splitlines()[:4]
    assert f"[![ci]({BADGE})](https://github.com/SameerIndrayan/fraud-triage/actions/workflows/ci.yml)" in first
