"""the readme architecture section has to match the code: every module, every import arrow, every function it names"""

import ast
import importlib
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src" / "fraud_triage"
APP = ROOT / "app" / "app.py"
README = ROOT / "README.md"


def package_modules() -> list[str]:
    return sorted(p.stem for p in PKG.glob("*.py"))  # __init__ counts too, it is a file in the package


def node_id(stem: str) -> str:
    return "init" if stem == "__init__" else stem  # mermaid ids cannot start with underscores nicely


def section() -> str:
    text = README.read_text()
    start = text.index("## Architecture\n")
    return text[start:text.index("\n## ", start + 1)]  # up to the next level 2 heading


def mermaid_blocks() -> list[str]:
    return re.findall(r"```mermaid\n(.*?)```", section(), flags=re.S)


def flowchart() -> str:
    return next(b for b in mermaid_blocks() if b.startswith("flowchart"))


def sequence() -> str:
    return next(b for b in mermaid_blocks() if b.startswith("sequenceDiagram"))


def module_table() -> list[str]:
    return re.findall(r"^\| `([^`]+)` \|", section(), flags=re.M)  # first column of each table row


def internal_imports(path: Path) -> tuple[set[str], set[str]]:
    """fraud_triage modules a file imports, split into top level and inside a function"""
    tree = ast.parse(path.read_text())
    top, late = set(), set()
    for stmt in tree.body:  # walk each top level statement and note whether it is a def
        is_def = isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        for node in ast.walk(stmt):
            names = set()
            if isinstance(node, ast.ImportFrom) and node.module == "fraud_triage":
                names = {a.name for a in node.names}  # from fraud_triage import cost, data
            elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith("fraud_triage."):
                names = {node.module.split(".")[1]}  # from fraud_triage.split import time_split
            elif isinstance(node, ast.Import):
                names = {a.name.split(".")[1] for a in node.names if a.name.startswith("fraud_triage.")}
            (late if is_def else top).update(names)
    return top, late


def code_edges() -> tuple[set, set]:
    files = {node_id(s): PKG / f"{s}.py" for s in package_modules()}
    files["app"] = APP
    solid, dotted = set(), set()
    for user, path in files.items():
        top, late = internal_imports(path)
        solid |= {(m, user) for m in top}  # arrow points from the imported module to its user
        dotted |= {(m, user) for m in late - top}
    return solid, dotted


def diagram_edges(arrow: str) -> set:
    nodes = {node_id(s) for s in package_modules()} | {"app"}
    pat = re.compile(rf"^\s*(\w+) {re.escape(arrow)} (\w+)\s*$", flags=re.M)
    return {(a, b) for a, b in pat.findall(flowchart()) if a in nodes and b in nodes}  # file boxes are left out


def test_import_reader_on_a_hand_written_file(tmp_path):
    f = tmp_path / "m.py"
    f.write_text(
        "import numpy as np\n"
        "from fraud_triage import cost, data\n"
        "from fraud_triage.split import time_split\n"
        "import fraud_triage.models\n"
        "def main():\n"
        "    from fraud_triage import artifact\n"
        "    from fraud_triage import cost\n"
    )
    top, late = internal_imports(f)
    assert top == {"cost", "data", "split", "models"}  # numpy is not ours
    assert late == {"artifact", "cost"}  # cost is also top level, code_edges keeps it solid only


def test_package_has_the_modules_the_issue_names():
    mods = package_modules()
    for m in ["capacity", "explain", "plots", "artifact"]:
        assert m in mods
    assert len(mods) == 12  # 11 modules plus __init__


@pytest.mark.parametrize("stem", package_modules())
def test_every_module_is_in_the_diagram(stem):
    assert f"{node_id(stem)}[{stem}.py" in flowchart()  # node id plus its label


@pytest.mark.parametrize("stem", package_modules())
def test_every_module_is_in_the_table(stem):
    assert f"src/fraud_triage/{stem}.py" in module_table()


def test_table_has_no_stale_rows():
    listed = set(module_table())
    want = {f"src/fraud_triage/{s}.py" for s in package_modules()} | {"app/app.py"}
    assert listed == want


def test_solid_arrows_are_exactly_the_top_level_imports():
    solid, _ = code_edges()
    drawn = diagram_edges("-->")
    assert drawn - solid == set(), "arrows in the readme with no import behind them"
    assert solid - drawn == set(), "imports missing from the readme diagram"


def test_dotted_arrows_are_exactly_the_imports_inside_functions():
    _, dotted = code_edges()
    assert dotted == {("artifact", "pipeline"), ("pipeline", "plots")}  # the two late imports, checked by hand
    assert diagram_edges("-.->") == dotted


def test_app_load_sequence_names_real_functions():
    calls = set(re.findall(r"\b(data|artifact|models|cost|capacity|plots|explain)\.(?!py\b)(\w+)", sequence()))  # skip file names like artifact.py
    assert len(calls) >= 15  # the sequence walks the whole page, not two calls
    for mod, name in sorted(calls):
        assert hasattr(importlib.import_module(f"fraud_triage.{mod}"), name), f"{mod}.{name} is not in the code"


def test_sequence_matches_what_app_calls():
    app_calls = set(re.findall(r"\b(data|artifact|cost|capacity|plots|explain)\.(\w+)\(", APP.read_text()))
    app_calls.add(("data", "RAW_PATH"))  # a path check, not a call
    named = set(re.findall(r"\b(data|artifact|cost|capacity|plots|explain)\.(?!py\b)(\w+)", sequence()))  # skip file names like artifact.py
    assert app_calls <= named  # every package call in app.py shows up in the load sequence
