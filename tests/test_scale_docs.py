"""The documents say what the committed results say."""

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("render_docs", ROOT / "scripts" / "gpu_scale" / "render_docs.py")
D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)


def test_documents_match_the_results():
    for path, text in D.outputs().items():
        assert path.read_text(encoding="utf-8") == text, f"{path.name} is stale: run scripts/gpu_scale/render_docs.py"


def test_measured_numbers_in_the_templates_are_not_typed_by_hand():
    """Rates, percentages and speed-ups must come from {{ }} expressions."""
    for f in (ROOT / "docs" / "templates").glob("*.md.in"):
        text = re.sub(r"\{\{.+?\}\}", "", f.read_text(encoding="utf-8"), flags=re.S)
        text = re.sub(r"```.*?```", "", text, flags=re.S)
        bad = re.findall(r"\d[\d.,]*\s?(?:M|k)\b(?! environments)|\d[\d.]*x (?:faster|the)|\d[\d,]*/\d[\d,]*(?= (?:episodes|success))", text)
        assert not bad, f"{f.name}: {bad}"


def test_linked_files_exist():
    for f in (ROOT / "docs" / "gpu_scale.md", ROOT / "README.md"):
        for link in re.findall(r"\]\((?!http|#)([^)#]+)", f.read_text(encoding="utf-8")):
            assert (f.parent / link).exists(), f"{f.name} -> {link}"


@pytest.mark.parametrize("name", ["scaling", "cpu_tuning", "correctness", "improvements", "robustness_runs"])
def test_results_record_how_they_were_made(name):
    r = json.loads((D.RESULTS / f"{name}.json").read_text())
    s = r["system"]
    assert s["packages"]["mujoco"] == s["packages"]["mujoco-warp"] == "4.1.0"
    assert s["gpu"]["driver"] and s["cpu"] and len(s["load_avg"]) == 3


def test_no_result_hides_an_overflow():
    for p in D.R["scaling"]["points"]:
        assert "error" in p or p["episodes"]["overflow"] == 0
    for t in D.R["robustness"]["tasks"].values():
        assert t["gpu_overflow"] == 0 and t["episodes"] >= 10000


def test_mutations_were_all_caught():
    m = D.R["mutations"]
    assert m["planted"] == m["caught"] >= 15
