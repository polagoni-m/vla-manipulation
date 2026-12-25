"""The document helpers must not depend on the order in which the points were measured."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("render_docs_order", ROOT / "scripts" / "gpu_scale" / "render_docs.py")
D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)


def point(backend, n, rate, **kw):
    return {"task": "drawer", "backend": backend, "n": n, "env": {"steps_per_s": {"median": rate}}, **kw}


@pytest.mark.parametrize("order", [(0, 1, 2, 3), (3, 0, 2, 1), (2, 3, 1, 0)])
def test_crossover_peak_and_plateau_from_shuffled_points(order):
    warp = [point("warp", 1, 4), point("warp", 256, 110), point("warp", 1024, 800), point("warp", 4096, 820)]
    D.R["scaling"] = {"points": [point("cpu", 768, 90, workers=12), *(warp[i] for i in order)]}
    D.R["cpu_tuning"] = {"points": [point("cpu", 512, 100, workers=8)]}
    D.R["spot_check"] = {"planned": [], "runs": [], "errors": []}
    assert D.cpu_best("drawer")["workers"] == 8
    assert D.crossover("drawer") == 256
    assert D.best("drawer", "warp")["n"] == 4096 and D.speedup("drawer") == pytest.approx(8.2)
    assert D.flat_from("drawer") == 1024 and D.largest("drawer")["n"] == 4096
