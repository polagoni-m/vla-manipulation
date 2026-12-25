"""Conditions under which each point of the timing session was measured.

Combines the time-stamped output of timing_session.sh with a 15 s log of the machine (CPU load
outside WSL, CPU speed, GPU clock, temperature, power) and applies the disturbance rule that is
written into the result. Writes results/gpu_scale/session_log.json.

    python scripts/gpu_scale/session_log.py --output session.txt --machine log1.csv,log2.csv --notes notes.json
"""

import argparse
import datetime as dt
import json
import re
from pathlib import Path

from vlam.scale.stats import RESULTS, save_json

SYSTEM = "System"           # the kernel process, which carries load of the GPU runs themselves
SATURATED, SHARE = 0.95, 0.25


def machine(paths):
    rows = []
    for path in paths:
        head, *lines = Path(path).read_text().splitlines()
        head = head.split(",")
        for line in lines:
            r = dict(zip(head, line.split(",", len(head) - 1)))
            top = {k: float(v) for k, v in re.findall(r"(\S[^:]*?):([\d.]+)(?: |$)", r["top"])}
            total = float(r["windows_cores"])
            rows.append({"t": dt.datetime.fromisoformat(r["time"]), "other_cores": float(r.get("without_system", round(total - top.get(SYSTEM, 0.0), 2))),
                         "largest_process": max((v for k, v in top.items() if k != SYSTEM), default=0.0),
                         **{k: float(r[k]) for k in ("cpu_mhz", "gpu_mhz", "gpu_c", "gpu_w")}})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", required=True)
    ap.add_argument("--machine", required=True)
    ap.add_argument("--notes", required=True)
    a = ap.parse_args()
    rows, points, prev, day = machine(a.machine.split(",")), [], None, None
    day = rows[0]["t"].date()
    for line in Path(a.output).read_text(errors="replace").splitlines():
        m = re.match(r"(\d\d:\d\d:\d\d) (.*)", line)
        if not m:
            continue
        t, text = dt.datetime.combine(day, dt.time.fromisoformat(m[1])), m[2]
        if re.match(r"(peg_in_hole|stack3|drawer) ", text) and prev:
            q = [r for r in rows if prev < r["t"] and r["t"] - dt.timedelta(seconds=15) < t]
            name = re.split(r"\s{2,}[\d,]+ steps/s| env |\{", text)[0]
            p = {"end": m[1], "point": re.sub(r"\s+", " ", re.sub(r"= +", "=", name)).replace(" w=None", "").strip(), "samples": len(q)}
            if q:
                p["share_with_a_saturating_process"] = round(sum(r["largest_process"] >= SATURATED for r in q) / len(q), 2)
                p["disturbed"] = p["share_with_a_saturating_process"] > SHARE
                for k in ("other_cores", "cpu_mhz", "gpu_mhz", "gpu_c", "gpu_w"):
                    v = [r[k] for r in q]
                    p[k] = {"min": min(v), "mean": round(sum(v) / len(v), 2), "max": max(v)}
            points.append(p)
        if not text.startswith("###") or "START" in text:
            prev = t
    save_json(RESULTS / "session_log.json", {**json.loads(Path(a.notes).read_text()), "points": points,
                                             "disturbed": [p["point"] for p in points if p.get("disturbed")]})
    print(len(points), "points, disturbed:", [p["point"] for p in points if p.get("disturbed")])


if __name__ == "__main__":
    main()
