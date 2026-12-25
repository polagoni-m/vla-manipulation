"""Plant bugs one at a time and check that the tests notice.

Each mutation replaces one exact piece of source text in a temporary copy of the package, runs
the tests named with it on the CPU, and must make them fail. The unmodified copy must pass the
same tests first.

    python scripts/gpu_scale/mutation_check.py
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from vlam.clock import now
from vlam.scale.stats import RESULTS, save_json, system_info

ROOT = Path(__file__).resolve().parents[2]
E, Q, T = "tests/test_scale_env.py", "tests/test_scale_params.py", "tests/test_scale_measure.py"
BE, ST = "scripts/gpu_scale/benchmark.py", "src/vlam/scale/stats.py"
WK, WE, PA, BA, CE, MO, AP, MX = (f"src/vlam/scale/{f}.py" for f in (
    "warp_kernels", "warp_env", "params", "batched", "cpu_env", "model", "api", "mjx_env"))

# (what breaks, file, original text, planted text, tests)
MUTATIONS = [
    ("static collision geometry left behind when the socket moves", WE,
     "            L(K.place_static_geoms, (n, m.ngeom), [self.c, mask, m.body_pos, m.geom_bodyid, m.geom_pos,\n              self.d.geom_xpos])\n", "",
     f"{Q}::test_static_collision_geometry_follows_the_randomized_body"),
    ("servo gain multiplied into the shared nominal values", WK,
     "    gain[w, i] = base_g[i]\n    bias[w, i] = base_b[i]\n    if i < 7:\n        gain[w, i][0] = base_g[i][0] * p[w, P.GAIN]\n        bias[w, i][1] = base_b[i][1] * p[w, P.GAIN]",
     "    g, b = base_g[i], base_b[i]\n    if i < 7:\n        g[0] = g[0] * p[w, P.GAIN]\n        b[1] = b[1] * p[w, P.GAIN]\n    gain[w, i] = g\n    bias[w, i] = b",
     f"{Q}::test_model_fields_agree_across_backends"),
    ("overflow bits ignored in the episode record", WK, "            flags |= F_OVERFLOW", "            flags |= 0", f"{E}::test_full_buffers_are_flagged"),
    ("overflow bits survive the reset", WK, "    overflow[w] = 0\n", "", f"{E}::test_overflow_flag_clears_with_the_next_episode"),
    ("NaN state not detected (Warp)", WK, "            bad = True\n    ok = False\n", "            bad = True\n    bad = False\n    ok = False\n",
     f"{E}::test_unstable_environment_is_flagged_and_recovers_alone"),
    ("NaN state not detected (C MuJoCo)", CE, "            bad[i] = w[_BAD].any()", "            bad[i] = False",
     f"{E}::test_unstable_environment_is_flagged_and_recovers_alone"),
    ("controller integral kept across resets (Warp)", WK, "    e_int[w] = wp.vec3(0.0)\n", "",
     f"{E}::test_an_episode_after_auto_reset_equals_the_same_episode_from_a_fresh_start"),
    ("controller integral kept across resets (C MuJoCo)", CE, "        self.e_int[idx] = 0.0\n", "",
     f"{E}::test_an_episode_after_auto_reset_equals_the_same_episode_from_a_fresh_start"),
    ("next episode id off by one", WK, "episode[w] = episode[w] + c.num_envs", "episode[w] = episode[w] + c.num_envs - 1", f"{E}::test_auto_reset_starts_the_next_episode"),
    ("time limit one tick late", WK, "end = bad or tick[w] >= max_ticks[w]", "end = bad or tick[w] > max_ticks[w]", f"{E}::test_auto_reset_starts_the_next_episode"),
    ("model not re-randomized after auto-reset", WE, "            wp.launch(K.sample_params, self.num_envs, [self.c, mask, self.episode, self.lo, self.hi, self.p])",
     "            if mask is not self.done:\n                wp.launch(K.sample_params, self.num_envs, [self.c, mask, self.episode, self.lo, self.hi, self.p])",
     f"{E}::test_auto_reset_starts_the_next_episode"),
    ("seed ignored by the generator", PA, "h = pcg(xp, xp.asarray([seed & 0xFFFFFFFF], dtype=u))", "h = pcg(xp, xp.asarray([0], dtype=u))",
     f"{Q}::test_parameters_depend_on_seed_and_episode_only"),
    ("generator constant wrong on the device", WK, "wp.uint32(277803737)", "wp.uint32(277803739)", f"{Q}::test_parameters_agree_across_backends"),
    ("wide friction range differs from the documented one", PA, "WIDE = Ranges(friction=(0.2, 2.0)", "WIDE = Ranges(friction=(0.0, 2.2)", f"{Q}::test_wide_ranges_are_the_documented_ones"),
    ("pose error only on x", WK, "p[w, P.LAYOUT + 2 * i + 1] + p[w, P.ERR_Y]", "p[w, P.LAYOUT + 2 * i + 1] + 0.0 * p[w, P.ERR_Y]", f"{E}::test_warp_plan_applies_the_pose_error"),
    ("pose error with the wrong sign (NumPy)", BA, "xy = xy + p[:, None, P.ERR_X:P.ERR_Y + 1]", "xy = xy - p[:, None, P.ERR_X:P.ERR_Y + 1]", f"{E}::test_plan_tables_match_the_scripted_plan"),
    ("gravity compensation dropped", WK, "qpos[w, j] + dq + bias[w, j] / KP[j]", "qpos[w, j] + dq", f"{E}::test_controller_matches_the_reference_in_numpy_and_warp"),
    ("integral gain missing its time step", WK, "C.KI * C.CONTROL_DT * ep[i]", "C.KI * ep[i]", f"{E}::test_controller_matches_the_reference_in_numpy_and_warp"),
    ("peg success ignores the lateral offset", BA, "ok = (depth >= C.PEG_SUCCESS_DEPTH) & (lat < INNER)", "ok = (depth >= C.PEG_SUCCESS_DEPTH)", f"{E}::test_peg_success_needs_depth_and_alignment"),
    ("stack success ignores the top block (Warp)", WK, "ok = d1 < C.STACK_XY_TOL and d2 < C.STACK_XY_TOL and", "ok = d1 < C.STACK_XY_TOL and", f"{E}::test_success_and_reward_on_constructed_states"),
    ("reward without the success bonus", WK, "r = dense + float(int(ok))", "r = dense", f"{E}::test_success_and_reward_on_constructed_states"),
    ("block inertia not scaled with mass", MO, 'elif f == "body_inertia":\n                v = v * (1.0 +', 'elif f == "body_inertia":\n                v = v * (1.0 + 0.0 *', f"{Q}::test_mass_randomization_equals_mj_setconst_in_every_array"),
    ("inertia of free blocks left at the nominal mass (C MuJoCo)", CE, "self.tm.c_fields(p)", "self.tm.fields(np, p)",
     f"{E}::test_accelerations_agree_with_c_mujoco"),
    ("one derived constant missing from the consistent mass mode", "src/vlam/contact/dr.py", '"dof_invweight0", "dof_M0")', '"dof_invweight0")',
     f"{Q}::test_mass_randomization_equals_mj_setconst_in_every_array"),
    ("clock stopped before the device has finished", BE, "        env.run(ticks)\n        env.sync()\n        runs[\"env\"]", "        env.run(ticks)\n        runs[\"env\"]",
     f"{T}::test_the_clock_stops_after_the_device_has_finished"),
    ("paired interval half as wide", ST, "z * np.sqrt(max(only_a", "0.5 * z * np.sqrt(max(only_a",
     f"{T}::test_paired_interval_reference_values {T}::test_paired_interval_covers_the_true_difference"),
    ("unstable episode counted as a success (C MuJoCo)", CE, "ok = ok & ~bad", "ok = ok", f"{E}::test_an_unstable_episode_is_never_a_success"),
    ("contacts counted once per tick are never cleared", WK, "    ncon[w] = 0\n", "", f"{E}::test_contact_tracking"),
    ("records silently overwritten when the log is full", AP, "if (new > self.log_capacity).any():", "if False:", f"{E}::test_log_overrun_is_an_error_not_a_loss"),
    ("ten substeps become nine (Warp)", WE, "        for _ in range(self.tm.n_sub):\n            mjw.step(self.m, d)\n            wp.launch(K.track_pool", "        for _ in range(self.tm.n_sub - 1):\n            mjw.step(self.m, d)\n            wp.launch(K.track_pool",
     f"{E}::test_backend_agrees_with_c_mujoco_in_free_motion"),
    ("velocity kept across resets (MJX)", MX, 'qvel=put(d.qvel, s["qvel"]),', "qvel=d.qvel,", f"{E}::test_auto_reset_starts_the_next_episode {E}::test_unstable_environment_is_flagged_and_recovers_alone"),
]


def pytest(root, tests):
    env = dict(os.environ, PYTHONPATH=str(root / "src"), JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", *tests.split()], cwd=root, env=env,
                       capture_output=True, text=True)
    failed = [ln for ln in p.stdout.splitlines() if ln.startswith(("FAILED", "ERROR"))]
    return p.returncode, failed, p.stdout


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="", help="run mutations whose description contains this text, and update the result file")
    ap.add_argument("--out", default=str(RESULTS / "mutations.json"))
    a = ap.parse_args()
    rows, chosen = [], [m for m in MUTATIONS if a.only in m[0]]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for d in ("src", "tests", "scripts"):
            shutil.copytree(ROOT / d, root / d, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
        shutil.copy(ROOT / "pyproject.toml", root)
        (root / "third_party").symlink_to(ROOT / "third_party")
        names = sorted({t for m in chosen for t in m[4].split()})
        code, failed, text = pytest(root, " ".join(names))
        print("unmodified:", "pass" if code == 0 else text, flush=True)
        if code:
            sys.exit(1)
        for what, file, old, new, tests in chosen:
            src = (root / file).read_text()
            if src.count(old) != 1:
                sys.exit(f"{what}: the original text occurs {src.count(old)} times in {file}")
            (root / file).write_text(src.replace(old, new))
            t = now()
            code, failed, text = pytest(root, tests)
            (root / file).write_text(src)
            caught = code == 1 and any(f.startswith("FAILED") for f in failed)
            why = (failed[0].split(" - ", 1) if failed else [text.strip()[-200:]])
            rows.append({"bug": what, "file": file, "tests": tests.split(), "caught": caught,
                         "failing_test": why[0].replace("FAILED ", ""), "message": (why[1] if len(why) > 1 else "")[:160]})
            print("caught" if caught else "MISSED", f"{now() - t:5.0f} s", what, "|", rows[-1]["message"][:90], flush=True)
    if a.only and Path(a.out).exists():
        new = {r["bug"]: r for r in rows}
        old = {r["bug"]: r for r in json.loads(Path(a.out).read_text())["mutations"]}
        rows = [r for m in MUTATIONS if (r := new.get(m[0]) or old.get(m[0]))]
    s = system_info()
    save_json(a.out, {"packages": s["packages"], "python": s["python"], "planted": len(rows), "caught": sum(r["caught"] for r in rows), "mutations": rows})
    print(f"{sum(r['caught'] for r in rows)}/{len(rows)} caught")
    sys.exit(0 if all(r["caught"] for r in rows) else 1)


if __name__ == "__main__":
    main()
