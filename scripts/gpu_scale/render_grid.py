"""Animated GIF of many MuJoCo Warp environments of one batch, drawn in a single scene.

The states come from the GPU run; C MuJoCo is used for rendering. A green or red tile marks the
outcome of each environment at the end of its episode.

    MUJOCO_GL=egl python scripts/gpu_scale/render_grid.py --task peg_in_hole --n 4096 --show 8
"""

import argparse

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vlam.contact import scenes as S
from vlam.scale import make_env
from vlam.scale import params as P
from vlam.scale.model import TaskModel
from vlam.scale.stats import RESULTS

SPACING = 1.25


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=S.TASKS, default="peg_in_hole")
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--show", type=int, default=8, help="environments per side of the drawn grid")
    ap.add_argument("--every", type=int, default=5, help="control ticks per frame")
    ap.add_argument("--width", type=int, default=720)
    ap.add_argument("--height", type=int, default=405)
    ap.add_argument("--ranges", default="full")
    ap.add_argument("--colors", type=int, default=96)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    k = a.show * a.show
    env = make_env(a.task, "warp", a.n, ranges=a.ranges, seed=5, auto_reset=False, track="off", device=a.device)
    env.reset()
    qpos = [env.get_state()["qpos"][:k]]
    for _ in range(0, env.tm.ticks, a.every):
        env.run(a.every)
        qpos.append(env.get_state()["qpos"][:k])
    r = env.drain()
    ok = r["success"][:k].astype(bool)
    p = env.params()[:k].astype(float)
    total = int(r["success"].sum())

    tm = TaskModel(a.task, lean=False)
    m, d = tm.model, mujoco.MjData(tm.model)
    m.vis.global_.offwidth, m.vis.global_.offheight = 2 * a.width, 2 * a.height
    fields = tm.fields(np, p)
    names = [f for f in ("body_pos", "geom_size") if f in fields]
    m.vis.map.zfar = 200.0
    renderer = mujoco.Renderer(m, 2 * a.height, 2 * a.width, max_geom=k * m.ngeom + 2 * k + 1)
    scn, opt, pert = renderer.scene, mujoco.MjvOption(), mujoco.MjvPerturb()
    side = (a.show - 1) * SPACING
    frames = []
    for f, q in enumerate(qpos):
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.35 + side * 0.5, side * 0.5, 0.15]
        cam.distance, cam.elevation, cam.azimuth = 1.12 * side + 1.4, -38.0, 215.0 + 14.0 * f / len(qpos)
        count = 0
        for i in range(k):
            for name in names:
                getattr(m, name)[:] = fields[name][i]
            d.qpos[:] = q[i]
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            offset = np.array([SPACING * (i // a.show), SPACING * (i % a.show), 0.0])
            if i == 0:
                mujoco.mj_camlight(m, d)
                mujoco.mjv_updateScene(m, d, opt, pert, cam, mujoco.mjtCatBit.mjCAT_ALL, scn)
            else:
                mujoco.mjv_addGeoms(m, d, opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC | mujoco.mjtCatBit.mjCAT_STATIC, scn)
                j = count
                for g in range(count, scn.ngeom):   # keep one floor
                    if scn.geoms[g].type != mujoco.mjtGeom.mjGEOM_PLANE:
                        scn.geoms[g].pos[:] += offset
                        j += 1
            count = scn.ngeom
        for g in range(scn.ngeom):      # each environment's own floor is replaced by one below the grid
            if scn.geoms[g].type == mujoco.mjtGeom.mjGEOM_PLANE:
                scn.geoms[g].rgba[3] = 0.0
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_BOX, np.array([60.0, 60.0, 0.01]),
                            np.array([side / 2, side / 2, -0.012]), np.eye(3).ravel(), np.array([0.74, 0.77, 0.82, 1.0], dtype=np.float32))
        scn.ngeom += 1
        if f == len(qpos) - 1:
            for i in range(k):
                mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_BOX, np.array([0.5, 0.5, 0.004]),
                                    np.array([0.35 + SPACING * (i // a.show), SPACING * (i % a.show), 0.0]), np.eye(3).ravel(),
                                    np.array([0.1, 0.62, 0.25, 1] if ok[i] else [0.85, 0.15, 0.15, 1], dtype=np.float32))
                scn.ngeom += 1
        im = Image.fromarray(renderer.render()).resize((a.width, a.height), Image.LANCZOS)
        dr = ImageDraw.Draw(im)
        font = ImageFont.load_default(size=15)
        t = min(f * a.every, env.tm.ticks) * env.tm.tick_dt
        text = f"MuJoCo Warp: {k} of {a.n:,} environments, t = {t:4.1f} s"
        if f == len(qpos) - 1:
            text += f"   success {total:,}/{a.n:,}"
        dr.rectangle([0, a.height - 26, a.width, a.height], fill=(20, 20, 20))
        dr.text((8, a.height - 22), text, fill=(240, 240, 240), font=font)
        frames.append(im)
    base = frames[len(frames) // 2].quantize(a.colors, method=Image.Quantize.MEDIANCUT)
    last = frames[-1].quantize(a.colors)
    gif = [x.quantize(palette=base, dither=Image.Dither.NONE) for x in frames[:-1]] + [last]
    out = a.out or str(RESULTS / "media" / f"{a.task}_grid.gif")
    import pathlib
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    gif[0].save(out, save_all=True, append_images=gif[1:], duration=[90] * (len(gif) - 1) + [2500], loop=0, optimize=True)
    print("wrote", out, round(pathlib.Path(out).stat().st_size / 1e6, 2), "MB", len(gif), "frames; success", total, "of", a.n, P.get_ranges(a.ranges).name)


if __name__ == "__main__":
    main()
