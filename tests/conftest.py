import os

os.environ.setdefault("MUJOCO_GL", "egl")

import pytest


@pytest.fixture(scope="session")
def env():
    from vlam.envs.tabletop import TabletopEnv

    return TabletopEnv(image_size=64, render=False)
