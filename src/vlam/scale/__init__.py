"""Batched contact-task environments with one interface over three physics backends.

``make_env(task, backend, num_envs)`` returns a :class:`vlam.scale.api.BatchEnv` running on

* ``"cpu"``   C MuJoCo, float64, one or more worker processes
* ``"mjx"``   MJX (the JAX reimplementation), float32
* ``"warp"``  MuJoCo Warp, float32, with the controller, resets and randomization in Warp kernels too
"""

from vlam.scale.api import BatchEnv, make_env  # noqa: F401
