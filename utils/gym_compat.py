"""Load Gymnasium with the native MuJoCo bindings on Windows.

Gymnasium 0.29 discovers robotics plugins during import. If the optional
legacy mujoco_py package is installed it can try to compile into a read-only
Conda environment. The v1 Adroit environments use native mujoco instead.
"""
import sys
import warnings

_skip_legacy = sys.platform == "win32" and "mujoco_py" not in sys.modules
if _skip_legacy:
    sys.modules["mujoco_py"] = None
try:
    with warnings.catch_warnings():
        # Gymnasium 0.29 and the robotics plugin may both register the same
        # environment IDs. Keep all unrelated import warnings visible.
        warnings.filterwarnings("ignore", message=".*Overriding environment .* already in registry.*",
                                module=r"gymnasium\.envs\.registration")
        import gymnasium as gym
finally:
    if _skip_legacy:
        sys.modules.pop("mujoco_py", None)

__all__ = ["gym"]
