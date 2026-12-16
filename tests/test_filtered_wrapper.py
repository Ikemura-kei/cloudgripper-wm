"""FilteredCloudGripperWrapper on the mock robot with a made-up scene: a free action goes through, a blocked one is zeroed."""
from types import SimpleNamespace

import numpy as np

from cloudgripper_wm import collision_filter as cf
from cloudgripper_wm.envs.cloudgripper_env import CloudGripperEnv
from cloudgripper_wm.envs.filtered_wrapper import CELL_PARK, FilteredCloudGripperWrapper
from cloudgripper_wm.envs.robot_pool import RobotPool


def test_blocked_action_is_zeroed():
    keep = {k: getattr(cf, k) for k in list(cf.CELL20) + ["_FRAME"]}
    half = 5 * cf.MM
    cube = SimpleNamespace(status="on_glass", on=None, height_mm=10, inferred_xy=None,
                           footprint_xy=np.array([[0.5, 0.5]]) + half * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]))
    scene = dict(cube_blue=cube)
    tracker = SimpleNamespace(start=lambda b, t: scene, step=lambda b, t: scene, refresh=lambda b, t: scene)
    RobotPool.configure(["robot20"])
    env = FilteredCloudGripperWrapper(CloudGripperEnv(use_mock=True, dwell_time=0, reset_dwell_time=0, max_delta=0.5), tracker=tracker)
    try:
        env.reset()
        u = env.unwrapped
        assert u._target_pos[4] == np.float32(0.825)  # reset opens the gripper (cell 20's open value): anything held drops
        assert np.allclose(u._target_pos[:3], (*CELL_PARK["robot20"], 1.0))  # and looks from the park, not over the glass
        env.step(np.float32([0, -0.45, 0, 0, 0]))  # to the glass centre at the top height: free
        env.step(np.float32([0.2, 0.2, 0, 0, 0]))  # sideways in the air: free
        assert np.allclose(u._target_pos[:2], [0.7, 0.7]) and env.n_blocked == 0
        env.step(np.float32([-0.2, -0.2, 0, 0, 0]))  # back over the cube, at the glass centre
        env.step(np.float32([0, 0, 0, 0, -0.725]))  # close in the air: free (open, the tips would go down around the cube)
        env.step(np.float32([0, 0, -0.4, 0, 0]))  # down to 16 mm, above the 10 mm cube: free
        env.step(np.float32([0, 0, -0.6, 0, 0]))  # down onto the cube: blocked, pose held
        assert env.n_blocked == 1 and np.isclose(u._target_pos[2], 0.6)
    finally:
        env.close()
        for k, val in keep.items():
            setattr(cf, k, val)


def test_blocked_step_does_not_wait():
    """A blocked step holds the pose, so it skips the dwell (Kei, 2026-12-14); the caller's dwell is kept for the next."""
    import types
    from cloudgripper_wm.envs import filtered_wrapper as fw
    seen = []
    inner = types.SimpleNamespace(dwell_time=0.7, _target_pos=np.array([0.5, 0.5, 0.0, 0.0, 0.1], np.float32),
                                  _restrict_xy=False, _gripper_range=(0.1, 0.825))
    inner.step = lambda a: seen.append(inner.dwell_time) or ({}, 0.0, False, False, {})
    w = fw.FilteredCloudGripperWrapper.__new__(fw.FilteredCloudGripperWrapper)
    w.env, w.states, w.held, w.soft, w.ignore, w.n_steps, w.n_blocked, w._log_path, w._name = inner, {}, [], (), (), 0, 0, None, "t"
    w._see = lambda: None
    type(w).unwrapped = property(lambda self: inner)
    verdicts = iter([types.SimpleNamespace(allowed=False, reason="blocked: test", held=[]),
                     types.SimpleNamespace(allowed=True, reason="free", held=[])])
    orig = fw.collision_filter.check
    fw.collision_filter.check = lambda *a, **k: next(verdicts)
    try:
        w.step(np.array([0, 0, -0.1, 0, 0], np.float32))
        w.step(np.array([0.1, 0, 0, 0, 0], np.float32))
    finally:
        fw.collision_filter.check = orig
        del type(w).unwrapped
    assert seen == [0.0, 0.7] and inner.dwell_time == 0.7
