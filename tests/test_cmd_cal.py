from cloudgripper_wm.envs.cloudgripper_env import sent_command


def test_robot20_calibration():
    assert sent_command("robot20", 0.0, 0.825) == (8, 0.8)
    assert sent_command("robot20", 0.5, 0.45) == (92, 0.37)
    assert sent_command("robot20", 1.0, 1.0) == (176, 1.0)
    assert sent_command("robot20", 1.0, 0.1) == (176, 0.1)


def test_other_robots_unchanged():
    assert sent_command("robot23", 0.5, 0.825) == (90, 0.825)
