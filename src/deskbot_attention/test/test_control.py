"""Gaze and attention math. No ROS graph and no camera."""

import math
from collections import namedtuple

import pytest

from deskbot_attention.control import (
    CAMERA_FRAME,
    HEAD_FRAME,
    AttentionCommand,
    AttentionMachine,
    GazeConfig,
    GazeMemory,
    GazeMotion,
    SearchConfig,
    SearchSnapshot,
    accept_look_frame,
    advance_motion,
    attention_cycle,
    command_return_home,
    camera_target_angle,
    consider_look,
    exit_direction,
    face_stamp_is_stale,
    image_angle_offset,
    interpolate_pose,
    normalized_error,
    pick_largest_face,
    record_pose,
    record_target_sample,
    resolve_attention,
    search_head_target,
    seed_motion,
    should_return_home,
    step_attention,
    update_look_goal,
)

Box = namedtuple('Box', 'x y width height')

PAN_LIMIT = 0.5
TILT_LIMIT = 0.35


def test_largest_face_is_biggest_box():
    small = Box(0, 0, 10, 10)       # 100
    wide = Box(1, 1, 50, 10)        # 500
    tall = Box(2, 2, 20, 40)        # 800
    assert pick_largest_face([small, wide, tall]) is tall
    assert pick_largest_face([tall, wide, small]) is tall


def test_largest_face_tie_keeps_the_first():
    first = Box(0, 0, 10, 20)
    second = Box(30, 30, 20, 10)
    assert pick_largest_face([first, second]) is first


def test_largest_face_ignores_empty_and_non_positive_area():
    assert pick_largest_face([]) is None
    assert pick_largest_face([Box(0, 0, 0, 40), Box(0, 0, -5, 5)]) is None
    real = Box(0, 0, 2, 2)
    assert pick_largest_face([Box(0, 0, 0, 10), real]) is real


def test_error_is_normalized_to_unit_range():
    # 640x480 center is (320, 240). This box is centered on it.
    centered = Box(300, 220, 40, 40)
    assert normalized_error(centered, 640, 480) == pytest.approx((0.0, 0.0))
    # Face center on the right edge.
    right = Box(620, 220, 40, 40)
    assert normalized_error(right, 640, 480) == pytest.approx((1.0, 0.0))
    # Face center above the image. The axis is clipped to -1.
    above = Box(300, -80, 40, 40)
    assert normalized_error(above, 640, 480) == pytest.approx((0.0, -1.0))


def _track_config(**overrides) -> GazeConfig:
    config = GazeConfig(
        goal_smoothing=1.0,
        pan_sign=1.0,
        tilt_sign=1.0,
        deadband_enter=0.15,
        deadband_exit=0.05,
        hfov_deg=52.0,
        vfov_deg=41.0,
        pan_limit=PAN_LIMIT,
        tilt_limit=TILT_LIMIT,
    )
    if not overrides:
        return config
    values = {field: getattr(config, field) for field in config.__dataclass_fields__}
    values.update(overrides)
    return GazeConfig(**values)


def _look(motion, config, frame, x, y, capture_pan=0.0, capture_tilt=0.0):
    update_look_goal(
        motion, frame=frame, x=x, y=y,
        capture_pan=capture_pan, capture_tilt=capture_tilt, config=config)


def test_image_center_is_zero_and_edge_is_half_fov():
    # x = 0 is the optical axis. x = 1 is the edge, so the offset is fov/2.
    assert image_angle_offset(0.0, 52.0, 1.0) == pytest.approx(0.0)
    assert image_angle_offset(0.0, 41.0, -1.0) == pytest.approx(0.0)
    assert image_angle_offset(1.0, 52.0, 1.0) == pytest.approx(math.radians(52.0) / 2.0)
    assert image_angle_offset(1.0, 41.0, 1.0) == pytest.approx(math.radians(41.0) / 2.0)
    # pan_sign / tilt_sign use the same direction as the old step math.
    assert image_angle_offset(1.0, 52.0, -1.0) == pytest.approx(-math.radians(52.0) / 2.0)
    assert image_angle_offset(-1.0, 41.0, -1.0) == pytest.approx(math.radians(41.0) / 2.0)
    assert image_angle_offset(-0.5, 52.0, 1.0) == pytest.approx(
        -math.atan(0.5 * math.tan(math.radians(26.0))))

    # Half of the 41 deg vertical field is 0.358 rad, just past the riser
    # tilt limit, so this case uses a wider limit and checks the raw offset.
    config = _track_config(pan_sign=-1.0, tilt_sign=1.0, tilt_limit=1.0)
    motion = GazeMotion()
    seed_motion(motion, 0.0, 0.0, config)
    _look(motion, config, CAMERA_FRAME, 1.0, -1.0, capture_pan=0.0, capture_tilt=0.0)
    assert motion.pan.goal == pytest.approx(-math.radians(52.0) / 2.0)
    assert motion.tilt.goal == pytest.approx(-math.radians(41.0) / 2.0)


def test_capture_pose_interpolates_and_falls_back_to_the_latest():
    history = []
    record_pose(history, 1.0, 0.0, 0.10)
    record_pose(history, 1.2, 0.40, -0.10)
    record_pose(history, 1.4, 0.80, -0.30)
    pan, tilt, fell_back = interpolate_pose(history, 1.1)
    assert fell_back is False
    assert pan == pytest.approx(0.20)
    assert tilt == pytest.approx(0.0)
    pan, tilt, fell_back = interpolate_pose(history, 1.0)
    assert fell_back is False
    assert (pan, tilt) == pytest.approx((0.0, 0.10))
    pan, tilt, fell_back = interpolate_pose(history, 1.4)
    assert fell_back is False
    assert (pan, tilt) == pytest.approx((0.80, -0.30))
    # A stamp ahead of the window (clock skew) uses the newest sample,
    # not the nearest endpoint and not the oldest.
    pan, tilt, fell_back = interpolate_pose(history, 9.0)
    assert fell_back is True
    assert (pan, tilt) == pytest.approx((0.80, -0.30))
    pan, tilt, fell_back = interpolate_pose(history, 0.2)
    assert fell_back is True
    assert (pan, tilt) == pytest.approx((0.80, -0.30))
    # Samples older than ~2 s are dropped, so a stamp in that gap falls back.
    record_pose(history, 4.0, 0.15, 0.25)
    assert all(sample[0] >= 2.0 for sample in history)
    pan, tilt, fell_back = interpolate_pose(history, 1.2)
    assert fell_back is True
    assert (pan, tilt) == pytest.approx((0.15, 0.25))


def test_hysteresis_ignores_center_noise_and_axes_are_independent():
    config = _track_config()
    motion = GazeMotion()
    seed_motion(motion, 0.30, -0.10, config)
    # Noise under deadband_enter does not move a settled axis.
    _look(motion, config, CAMERA_FRAME, 0.10, -0.12, capture_pan=0.30, capture_tilt=-0.10)
    assert motion.pan.settled is True and motion.tilt.settled is True
    assert motion.pan.goal == pytest.approx(0.30)
    assert motion.tilt.goal == pytest.approx(-0.10)
    _look(motion, config, CAMERA_FRAME, -0.14, 0.14, capture_pan=0.30, capture_tilt=-0.10)
    assert motion.pan.goal == pytest.approx(0.30)
    assert motion.tilt.goal == pytest.approx(-0.10)

    # Pan crosses enter. Tilt is still noise, so it stays put.
    _look(motion, config, CAMERA_FRAME, 0.20, 0.02, capture_pan=0.30, capture_tilt=-0.10)
    assert motion.pan.settled is False
    assert motion.tilt.settled is True
    assert motion.tilt.goal == pytest.approx(-0.10)
    pan_moving = 0.30 + image_angle_offset(0.20, 52.0, 1.0)
    assert motion.pan.goal == pytest.approx(pan_moving)

    # Still above exit, so the pan goal keeps tracking. Tilt stays settled.
    _look(motion, config, CAMERA_FRAME, 0.08, -0.04, capture_pan=0.30, capture_tilt=-0.10)
    assert motion.pan.settled is False
    assert motion.tilt.settled is True
    assert motion.pan.goal == pytest.approx(0.30 + image_angle_offset(0.08, 52.0, 1.0))
    assert motion.tilt.goal == pytest.approx(-0.10)

    # Under exit the axis settles. A later sample under enter does not move it.
    _look(motion, config, CAMERA_FRAME, 0.04, 0.0, capture_pan=0.30, capture_tilt=-0.10)
    assert motion.pan.settled is True
    frozen = motion.pan.goal
    _look(motion, config, CAMERA_FRAME, 0.12, 0.0, capture_pan=0.30, capture_tilt=-0.10)
    assert motion.pan.settled is True
    assert motion.pan.goal == pytest.approx(frozen)
    assert motion.tilt.goal == pytest.approx(-0.10)


def test_head_goal_is_clamped_and_has_no_deadband():
    config = _track_config()
    motion = GazeMotion()
    seed_motion(motion, 0.0, 0.0, config)
    # 5.0 and -3.0 sit past the joint limits. Search publishes them raw;
    # the gaze goal is what gets clamped.
    _look(motion, config, HEAD_FRAME, 5.0, -3.0)
    assert motion.pan.goal == pytest.approx(PAN_LIMIT)
    assert motion.tilt.goal == pytest.approx(-TILT_LIMIT)
    assert motion.pan.settled is False and motion.tilt.settled is False


def test_return_home_waits_for_timeout_and_then_uses_the_trajectory():
    easing = GazeConfig(return_to_center=True, head_max_vel=1.0, max_accel=6.0)
    assert should_return_home(4.9, easing) is False
    assert should_return_home(5.0, easing) is True
    holding = GazeConfig(return_to_center=False)
    assert should_return_home(10.0, holding) is False

    motion = GazeMotion()
    # A pose outside the limits is clamped when the trajectory is seeded.
    seed_motion(motion, 1.5, -0.5, easing)
    assert motion.pan.position == pytest.approx(PAN_LIMIT)
    assert motion.tilt.position == pytest.approx(-TILT_LIMIT)
    assert command_return_home(motion) is True
    assert command_return_home(motion) is False
    assert motion.pan.goal == pytest.approx(0.0)
    assert motion.tilt.goal == pytest.approx(0.0)
    dt = 0.02
    previous_pan_v = 0.0
    previous_tilt_v = 0.0
    previous_pan = motion.pan.position
    previous_tilt = motion.tilt.position
    for _ in range(400):
        advance_motion(motion, dt, easing)
        assert abs(motion.pan.velocity) <= 1.0 + 1e-9
        assert abs(motion.tilt.velocity) <= 1.0 + 1e-9
        assert abs(motion.pan.velocity - previous_pan_v) <= 6.0 * dt + 1e-6
        assert abs(motion.tilt.velocity - previous_tilt_v) <= 6.0 * dt + 1e-6
        # Homing does not cross through the center.
        assert motion.pan.position <= previous_pan + 1e-9
        assert motion.tilt.position >= previous_tilt - 1e-9
        assert motion.pan.position >= -1e-9
        assert motion.tilt.position <= 1e-9
        previous_pan_v = motion.pan.velocity
        previous_tilt_v = motion.tilt.velocity
        previous_pan = motion.pan.position
        previous_tilt = motion.tilt.position
    assert motion.pan.position == pytest.approx(0.0, abs=1e-4)
    assert motion.tilt.position == pytest.approx(0.0, abs=1e-4)


def test_trajectory_limits_no_overshoot_and_a_goal_change_stays_smooth():
    config = GazeConfig(track_max_vel=1.5, head_max_vel=1.0, max_accel=6.0, pan_limit=2.0)
    motion = GazeMotion()
    seed_motion(motion, 0.0, 0.0, config)
    motion.pan.goal = 1.0
    motion.tilt.goal = 0.0
    motion.mode = 'track'
    dt = 1.0 / 50.0
    previous_v = 0.0
    previous = 0.0
    reached = False
    for _ in range(200):
        advance_motion(motion, dt, config)
        assert abs(motion.pan.velocity) <= 1.5 + 1e-9
        assert abs(motion.pan.velocity - previous_v) <= 6.0 * dt + 1e-6
        assert motion.pan.position <= 1.0 + 1e-9
        assert motion.pan.position + 1e-9 >= previous
        previous_v = motion.pan.velocity
        previous = motion.pan.position
        if abs(motion.pan.position - 1.0) < 1e-4 and abs(motion.pan.velocity) < 1e-4:
            reached = True
            break
    assert reached

    # Reverse to a new goal while still fast. Speed and acceleration stay
    # capped, the position does not jump, and the new goal is reached.
    motion.pan.goal = 1.0
    motion.pan.position = 0.2
    motion.pan.velocity = 1.2
    motion.pan.goal = -0.2
    previous_v = motion.pan.velocity
    previous = motion.pan.position
    reached = False
    for _ in range(400):
        advance_motion(motion, dt, config)
        assert abs(motion.pan.velocity) <= 1.5 + 1e-9
        assert abs(motion.pan.velocity - previous_v) <= 6.0 * dt + 1e-6
        assert abs(motion.pan.position - previous) <= 1.5 * dt + 1e-6
        previous_v = motion.pan.velocity
        previous = motion.pan.position
        if abs(motion.pan.position - (-0.2)) < 1e-3 and abs(motion.pan.velocity) < 1e-3:
            reached = True
            break
    assert reached
    # Once there, further ticks do not leave the goal.
    for _ in range(20):
        advance_motion(motion, dt, config)
        assert motion.pan.position == pytest.approx(-0.2, abs=1e-4)
        assert motion.pan.velocity == pytest.approx(0.0, abs=1e-4)


def test_smoothing_resets_when_the_target_changes():
    config = _track_config(goal_smoothing=0.5)
    motion = GazeMotion()
    seed_motion(motion, 0.0, 0.0, config)
    _look(motion, config, CAMERA_FRAME, 1.0, 0.0, capture_pan=0.0, capture_tilt=0.0)
    raw_edge = image_angle_offset(1.0, 52.0, 1.0)
    assert motion.pan.goal == pytest.approx(raw_edge)
    _look(motion, config, CAMERA_FRAME, 0.6, 0.0, capture_pan=0.0, capture_tilt=0.0)
    raw_mid = image_angle_offset(0.6, 52.0, 1.0)
    blended = 0.5 * raw_mid + 0.5 * raw_edge
    assert motion.pan.goal == pytest.approx(blended)
    assert motion.pan.goal != pytest.approx(raw_mid)

    # A head waypoint is a new target. The goal snaps to it, then the
    # trajectory is what moves. It is not blended with the camera aim.
    _look(motion, config, HEAD_FRAME, 0.25, -0.10)
    assert motion.pan.goal == pytest.approx(0.25)
    assert motion.tilt.goal == pytest.approx(-0.10)

    # Back to the camera. The first sample is raw again.
    _look(motion, config, CAMERA_FRAME, 1.0, 0.0, capture_pan=0.0, capture_tilt=0.0)
    assert motion.pan.goal == pytest.approx(raw_edge)
    # The same camera pursuit blends the next sample.
    _look(motion, config, CAMERA_FRAME, 0.6, 0.0, capture_pan=0.0, capture_tilt=0.0)
    assert motion.pan.goal == pytest.approx(blended)


def test_settled_head_publishes_nothing():
    config = GazeConfig(track_max_vel=1.5, max_accel=6.0)
    motion = GazeMotion()
    seed_motion(motion, 0.20, -0.10, config)
    motion.pan.goal = 0.20
    motion.tilt.goal = -0.10
    motion.mode = 'track'
    for _ in range(10):
        assert advance_motion(motion, 0.02, config) is None
    # Center noise does not change the goal, so the command stays quiet.
    _look(motion, config, CAMERA_FRAME, 0.10, -0.10, capture_pan=0.20, capture_tilt=-0.10)
    assert advance_motion(motion, 0.02, config) is None


def test_camera_normalized_frame_is_accepted():
    warned: set[str] = set()
    assert accept_look_frame(CAMERA_FRAME, warned) is None
    assert warned == set()


def test_other_frame_warns_once_and_is_ignored():
    warned: set[str] = set()
    assert accept_look_frame('base_link', warned) == 'frame base_link not supported yet'
    assert accept_look_frame('base_link', warned) is None
    assert accept_look_frame('map', warned) == 'frame map not supported yet'
    assert 'base_link' in warned and 'map' in warned
    assert CAMERA_FRAME not in warned


def test_point_carries_source_and_priority_without_using_priority():
    low = AttentionCommand(
        kind='point', id='mark', x=0.2, y=-0.4, source='brain', priority=1)
    high = AttentionCommand(
        kind='point', id='mark', x=0.2, y=-0.4, source='brain', priority=9)
    first = attention_cycle(low, [], publish_look=True, point_done=False)
    second = attention_cycle(high, [], publish_look=True, point_done=False)
    assert first.status == 'done point'
    assert first.publish_look is True
    assert first.source == 'brain'
    assert first.priority == 1
    assert (first.look_x, first.look_y) == pytest.approx((0.2, -0.4))
    # A higher priority does not change the point. The head still aims there once.
    assert (second.look_x, second.look_y) == pytest.approx((first.look_x, first.look_y))
    assert second.priority == 9


def test_point_is_clamped_and_source_survives():
    command = AttentionCommand(
        kind='point', id='', x=2.0, y=-3.0, source='test', priority=4)
    decision = attention_cycle(command, [], publish_look=True, point_done=False)
    assert decision.status == 'done point'
    assert decision.source == 'test'
    assert decision.priority == 4
    assert (decision.look_x, decision.look_y) == pytest.approx((1.0, -1.0))


def test_timer_does_not_publish_look_at():
    face = Box(620, 220, 40, 40)
    command = AttentionCommand(
        kind='largest_face', id='main', source='brain', priority=2)
    cycle = attention_cycle(
        command, [face], publish_look=False, point_done=False)
    assert cycle.publish_look is False
    assert cycle.look_x is None and cycle.look_y is None
    assert cycle.status == 'tracking largest_face main'
    assert cycle.source == 'brain'
    assert cycle.priority == 2


def test_fresh_faces_publish_look_at_once_per_message():
    face = Box(620, 220, 40, 40)
    command = AttentionCommand(
        kind='largest_face', id='main', source='test', priority=1)
    cycle = attention_cycle(
        command, [face], publish_look=True, point_done=False)
    assert cycle.publish_look is True
    assert (cycle.look_x, cycle.look_y) == pytest.approx((1.0, 0.0))


def test_stale_faces_are_ignored():
    assert face_stamp_is_stale(50, None) is False
    assert face_stamp_is_stale(100, 100) is True
    assert face_stamp_is_stale(99, 100) is True
    assert face_stamp_is_stale(101, 100) is False
    previous = 1_000
    assert face_stamp_is_stale(1_000, previous) is True
    assert face_stamp_is_stale(999, previous) is True
    # An ignored stamp must not become the new baseline.
    assert previous == 1_000


def test_equal_people_stamp_is_stale():
    # /people uses the same check, with its own previous stamp.
    assert face_stamp_is_stale(2_000, None) is False
    assert face_stamp_is_stale(2_000, 2_000) is True
    assert face_stamp_is_stale(1_999, 2_000) is True
    assert face_stamp_is_stale(2_001, 2_000) is False


def test_point_is_published_exactly_once():
    command = AttentionCommand(
        kind='point', id='mark', x=0.25, y=-0.5, source='brain', priority=3)
    shot = attention_cycle(command, [], publish_look=True, point_done=False)
    assert shot.publish_look is True
    assert shot.status == 'done point'
    assert shot.source == 'brain'
    assert shot.priority == 3
    assert (shot.look_x, shot.look_y) == pytest.approx((0.25, -0.5))
    # The timer and any later face frame must not send it again.
    timer = attention_cycle(
        command, [Box(0, 0, 40, 40)], publish_look=False, point_done=True)
    later_face = attention_cycle(
        command, [Box(0, 0, 80, 80)], publish_look=True, point_done=True)
    assert timer.publish_look is False
    assert later_face.publish_look is False
    assert timer.look_x is None and later_face.look_x is None
    assert timer.status == 'done point'
    assert later_face.status == 'done point'
    # The next request is a new one-shot.
    again = attention_cycle(command, [], publish_look=True, point_done=False)
    assert again.publish_look is True
    assert (again.look_x, again.look_y) == pytest.approx((0.25, -0.5))


def test_largest_face_becomes_a_look_point_and_keeps_the_caller():
    face = Box(620, 220, 40, 40)
    command = AttentionCommand(
        kind='largest_face', id='main', source='brain', priority=2)
    decision = resolve_attention(command, [Box(0, 0, 10, 10), face])
    assert decision.status == 'tracking largest_face main'
    assert decision.source == 'brain'
    assert decision.priority == 2
    assert (decision.look_x, decision.look_y) == pytest.approx((1.0, 0.0))


def test_largest_face_with_no_box_is_lost_and_keeps_source():
    command = AttentionCommand(
        kind='largest_face', id='main', source='test', priority=0)
    decision = resolve_attention(command, [])
    assert decision.status == 'lost largest_face main'
    assert decision.look_x is None and decision.look_y is None
    assert decision.source == 'test'
    assert decision.priority == 0


Person = namedtuple(
    'Person', 'track_id person_id name state score x y width height')


def test_person_name_match_is_case_insensitive():
    ada = Person('t1', 'uuid-ada', '  Ada ', 'KNOWN', 0.8, 620, 220, 40, 40)
    command = AttentionCommand(
        kind='person', id='ada', source='brain', priority=7)
    decision = resolve_attention(command, [], 640, 480, [ada])
    assert decision.status == 'tracking person ada'
    assert decision.source == 'brain'
    assert decision.priority == 7
    assert (decision.look_x, decision.look_y) == pytest.approx(
        normalized_error(ada, 640, 480))


def test_person_id_match():
    ada = Person('t1', 'uuid-ada', 'Ada', 'KNOWN', 0.8, 100, 100, 20, 20)
    command = AttentionCommand(
        kind='person', id='uuid-ada', source='test', priority=1)
    decision = resolve_attention(command, [], 640, 480, [ada])
    assert decision.status == 'tracking person uuid-ada'
    assert (decision.look_x, decision.look_y) == pytest.approx(
        normalized_error(ada, 640, 480))


def test_track_id_match():
    unknown = Person('t3', '', '', 'TENTATIVE', 0.0, 10, 10, 30, 40)
    command = AttentionCommand(
        kind='person', id='t3', source='test', priority=2)
    decision = resolve_attention(command, [], 640, 480, [unknown])
    assert decision.status == 'tracking person t3'
    assert decision.priority == 2
    assert (decision.look_x, decision.look_y) == pytest.approx(
        normalized_error(unknown, 640, 480))


def test_duplicate_names_choose_the_largest_box():
    small = Person('t1', 'id-a', 'Sam', 'KNOWN', 0.7, 0, 0, 10, 10)
    large = Person('t2', 'id-b', 'sam', 'KNOWN', 0.9, 200, 200, 100, 80)
    command = AttentionCommand(kind='person', id='SAM', source='brain', priority=4)
    decision = resolve_attention(command, [], 640, 480, [small, large])
    assert decision.status == 'tracking person SAM'
    assert (decision.look_x, decision.look_y) == pytest.approx(
        normalized_error(large, 640, 480))


def test_name_wins_over_person_id():
    by_name = Person('t1', 'other', 'abc', 'KNOWN', 0.5, 0, 0, 50, 50)
    by_id = Person('t2', 'abc', 'Zoe', 'KNOWN', 0.5, 400, 0, 80, 80)
    command = AttentionCommand(kind='person', id='abc', source='test', priority=0)
    decision = resolve_attention(command, [], 640, 480, [by_id, by_name])
    assert (decision.look_x, decision.look_y) == pytest.approx(
        normalized_error(by_name, 640, 480))


def test_person_not_found_is_lost():
    present = Person('t1', 'uuid-ada', 'Ada', 'KNOWN', 0.8, 0, 0, 40, 40)
    command = AttentionCommand(
        kind='person', id='missing', source='brain', priority=7)
    decision = resolve_attention(command, [Box(300, 220, 40, 40)], 640, 480, [present])
    assert decision.status == 'lost person missing'
    assert decision.look_x is None and decision.look_y is None
    assert decision.source == 'brain'
    assert decision.priority == 7


def test_person_timer_does_not_publish_look_at():
    ada = Person('t1', 'uuid-ada', 'Ada', 'KNOWN', 0.8, 620, 220, 40, 40)
    command = AttentionCommand(
        kind='person', id='Ada', source='test', priority=3)
    cycle = attention_cycle(
        command, [], publish_look=False, point_done=False, people=[ada])
    assert cycle.publish_look is False
    assert cycle.look_x is None and cycle.look_y is None
    assert cycle.status == 'tracking person Ada'
    assert cycle.source == 'test'
    assert cycle.priority == 3
    fresh = attention_cycle(
        command, [], publish_look=True, point_done=False, people=[ada])
    assert fresh.publish_look is True
    assert (fresh.look_x, fresh.look_y) == pytest.approx(normalized_error(ada, 640, 480))


def test_object_is_not_resolved_and_keeps_source():
    command = AttentionCommand(
        kind='object', id='cup', source='test', priority=3)
    decision = resolve_attention(command, [Box(0, 0, 80, 80)])
    assert decision.status == 'lost object cup'
    assert decision.look_x is None and decision.look_y is None
    assert decision.source == 'test'
    assert decision.priority == 3


def test_none_is_idle_and_still_carries_source():
    command = AttentionCommand(kind='none', source='brain', priority=1)
    decision = resolve_attention(command, [Box(0, 0, 40, 40)])
    assert decision.status == 'idle'
    assert decision.look_x is None and decision.look_y is None
    assert decision.source == 'brain'
    assert decision.priority == 1


def test_head_frame_is_accepted_without_a_warning():
    warned: set[str] = set()
    assert accept_look_frame(HEAD_FRAME, warned) is None
    assert warned == set()
    assert accept_look_frame(CAMERA_FRAME, warned) is None
    assert warned == set()


def test_camera_stamp_older_than_last_head_is_accepted():
    # Capture time is behind a head target stamped "now". Same-frame
    # stale checks must not compare those two clocks.
    memory = GazeMemory()
    assert consider_look(memory, HEAD_FRAME, 0.4, -0.2, 5_000)
    assert consider_look(memory, CAMERA_FRAME, -0.25, 0.1, 100)
    assert memory.target_frame == CAMERA_FRAME
    assert memory.target_x == pytest.approx(-0.25)
    assert memory.target_y == pytest.approx(0.1)
    assert memory.last_head_ns == 5_000
    assert memory.last_camera_ns == 100


def test_same_frame_stamp_does_not_replace_the_other_target():
    memory = GazeMemory()
    assert consider_look(memory, CAMERA_FRAME, 0.2, 0.0, 100)
    # Head stamp 50 is older than the camera stamp and is still new for head.
    assert consider_look(memory, HEAD_FRAME, 0.4, 0.1, 50)
    assert memory.target_frame == HEAD_FRAME
    # Equal camera stamp is a duplicate frame, so the head target stays.
    assert not consider_look(memory, CAMERA_FRAME, -0.5, 0.0, 100)
    assert memory.target_frame == HEAD_FRAME
    assert memory.target_x == pytest.approx(0.4)
    # Equal head stamp is also stale.
    assert not consider_look(memory, HEAD_FRAME, 0.9, 0.0, 50)
    assert memory.target_x == pytest.approx(0.4)


def test_camera_point_replaces_an_active_head_target_immediately():
    memory = GazeMemory()
    assert consider_look(memory, HEAD_FRAME, 0.3, -0.1, 10)
    assert consider_look(memory, CAMERA_FRAME, 0.8, -0.2, 11)
    assert memory.has_target is True
    assert memory.target_frame == CAMERA_FRAME
    assert (memory.target_x, memory.target_y) == pytest.approx((0.8, -0.2))
    # The replacement is the other way too. One target, whichever frame.
    assert consider_look(memory, HEAD_FRAME, -0.4, 0.2, 12)
    assert memory.target_frame == HEAD_FRAME
    assert (memory.target_x, memory.target_y) == pytest.approx((-0.4, 0.2))


def test_search_target_is_not_clamped():
    # 1.1 + 0.3 and 0.35 + 0.3 sit past the gaze limits. Search publishes
    # that pose; gaze_node is the only clamp.
    snapshot = SearchSnapshot(
        lost_since_s=0.0, pan=1.1, tilt=0.35,
        exit_pan_dir=1.0, exit_tilt_dir=1.0, skip_exit=False)
    assert search_head_target(
        snapshot, 0.1, SearchConfig(),
    ) == pytest.approx((1.4, 0.65))


def _face_command():
    return AttentionCommand(
        kind='largest_face', id='main', source='test', priority=1)


def _track_faces(machine, command, samples, face):
    last = None
    for time_s, pan, tilt in samples:
        last = step_attention(
            machine, command, now_s=time_s, event='faces', faces=[face],
            pan=pan, tilt=tilt)
        # Gaze publishes this after the look point. The numbers here are
        # target angles, not the servo pose. The pan/tilt arguments above
        # are the head, and these tests set them equal unless a case says
        # otherwise.
        record_target_sample(machine, time_s, pan, tilt)
    return last


def test_camera_target_angle_stays_raw_when_the_goal_is_smoothed_or_held():
    config = GazeConfig(goal_smoothing=0.5, deadband_enter=0.15, pan_sign=-1.0)
    first = camera_target_angle(0.8, 0.0, 0.0, 0.0, config)
    motion = GazeMotion()
    update_look_goal(
        motion, frame=CAMERA_FRAME, x=0.8, y=0.0,
        capture_pan=0.0, capture_tilt=0.0, config=config)
    assert motion.pan.goal == pytest.approx(first[0])
    second = camera_target_angle(0.2, 0.0, 0.0, 0.0, config)
    update_look_goal(
        motion, frame=CAMERA_FRAME, x=0.2, y=0.0,
        capture_pan=0.0, capture_tilt=0.0, config=config)
    # The published target angle is the new measurement. The goal is blended.
    assert second[0] != pytest.approx(first[0])
    assert motion.pan.goal == pytest.approx(0.5 * second[0] + 0.5 * first[0])
    # An error under deadband_exit settles the axis. The next sample inside
    # the enter band leaves the smoothed goal alone. The raw angle still moves.
    update_look_goal(
        motion, frame=CAMERA_FRAME, x=0.04, y=0.0,
        capture_pan=0.0, capture_tilt=0.0, config=config)
    assert motion.pan.settled is True
    before = motion.pan.goal
    held = camera_target_angle(0.10, 0.0, 0.40, 0.0, config)
    update_look_goal(
        motion, frame=CAMERA_FRAME, x=0.10, y=0.0,
        capture_pan=0.40, capture_tilt=0.0, config=config)
    assert abs(0.10) < config.deadband_enter
    assert motion.pan.goal == pytest.approx(before)
    assert held[0] != pytest.approx(before)


def test_exit_burst_follows_target_angle_velocity_not_image_x():
    # The face sits on the left, so image x is negative. The target angle's
    # pan velocity is positive, so the exit step goes positive anyway.
    left = Box(0, 220, 40, 40)
    command = _face_command()
    machine = AttentionMachine()
    tracked = _track_faces(machine, command, [
        (0.00, 0.00, 0.00),
        (0.25, 0.10, -0.02),
        (0.50, 0.20, -0.04),
    ], left)
    assert tracked is not None
    assert tracked.look_x < 0.0
    assert machine.image_history[-1][1] < 0.0

    loss = step_attention(
        machine, command, now_s=0.55, event='faces', faces=[])
    assert loss.status == 'searching largest_face main'
    assert loss.publish_look is False
    assert machine.snapshot is not None
    assert machine.snapshot.skip_exit is False
    assert machine.snapshot.exit_pan_dir == 1.0
    assert machine.snapshot.exit_tilt_dir == -1.0
    assert machine.snapshot.pan == pytest.approx(0.20)
    assert machine.snapshot.tilt == pytest.approx(-0.04)
    # The image history was tracking-only. It is not a queue of look points.
    assert machine.image_history == []

    tick = step_attention(
        machine, command, now_s=0.70, event='timer', faces=[])
    assert tick.publish_look is True
    assert tick.look_frame == HEAD_FRAME
    assert tick.look_x == pytest.approx(0.50)
    assert tick.look_y == pytest.approx(-0.34)
    # The next tick recomputes the same pose. Nothing was queued.
    again = step_attention(
        machine, command, now_s=0.90, event='timer', faces=[])
    assert (again.look_x, again.look_y) == pytest.approx((tick.look_x, tick.look_y))
    assert again.status == 'searching largest_face main'


def test_exit_speed_under_the_minimum_skips_to_the_sweep():
    samples = [(0.0, 0.0, 0.0), (0.5, 0.025, 0.0)]
    pan_dir, tilt_dir, skip = exit_direction(samples, 0.5)
    assert (pan_dir, tilt_dir, skip) == (1.0, 0.0, False)
    # 0.048 rad/s is under the floor, and there is no head gap to fall back on.
    slow = [(0.0, 0.0, 0.0), (0.5, 0.024, 0.0)]
    assert exit_direction(slow, 0.5)[2] is True

    face = Box(300, 220, 40, 40)
    command = _face_command()
    machine = AttentionMachine()
    # 0.01 rad over 0.4 s is 0.025 rad/s, under the 0.05 floor. Both
    # samples sit inside the 0.5 s window that ends at the loss.
    _track_faces(machine, command, [
        (0.10, 0.20, -0.10),
        (0.50, 0.21, -0.10),
    ], face)
    loss = step_attention(
        machine, command, now_s=0.55, event='faces', faces=[])
    assert loss.status == 'searching largest_face main'
    assert machine.snapshot is not None
    assert machine.snapshot.skip_exit is True
    # Still inside the burst clock, but both speeds were under 0.05 rad/s,
    # so the target is the sweep extreme and tilt stays put.
    tick = step_attention(
        machine, command, now_s=0.70, event='timer', faces=[])
    assert tick.look_frame == HEAD_FRAME
    assert tick.look_x == pytest.approx(0.51)
    assert tick.look_y == pytest.approx(-0.10)
    # One sweep_half_s later the pan side flips. Tilt is still held.
    flip = step_attention(
        machine, command, now_s=1.55, event='timer', faces=[])
    assert flip.status == 'searching largest_face main'
    assert flip.look_x == pytest.approx(-0.09)
    assert flip.look_y == pytest.approx(-0.10)


def test_search_timeout_becomes_lost_and_stops_look_at():
    face = Box(300, 220, 40, 40)
    command = _face_command()
    machine = AttentionMachine()
    _track_faces(machine, command, [(0.0, 0.2, 0.0), (0.2, 0.2, 0.0)], face)
    loss = step_attention(
        machine, command, now_s=0.3, event='faces', faces=[])
    assert loss.status == 'searching largest_face main'
    still = step_attention(
        machine, command, now_s=3.29, event='timer', faces=[])
    assert still.status == 'searching largest_face main'
    assert still.publish_look is True
    done = step_attention(
        machine, command, now_s=3.30, event='timer', faces=[])
    assert done.status == 'lost largest_face main'
    assert done.publish_look is False
    assert done.look_x is None
    assert machine.phase == 'lost'


def test_reacquire_during_exit_burst_returns_to_tracking():
    left = Box(0, 220, 40, 40)
    command = _face_command()
    machine = AttentionMachine()
    _track_faces(machine, command, [
        (0.00, 0.00, 0.00),
        (0.25, 0.10, -0.02),
        (0.50, 0.20, -0.04),
    ], left)
    step_attention(machine, command, now_s=0.55, event='faces', faces=[])
    burst = step_attention(
        machine, command, now_s=0.70, event='timer', faces=[])
    assert burst.look_frame == HEAD_FRAME
    assert burst.look_y == pytest.approx(-0.34)
    back = step_attention(
        machine, command, now_s=0.80, event='faces', faces=[left])
    assert back.status == 'tracking largest_face main'
    assert back.publish_look is True
    assert back.look_frame == CAMERA_FRAME
    assert (back.look_x, back.look_y) == pytest.approx(normalized_error(left, 640, 480))
    assert machine.phase == 'tracking'
    # The search pose is not still waiting to be published.
    quiet = step_attention(
        machine, command, now_s=0.90, event='timer', faces=[left])
    assert quiet.publish_look is False
    assert quiet.status == 'tracking largest_face main'


def test_reacquire_during_sweep_returns_to_tracking():
    left = Box(0, 220, 40, 40)
    command = _face_command()
    machine = AttentionMachine()
    _track_faces(machine, command, [
        (0.00, 0.00, 0.00),
        (0.25, 0.10, -0.02),
        (0.50, 0.20, -0.04),
    ], left)
    step_attention(machine, command, now_s=0.55, event='faces', faces=[])
    # Past the 1 s burst. Tilt held at the last-seen angle means this is the sweep.
    sweep = step_attention(
        machine, command, now_s=1.75, event='timer', faces=[])
    assert sweep.status == 'searching largest_face main'
    assert sweep.look_frame == HEAD_FRAME
    assert sweep.look_y == pytest.approx(-0.04)
    other = Box(10, 10, 8, 8)
    back = step_attention(
        machine, command, now_s=1.90, event='faces', faces=[other])
    assert back.status == 'tracking largest_face main'
    assert back.publish_look is True
    assert back.look_frame == CAMERA_FRAME
    assert (back.look_x, back.look_y) == pytest.approx(
        normalized_error(other, 640, 480))
    assert machine.phase == 'tracking'


def test_lost_target_reappearing_resumes_tracking():
    face = Box(620, 220, 40, 40)
    command = _face_command()
    machine = AttentionMachine()
    _track_faces(machine, command, [(0.0, 0.0, 0.0), (0.2, 0.0, 0.0)], face)
    step_attention(machine, command, now_s=0.3, event='faces', faces=[])
    lost = step_attention(
        machine, command, now_s=3.30, event='timer', faces=[])
    assert lost.status == 'lost largest_face main'
    back = step_attention(
        machine, command, now_s=4.0, event='faces', faces=[face])
    assert back.status == 'tracking largest_face main'
    assert back.publish_look is True
    assert back.look_frame == CAMERA_FRAME
    assert (back.look_x, back.look_y) == pytest.approx(normalized_error(face, 640, 480))


def test_person_search_ignores_other_faces_and_other_people():
    ada = Person('t1', 'uuid-ada', 'Ada', 'KNOWN', 0.8, 620, 220, 40, 40)
    bob = Person('t2', 'uuid-bob', 'Bob', 'KNOWN', 0.8, 10, 10, 80, 80)
    stranger = Box(0, 0, 100, 100)
    command = AttentionCommand(
        kind='person', id='Ada', source='brain', priority=2)
    machine = AttentionMachine()
    tracking = step_attention(
        machine, command, now_s=0.0, event='people', people=[ada],
        pan=0.1, tilt=0.0)
    assert tracking.status == 'tracking person Ada'
    step_attention(
        machine, command, now_s=0.4, event='people', people=[ada],
        pan=0.1, tilt=0.0)
    loss = step_attention(
        machine, command, now_s=0.5, event='people', people=[])
    assert loss.status == 'searching person Ada'
    assert loss.publish_look is False

    faces = step_attention(
        machine, command, now_s=0.6, event='faces', faces=[stranger], people=[])
    assert faces.status == 'searching person Ada'
    assert faces.publish_look is False
    assert machine.phase == 'searching'

    other = step_attention(
        machine, command, now_s=0.7, event='people', people=[bob])
    assert other.status == 'searching person Ada'
    assert other.publish_look is False

    tick = step_attention(
        machine, command, now_s=0.8, event='timer', people=[bob], faces=[stranger])
    assert tick.publish_look is True
    assert tick.look_frame == HEAD_FRAME

    back = step_attention(
        machine, command, now_s=0.9, event='people', people=[bob, ada])
    assert back.status == 'tracking person Ada'
    assert back.publish_look is True
    assert back.look_frame == CAMERA_FRAME
    assert (back.look_x, back.look_y) == pytest.approx(normalized_error(ada, 640, 480))


def test_largest_face_search_accepts_any_face():
    original = Box(0, 220, 40, 40)
    command = _face_command()
    machine = AttentionMachine()
    _track_faces(machine, command, [(0.0, 0.0, 0.0), (0.2, 0.05, 0.0)], original)
    loss = step_attention(
        machine, command, now_s=0.3, event='faces', faces=[])
    assert loss.status == 'searching largest_face main'
    any_face = Box(400, 200, 6, 6)
    back = step_attention(
        machine, command, now_s=0.5, event='faces', faces=[any_face])
    assert back.status == 'tracking largest_face main'
    assert back.look_frame == CAMERA_FRAME
    assert (back.look_x, back.look_y) == pytest.approx(
        normalized_error(any_face, 640, 480))


def test_point_never_searches():
    face = Box(300, 220, 40, 40)
    command = _face_command()
    machine = AttentionMachine()
    _track_faces(machine, command, [(0.0, 0.2, 0.0), (0.2, 0.4, 0.0)], face)
    step_attention(machine, command, now_s=0.3, event='faces', faces=[])
    assert machine.phase == 'searching'

    point = AttentionCommand(
        kind='point', id='mark', x=0.25, y=-0.5, source='brain', priority=3)
    shot = step_attention(
        machine, point, now_s=0.4, event='request', point_done=False, faces=[])
    assert shot.status == 'done point'
    assert shot.publish_look is True
    assert shot.look_frame == CAMERA_FRAME
    assert (shot.look_x, shot.look_y) == pytest.approx((0.25, -0.5))
    assert machine.phase == 'done'

    later = step_attention(
        machine, point, now_s=2.0, event='timer', point_done=True, faces=[])
    assert later.status == 'done point'
    assert later.publish_look is False
    assert machine.phase == 'done'

    fresh = AttentionMachine()
    opened = step_attention(
        fresh, point, now_s=0.0, event='request', point_done=False)
    assert opened.status == 'done point'
    held = step_attention(
        fresh, point, now_s=5.0, event='timer', point_done=True, faces=[])
    assert held.status == 'done point'
    assert held.publish_look is False
    assert fresh.phase == 'done'


def test_exit_direction_from_target_velocity_and_from_one_sample():
    # Two samples over 0.4 s: pan speed 0.5 rad/s, tilt still.
    moving = [(0.1, 0.0, 0.2), (0.5, 0.2, 0.2)]
    pan_dir, tilt_dir, skip = exit_direction(
        moving, 0.5, head_pan=0.0, head_tilt=0.2)
    assert (pan_dir, tilt_dir, skip) == (1.0, 0.0, False)
    # Velocity wins even when the head gap has the other sign.
    # Head pan 0.5, targets 0.00 then 0.05: speed is +0.125, gap is -0.45.
    oppose = [(0.1, 0.00, 0.0), (0.5, 0.05, 0.0)]
    assert exit_direction(oppose, 0.5, head_pan=0.5, head_tilt=0.0)[0] == 1.0

    # One sample has no velocity. The gap past 0.05 rad sets the sign.
    single = [(0.4, 0.30, -0.02)]
    pan_dir, tilt_dir, skip = exit_direction(
        single, 0.5, head_pan=0.10, head_tilt=-0.02)
    assert (pan_dir, tilt_dir, skip) == (1.0, 0.0, False)
    # 0.05 rad exactly is not over the gap, so that axis has no direction.
    tied = [(0.4, 0.15, 0.0)]
    assert exit_direction(tied, 0.5, head_pan=0.10, head_tilt=0.0)[2] is True


def test_single_target_sample_steps_away_from_the_head():
    face = Box(300, 220, 40, 40)
    command = _face_command()
    machine = AttentionMachine()
    step_attention(
        machine, command, now_s=0.4, event='faces', faces=[face],
        pan=0.10, tilt=-0.02)
    record_target_sample(machine, 0.4, 0.30, -0.02)
    loss = step_attention(
        machine, command, now_s=0.5, event='faces', faces=[],
        pan=0.10, tilt=-0.02)
    assert loss.status == 'searching largest_face main'
    assert machine.snapshot is not None
    assert machine.snapshot.skip_exit is False
    assert machine.snapshot.exit_pan_dir == 1.0
    assert machine.snapshot.exit_tilt_dir == 0.0
    assert machine.snapshot.pan == pytest.approx(0.30)
    tick = step_attention(
        machine, command, now_s=0.7, event='timer', faces=[],
        pan=0.10, tilt=-0.02)
    assert tick.look_frame == HEAD_FRAME
    assert tick.look_x == pytest.approx(0.60)
    assert tick.look_y == pytest.approx(-0.02)


def test_no_exit_direction_goes_straight_to_the_sweep():
    face = Box(300, 220, 40, 40)
    command = _face_command()
    machine = AttentionMachine()
    step_attention(
        machine, command, now_s=0.2, event='faces', faces=[face],
        pan=0.10, tilt=0.0)
    # One sample, 0.04 rad from the head: under the 0.05 gap, no velocity.
    record_target_sample(machine, 0.2, 0.14, 0.0)
    loss = step_attention(
        machine, command, now_s=0.3, event='faces', faces=[],
        pan=0.10, tilt=0.0)
    assert machine.snapshot is not None
    assert machine.snapshot.skip_exit is True
    assert machine.snapshot.pan == pytest.approx(0.14)
    tick = step_attention(
        machine, command, now_s=0.4, event='timer', faces=[])
    # Sweep extreme, not an exit step. Tilt stays on the last target angle.
    assert tick.look_x == pytest.approx(0.44)
    assert tick.look_y == pytest.approx(0.0)
    flip = step_attention(
        machine, command, now_s=1.4, event='timer', faces=[])
    assert flip.look_x == pytest.approx(-0.16)
    assert flip.look_y == pytest.approx(0.0)


def test_still_head_with_a_fast_target_exits_along_the_target():
    face = Box(0, 220, 40, 40)
    command = _face_command()
    machine = AttentionMachine()
    # The head never moves. The target angle does, at 0.5 rad/s.
    for time_s, target_pan in ((0.0, 0.00), (0.25, 0.10), (0.50, 0.20)):
        step_attention(
            machine, command, now_s=time_s, event='faces', faces=[face],
            pan=0.0, tilt=0.0)
        record_target_sample(machine, time_s, target_pan, -0.04)
    loss = step_attention(
        machine, command, now_s=0.55, event='faces', faces=[],
        pan=0.0, tilt=0.0)
    assert machine.snapshot is not None
    assert machine.snapshot.skip_exit is False
    assert machine.snapshot.exit_pan_dir == 1.0
    assert machine.snapshot.exit_tilt_dir == 0.0
    assert machine.snapshot.pan == pytest.approx(0.20)
    tick = step_attention(
        machine, command, now_s=0.70, event='timer', faces=[])
    assert tick.look_x == pytest.approx(0.50)
    assert tick.look_y == pytest.approx(-0.04)


def _person(track, person_id, name, x):
    return Person(track, person_id, name, 'KNOWN', 0.9, x, 200, 40, 40)


def test_scan_starts_toward_the_nearer_end_covers_tilts_and_times_out():
    alex = _person('t1', 'uuid-alex', 'Alex', 300)
    bob = _person('t2', 'uuid-bob', 'Bob', 10)
    command = AttentionCommand(
        kind='person', id='Alex', source='brain', priority=1)
    machine = AttentionMachine()
    # A stale cache that already contains Alex is not the first fresh message.
    stale = step_attention(
        machine, command, now_s=0.0, event='request', people=[alex],
        pan=0.9, tilt=0.0)
    assert stale.status == 'searching person Alex'
    assert stale.publish_look is False
    assert machine.phase == 'awaiting'

    opened = step_attention(
        machine, command, now_s=0.2, event='people', people=[bob],
        pan=0.9, tilt=0.0)
    assert opened.status == 'searching person Alex'
    assert opened.publish_look is False
    assert machine.snapshot is not None
    assert machine.snapshot.mode == 'scan'
    assert machine.snapshot.scan_pan_sign == 1.0

    near = step_attention(
        machine, command, now_s=0.2, event='timer', people=[bob], pan=0.9)
    assert near.publish_look is True
    assert near.look_frame == HEAD_FRAME
    assert near.look_x == pytest.approx(1.2)
    assert near.look_y == pytest.approx(0.0)
    far = step_attention(
        machine, command, now_s=1.2, event='timer', people=[bob])
    assert far.look_x == pytest.approx(-1.2)
    assert far.look_y == pytest.approx(0.0)
    other_tilt = step_attention(
        machine, command, now_s=2.2, event='timer', people=[bob])
    assert other_tilt.look_x == pytest.approx(1.2)
    assert other_tilt.look_y == pytest.approx(0.2)

    # Someone else does not end the scan.
    ignored = step_attention(
        machine, command, now_s=2.4, event='people', people=[bob])
    assert ignored.status == 'searching person Alex'
    assert ignored.publish_look is False
    assert machine.phase == 'searching'

    almost = step_attention(
        machine, command, now_s=10.19, event='timer', people=[bob])
    assert almost.status == 'searching person Alex'
    assert almost.publish_look is True
    lost = step_attention(
        machine, command, now_s=10.2, event='timer', people=[bob])
    assert lost.status == 'lost person Alex'
    assert lost.publish_look is False
    assert machine.phase == 'lost'


def test_scan_from_the_negative_side_and_only_the_requested_person_ends_it():
    alex = _person('t1', 'uuid-alex', 'Alex', 300)
    bob = _person('t2', 'uuid-bob', 'Bob', 10)
    command = AttentionCommand(
        kind='person', id='Alex', source='brain', priority=1)
    machine = AttentionMachine()
    step_attention(
        machine, command, now_s=0.0, event='request', people=[], pan=-0.5)
    step_attention(
        machine, command, now_s=0.1, event='people', people=[bob], pan=-0.5)
    tick = step_attention(
        machine, command, now_s=0.1, event='timer', people=[bob])
    assert tick.look_x == pytest.approx(-1.2)
    assert tick.look_y == pytest.approx(0.0)
    # Attention does not clamp. A wider amplitude is published as given.
    wide = SearchConfig(scan_pan_amplitude=2.0)
    wide_machine = AttentionMachine()
    step_attention(
        wide_machine, command, now_s=0.0, event='request', people=[],
        pan=-0.5, config=wide)
    step_attention(
        wide_machine, command, now_s=0.1, event='people', people=[],
        pan=-0.5, config=wide)
    wide_tick = step_attention(
        wide_machine, command, now_s=0.1, event='timer', config=wide)
    assert wide_tick.look_x == pytest.approx(-2.0)

    found = step_attention(
        machine, command, now_s=0.4, event='people', people=[bob, alex])
    assert found.status == 'tracking person Alex'
    assert found.publish_look is True
    assert found.look_frame == CAMERA_FRAME
    assert machine.phase == 'tracking'


def test_largest_face_with_nothing_in_view_uses_the_scan():
    command = _face_command()
    machine = AttentionMachine()
    # Head near the negative end, so the scan starts at -scan_pan_amplitude.
    step_attention(
        machine, command, now_s=0.0, event='request', faces=[Box(0, 0, 10, 10)],
        pan=-0.2)
    opened = step_attention(
        machine, command, now_s=0.2, event='faces', faces=[], pan=-0.2)
    assert opened.status == 'searching largest_face main'
    assert machine.snapshot is not None
    assert machine.snapshot.mode == 'scan'
    tick = step_attention(
        machine, command, now_s=0.2, event='timer', faces=[])
    assert tick.look_x == pytest.approx(-1.2)
    assert tick.look_y == pytest.approx(0.0)
    back = step_attention(
        machine, command, now_s=0.5, event='faces', faces=[Box(10, 10, 8, 8)])
    assert back.status == 'tracking largest_face main'
    assert back.look_frame == CAMERA_FRAME


def test_first_fresh_person_message_tracks_without_scanning():
    alex = _person('t1', 'uuid-alex', 'Alex', 300)
    command = AttentionCommand(
        kind='person', id='Alex', source='brain', priority=1)
    machine = AttentionMachine()
    step_attention(machine, command, now_s=0.0, event='request', people=[])
    found = step_attention(
        machine, command, now_s=0.2, event='people', people=[alex], pan=0.0)
    assert found.status == 'tracking person Alex'
    assert found.look_frame == CAMERA_FRAME
    assert machine.phase == 'tracking'
    assert machine.snapshot is None


def _unknown_command(skip=''):
    return AttentionCommand(
        kind='unknown', id=skip, source='brain', priority=1)


def test_unknown_scan_ignores_known_and_provisional_faces():
    known = Person('t1', 'uuid-alex', 'Alex', 'KNOWN', 0.9, 10, 10, 80, 80)
    provisional = Person('t2', 'uuid-sam', 'Sam', 'TENTATIVE', 0.6, 100, 10, 70, 70)
    named_only = Person('t3', '', 'Pat', 'TENTATIVE', 0.4, 200, 10, 60, 60)
    id_only = Person('t4', 'uuid-id', '', 'KNOWN', 0.9, 300, 10, 50, 50)
    stranger = Person('t5', '', '', 'UNKNOWN', 0.0, 400, 200, 40, 40)
    command = _unknown_command()
    machine = AttentionMachine()
    # The cache already holds a stranger. That is not the first fresh message.
    stale = step_attention(
        machine, command, now_s=0.0, event='request',
        people=[stranger], pan=0.9, tilt=0.0)
    assert stale.status == 'searching unknown'
    assert stale.publish_look is False
    assert machine.phase == 'awaiting'

    opened = step_attention(
        machine, command, now_s=0.2, event='people',
        people=[known, provisional, named_only, id_only], pan=0.9)
    assert opened.status == 'searching unknown'
    assert machine.snapshot is not None
    assert machine.snapshot.mode == 'scan'
    assert machine.phase == 'searching'
    # /faces cannot end an unknown scan. Same scan distances as a person.
    faces = step_attention(
        machine, command, now_s=0.3, event='faces',
        faces=[Box(0, 0, 200, 200)], people=[known])
    assert faces.status == 'searching unknown'
    assert faces.publish_look is False
    near = step_attention(
        machine, command, now_s=0.2, event='timer', people=[known], pan=0.9)
    assert near.look_frame == HEAD_FRAME
    assert near.look_x == pytest.approx(1.2)
    assert near.look_y == pytest.approx(0.0)

    found = step_attention(
        machine, command, now_s=0.5, event='people',
        people=[known, provisional, stranger])
    assert found.status == 'tracking unknown t5'
    assert found.publish_look is True
    assert found.look_frame == CAMERA_FRAME
    assert (found.look_x, found.look_y) == pytest.approx(
        normalized_error(stranger, 640, 480))
    assert machine.phase == 'tracking'
    assert machine.snapshot is None
    assert machine.locked_track_id == 't5'


def test_unknown_in_the_first_message_tracks_without_scanning():
    stranger = Person('t5', '  ', '  ', 'UNKNOWN', 0.0, 400, 200, 40, 40)
    command = _unknown_command()
    machine = AttentionMachine()
    step_attention(machine, command, now_s=0.0, event='request', people=[])
    found = step_attention(
        machine, command, now_s=0.2, event='people', people=[stranger], pan=0.0)
    assert found.status == 'tracking unknown t5'
    assert found.look_frame == CAMERA_FRAME
    assert machine.phase == 'tracking'
    assert machine.snapshot is None


def test_unknown_locks_one_track_and_keeps_it_after_a_name():
    small = Person('t1', '', '', 'UNKNOWN', 0.0, 10, 10, 30, 40)
    large = Person('t2', '', '', 'UNKNOWN', 0.0, 400, 200, 80, 70)
    command = _unknown_command()
    machine = AttentionMachine()
    step_attention(machine, command, now_s=0.0, event='request', people=[])
    found = step_attention(
        machine, command, now_s=0.2, event='people', people=[small, large])
    assert found.status == 'tracking unknown t2'
    assert machine.locked_track_id == 't2'
    assert (found.look_x, found.look_y) == pytest.approx(
        normalized_error(large, 640, 480))

    # The other face is now larger. The lock does not move.
    small_grown = Person('t1', '', '', 'UNKNOWN', 0.0, 10, 10, 200, 200)
    large_named = Person('t2', 'uuid-new', 'Sam', 'KNOWN', 0.9, 500, 300, 20, 20)
    held = step_attention(
        machine, command, now_s=0.4, event='people',
        people=[small_grown, large_named])
    assert held.status == 'tracking unknown t2'
    assert held.publish_look is True
    assert (held.look_x, held.look_y) == pytest.approx(
        normalized_error(large_named, 640, 480))
    assert machine.locked_track_id == 't2'

    # Losing the locked face searches for it. The other stranger does not end that.
    loss = step_attention(
        machine, command, now_s=0.5, event='people', people=[small_grown])
    assert loss.status == 'searching unknown'
    assert loss.publish_look is False
    assert machine.phase == 'searching'
    still = step_attention(
        machine, command, now_s=0.6, event='people', people=[small_grown])
    assert still.status == 'searching unknown'
    assert machine.phase == 'searching'
    tick = step_attention(
        machine, command, now_s=0.7, event='timer', people=[small_grown])
    assert tick.publish_look is True
    assert tick.look_frame == HEAD_FRAME
    assert tick.status == 'searching unknown'

    # Same find and loss timeouts as a person scan.
    wide = SearchConfig(find_timeout_s=4.0, search_timeout_s=1.5)
    scan = AttentionMachine()
    step_attention(
        scan, command, now_s=0.0, event='request', people=[], config=wide)
    step_attention(
        scan, command, now_s=1.0, event='people', people=[large_named],
        config=wide)
    assert scan.snapshot is not None
    assert scan.snapshot.mode == 'scan'
    almost = step_attention(
        scan, command, now_s=4.0, event='timer', people=[large_named],
        config=wide)
    assert almost.status == 'searching unknown'
    lost = step_attention(
        scan, command, now_s=5.0, event='timer', people=[large_named],
        config=wide)
    assert lost.status == 'lost unknown'
    assert lost.publish_look is False

    lost_track = AttentionMachine()
    step_attention(
        lost_track, command, now_s=0.0, event='request', config=wide)
    step_attention(
        lost_track, command, now_s=1.0, event='people', people=[large],
        config=wide)
    step_attention(
        lost_track, command, now_s=2.0, event='people', people=[], config=wide)
    assert lost_track.phase == 'searching'
    assert lost_track.snapshot is not None
    assert lost_track.snapshot.mode == 'exit'
    still_searching = step_attention(
        lost_track, command, now_s=3.0, event='timer', people=[], config=wide)
    assert still_searching.status == 'searching unknown'
    assert still_searching.publish_look is True
    done = step_attention(
        lost_track, command, now_s=3.5, event='timer', people=[small],
        config=wide)
    assert done.status == 'lost unknown'
    assert lost_track.phase == 'lost'


def test_unknown_request_can_pass_over_a_track_id():
    rejected = Person('t1', '', '', 'UNKNOWN', 0.0, 10, 10, 100, 100)
    other = Person('t2', '', '', 'UNKNOWN', 0.0, 400, 10, 40, 40)
    command = _unknown_command('t1')
    machine = AttentionMachine()
    step_attention(machine, command, now_s=0.0, event='request', people=[])
    opened = step_attention(
        machine, command, now_s=0.2, event='people', people=[rejected], pan=0.0)
    assert opened.status == 'searching unknown'
    assert machine.snapshot is not None
    assert machine.snapshot.mode == 'scan'
    found = step_attention(
        machine, command, now_s=0.4, event='people', people=[rejected, other])
    assert found.status == 'tracking unknown t2'
    assert machine.locked_track_id == 't2'
