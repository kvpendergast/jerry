"""Gaze math and attention resolution. No ROS imports.

/look_at is a geometry_msgs/PointStamped. Two frames are accepted.

"camera_normalized": x and y are -1..1, center 0, 0. The point is where
the target sat in the image at the header stamp. Gaze turns that into a
pan/tilt angle from the head pose at that stamp, then a 50 Hz trajectory
moves to the angle. A hysteresis deadband ignores center noise.
"head": x is absolute pan in radians and y is absolute tilt, the same
convention as /servo/pan and /servo/tilt. Search uses that path with no
deadband and the same trajectory.

/faces still gives a pixel box and no image size. The camera is 640x480,
so attention turns a box into that same -1..1 point.
"""

import math
from dataclasses import dataclass, field

CAMERA_FRAME = 'camera_normalized'
HEAD_FRAME = 'head'
# Servo samples kept so a /look_at stamp can find the pose at capture time.
POSE_HISTORY_S = 2.0
# A settled axis repeats the same command. Skip publishes smaller than this.
COMMAND_DELTA = 0.001


@dataclass(frozen=True)
class GazeConfig:
    # Estimated imx708 field of view at 640x480. Calibrate on the real camera.
    hfov_deg: float = 52.0
    vfov_deg: float = 41.0
    # Normalized image units. Enter starts a move; exit is when it may settle.
    deadband_enter: float = 0.15
    deadband_exit: float = 0.05
    # Exponential weight on the new goal. 1.0 follows the measurement raw.
    goal_smoothing: float = 0.5
    control_rate_hz: float = 50.0
    # Camera tracks are faster than search. Both stay under the Pi servo
    # max_speed of 2.0 rad/s. Return-to-center uses the slower head limit.
    track_max_vel: float = 1.5
    head_max_vel: float = 1.0
    max_accel: float = 6.0
    pan_limit: float = 0.5
    tilt_limit: float = 0.35
    pan_sign: float = 1.0
    tilt_sign: float = 1.0
    lost_timeout_s: float = 5.0
    return_to_center: bool = False
    enabled: bool = True


@dataclass(frozen=True)
class AttentionCommand:
    kind: str = 'none'
    id: str = ''
    x: float = 0.0
    y: float = 0.0
    source: str = ''
    priority: int = 0


@dataclass(frozen=True)
class AttentionDecision:
    """What attention tells gaze, plus the request fields that are only stored.

    look_x and look_y are None when gaze should not be updated.
    source and priority are copied through and are not used to pick a target.
    """
    status: str
    source: str
    priority: int
    kind: str
    id: str
    look_x: float | None = None
    look_y: float | None = None
    note: str = ''


def _clamp(value: float, low: float, high: float) -> float:
    if value > high:
        return high
    if value < low:
        return low
    return value


def accept_look_frame(frame_id: str, warned: set[str]) -> str | None:
    """None when the frame is usable or was already rejected.

    camera_normalized and head are usable. The first time any other
    frame_id shows up, return the warning text "frame <id> not supported
    yet". Later copies of that id stay quiet.
    """
    if frame_id == CAMERA_FRAME or frame_id == HEAD_FRAME:
        return None
    if frame_id in warned:
        return None
    warned.add(frame_id)
    return f'frame {frame_id} not supported yet'


def pick_largest_face(faces):
    """Return the face with the largest box area, or None.

    Area is width times height. The first face wins a tie. A box with no
    positive area is ignored, same as an empty list.
    """
    best = None
    best_area = 0.0
    for face in faces:
        area = float(face.width) * float(face.height)
        if area > best_area:
            best = face
            best_area = area
    return best


def normalized_error(face, image_width: float, image_height: float) -> tuple[float, float]:
    """Face center relative to the image center, each axis in -1..1."""
    if image_width <= 0.0 or image_height <= 0.0:
        return 0.0, 0.0
    center_x = float(face.x) + float(face.width) / 2.0
    center_y = float(face.y) + float(face.height) / 2.0
    err_x = (center_x - image_width / 2.0) / (image_width / 2.0)
    err_y = (center_y - image_height / 2.0) / (image_height / 2.0)
    return _clamp(err_x, -1.0, 1.0), _clamp(err_y, -1.0, 1.0)


def image_angle_offset(normalized: float, fov_deg: float, sign: float) -> float:
    """Radians that put a normalized image point on the optical axis.

    x is -1..1. x = 0 is the center, so the offset is 0. x = ±1 is the
    edge of the field of view, so the magnitude is fov/2. The pinhole
    form is atan(x * tan(fov/2)). sign is the same direction convention
    as the old step: positive error with a positive sign increases the
    joint angle. pan_sign -1 turns toward a face on the right.
    """
    normalized = _clamp(float(normalized), -1.0, 1.0)
    half = math.radians(float(fov_deg)) / 2.0
    return float(sign) * math.atan(normalized * math.tan(half))


def record_pose(
    history: list, time_s: float, pan: float, tilt: float,
    history_s: float = POSE_HISTORY_S,
) -> list:
    """Append one servo sample and drop anything older than history_s."""
    history.append((float(time_s), float(pan), float(tilt)))
    cutoff = float(time_s) - float(history_s)
    history[:] = [sample for sample in history if sample[0] >= cutoff]
    return history


def interpolate_pose(history, stamp_s: float) -> tuple[float, float, bool]:
    """Pan and tilt at stamp_s. The third value is True when we fell back.

    Inside the history the pose is linear between the samples around the
    stamp. A stamp older than the window or newer than the latest sample
    (Pi and PC clocks disagree) uses the latest pose instead.
    """
    if not history:
        return 0.0, 0.0, True
    ordered = sorted(history, key=lambda sample: sample[0])
    newest = ordered[-1]
    if stamp_s < ordered[0][0] or stamp_s > newest[0]:
        return newest[1], newest[2], True
    for earlier, later in zip(ordered, ordered[1:]):
        t0, pan0, tilt0 = earlier
        t1, pan1, tilt1 = later
        if t0 <= stamp_s <= t1:
            span = t1 - t0
            if span <= 0.0:
                return pan1, tilt1, False
            weight = (stamp_s - t0) / span
            return (
                pan0 + weight * (pan1 - pan0),
                tilt0 + weight * (tilt1 - tilt0),
                False,
            )
    return newest[1], newest[2], True


def step_trapezoid(
    position: float, velocity: float, goal: float, dt: float,
    max_vel: float, max_accel: float,
) -> tuple[float, float]:
    """One tick toward goal. Speed and acceleration stay inside the limits.

    The profile accelerates, coasts at max_vel, and brakes so the speed
    at each distance can still stop (v^2 <= 2 a d). A fixed goal is not
    crossed. A goal that jumps behind the current velocity brakes and
    reverses at max_accel.
    """
    max_vel = abs(float(max_vel))
    max_accel = abs(float(max_accel))
    if dt <= 0.0:
        return float(position), float(velocity)
    if max_vel <= 0.0 or max_accel <= 0.0:
        return float(position), 0.0

    # 1 ms substeps. The brake speed is recomputed each one, and a substep
    # that would pass the goal stops on it instead.
    pos = float(position)
    vel = float(velocity)
    remaining = float(dt)
    internal = 0.001
    while remaining > 1e-12:
        step = internal if remaining > internal else remaining
        remaining -= step
        error = goal - pos
        dv_max = max_accel * step
        if abs(error) <= 1e-9:
            vel = vel + _clamp(-vel, -dv_max, dv_max)
            if abs(vel) <= 1e-12:
                vel = 0.0
            pos = goal
            continue
        direction = 1.0 if error > 0.0 else -1.0
        # Fastest speed that can still stop in the distance that is left.
        v_allow = min(max_vel, math.sqrt(2.0 * max_accel * abs(error)))
        v_target = direction * v_allow
        new_vel = _clamp(vel + _clamp(v_target - vel, -dv_max, dv_max), -max_vel, max_vel)
        new_pos = pos + (vel + new_vel) * 0.5 * step
        crossed = (error > 0.0 and new_pos > goal) or (error < 0.0 and new_pos < goal)
        if crossed:
            new_pos = goal
            if abs(vel) <= dv_max + 1e-12:
                new_vel = 0.0
            elif new_vel * direction > 0.0:
                # Still aimed past the goal. Brake, and do not keep that aim.
                new_vel = vel - direction * dv_max
                if new_vel * direction < 0.0:
                    new_vel = 0.0
        pos, vel = new_pos, new_vel
    if abs(goal - pos) <= 1e-8 and abs(vel) <= 1e-8:
        return goal, 0.0
    return pos, vel


@dataclass
class AxisMotion:
    """One joint: hysteresis flag, smoothed goal, and the trajectory state."""

    settled: bool = True
    goal: float | None = None
    position: float | None = None
    velocity: float = 0.0
    # False means the next goal sample is taken raw, not blended.
    smooth_ready: bool = False


@dataclass
class GazeMotion:
    """Smoothed goals and the 50 Hz trajectory. No ROS."""

    pan: AxisMotion = field(default_factory=AxisMotion)
    tilt: AxisMotion = field(default_factory=AxisMotion)
    # '', 'track', 'head', or 'home'. '' is before the first target.
    mode: str = ''
    anchor_x: float | None = None
    anchor_y: float | None = None
    last_pan: float | None = None
    last_tilt: float | None = None


def _target_changed(motion: GazeMotion, frame: str, x: float, y: float) -> bool:
    """True when smoothing must drop the previous goal.

    A camera stream of the same pursuit keeps blending. Switching between
    head and camera, the first target, return-from-home, and a new head
    waypoint (the sweep steps to the other side) all start clean.
    """
    if frame == HEAD_FRAME:
        if motion.mode != 'head' or motion.anchor_x is None or motion.anchor_y is None:
            return True
        return abs(x - motion.anchor_x) > 1e-6 or abs(y - motion.anchor_y) > 1e-6
    return motion.mode != 'track'


def _smooth_goal(axis: AxisMotion, sample: float, smoothing: float, reset: bool) -> None:
    if reset:
        axis.smooth_ready = False
    if not axis.smooth_ready or axis.goal is None:
        axis.goal = sample
    else:
        alpha = _clamp(smoothing, 0.0, 1.0)
        axis.goal = alpha * sample + (1.0 - alpha) * axis.goal
    axis.smooth_ready = True


def _apply_camera_axis(
    axis: AxisMotion,
    error: float,
    aim: float,
    config: GazeConfig,
    *,
    reset: bool,
    force: bool,
) -> None:
    """Hysteresis for one image axis, then the smoothed aim.

    Settled plus |error| under deadband_enter leaves the goal alone, so
    box-center noise does not twitch the head. Crossing enter starts the
    move. The goal keeps updating until |error| drops under deadband_exit.
    force is a pursuit change (search or home into a camera target): that
    sample is applied even when it is already inside the enter band, then
    the axis settles if it is under the exit band.
    """
    if axis.settled and abs(error) < config.deadband_enter and not force:
        if reset:
            axis.smooth_ready = False
        if axis.goal is None:
            axis.goal = axis.position if axis.position is not None else aim
        return
    _smooth_goal(axis, aim, config.goal_smoothing, reset)
    axis.settled = abs(error) < config.deadband_exit


def camera_target_angle(
    x: float, y: float, capture_pan: float, capture_tilt: float, config: GazeConfig,
) -> tuple[float, float]:
    """Raw pan and tilt for one camera_normalized point.

    This is the capture pose plus the image offset, clamped to the joint
    limits. It is not smoothed and it ignores the deadband. gaze_node
    publishes this pair on /gaze/target_angle. The smoothed goal the head
    follows can lag it, or stay put while the face is inside the deadband.
    """
    pan_aim = _clamp(
        float(capture_pan) + image_angle_offset(x, config.hfov_deg, config.pan_sign),
        -config.pan_limit, config.pan_limit)
    tilt_aim = _clamp(
        float(capture_tilt) + image_angle_offset(y, config.vfov_deg, config.tilt_sign),
        -config.tilt_limit, config.tilt_limit)
    return pan_aim, tilt_aim


def update_look_goal(
    motion: GazeMotion,
    *,
    frame: str,
    x: float,
    y: float,
    capture_pan: float,
    capture_tilt: float,
    config: GazeConfig,
) -> None:
    """Store the aim for one accepted /look_at. Does not step the trajectory.

    A camera point aims at the capture pose plus the angle offset, clamped
    to the joint limits. A head point is already an absolute pose. Pan and
    tilt settle independently. Head targets have no deadband.
    """
    changed = _target_changed(motion, frame, x, y)
    if frame == HEAD_FRAME:
        pan_aim = _clamp(float(x), -config.pan_limit, config.pan_limit)
        tilt_aim = _clamp(float(y), -config.tilt_limit, config.tilt_limit)
        _smooth_goal(motion.pan, pan_aim, config.goal_smoothing, changed)
        _smooth_goal(motion.tilt, tilt_aim, config.goal_smoothing, changed)
        # No deadband: the next camera sample is judged from a moving axis
        # unless it is a new pursuit, which forces one update of its own.
        motion.pan.settled = False
        motion.tilt.settled = False
        motion.mode = 'head'
    else:
        # Coming out of search or a return home must take this picture's
        # angle even when the face is already near the center.
        force = motion.mode in ('head', 'home')
        pan_aim, tilt_aim = camera_target_angle(
            x, y, capture_pan, capture_tilt, config)
        _apply_camera_axis(
            motion.pan, x, pan_aim, config, reset=changed, force=force)
        _apply_camera_axis(
            motion.tilt, y, tilt_aim, config, reset=changed, force=force)
        motion.mode = 'track'
    motion.anchor_x = float(x)
    motion.anchor_y = float(y)


def seed_motion(motion: GazeMotion, pan: float, tilt: float, config: GazeConfig) -> None:
    """Start the trajectory at the first servo pose. Later samples do not drag it.

    The command is open-loop from here. Copying every servo reading back in
    would add the servo lag on top of the trajectory.
    """
    pan = _clamp(float(pan), -config.pan_limit, config.pan_limit)
    tilt = _clamp(float(tilt), -config.tilt_limit, config.tilt_limit)
    if motion.pan.position is None:
        motion.pan.position = pan
        motion.last_pan = pan
    if motion.tilt.position is None:
        motion.tilt.position = tilt
        motion.last_tilt = tilt


def should_return_home(elapsed_s: float, config: GazeConfig) -> bool:
    """True once look points have been quiet for lost_timeout_s and homing is on."""
    return elapsed_s >= config.lost_timeout_s and config.return_to_center


def command_return_home(motion: GazeMotion) -> bool:
    """Aim both axes at 0. False when a home command is already in progress.

    The next look is a new target, so smoothing does not blend with this.
    """
    if motion.mode == 'home':
        return False
    motion.mode = 'home'
    motion.anchor_x = None
    motion.anchor_y = None
    for axis in (motion.pan, motion.tilt):
        axis.goal = 0.0
        axis.settled = False
        axis.smooth_ready = True
    return True


def _max_velocity(motion: GazeMotion, config: GazeConfig) -> float:
    if motion.mode == 'track':
        return config.track_max_vel
    return config.head_max_vel


def advance_motion(
    motion: GazeMotion, dt: float, config: GazeConfig,
) -> tuple[float | None, float | None] | None:
    """Step both axes. None when neither command moved by more than 0.001 rad.

    A returned pair is (pan, tilt). An entry is None when that axis should
    not be published. A settled head therefore sends nothing.
    """
    if (
        motion.pan.position is None or motion.tilt.position is None
        or motion.pan.goal is None or motion.tilt.goal is None
    ):
        return None
    max_vel = _max_velocity(motion, config)
    motion.pan.position, motion.pan.velocity = step_trapezoid(
        motion.pan.position, motion.pan.velocity, motion.pan.goal,
        dt, max_vel, config.max_accel)
    motion.tilt.position, motion.tilt.velocity = step_trapezoid(
        motion.tilt.position, motion.tilt.velocity, motion.tilt.goal,
        dt, max_vel, config.max_accel)
    pan_cmd = _clamp(motion.pan.position, -config.pan_limit, config.pan_limit)
    tilt_cmd = _clamp(motion.tilt.position, -config.tilt_limit, config.tilt_limit)
    pan_out = None
    tilt_out = None
    if motion.last_pan is None or abs(pan_cmd - motion.last_pan) > COMMAND_DELTA:
        pan_out = pan_cmd
        motion.last_pan = pan_cmd
    if motion.last_tilt is None or abs(tilt_cmd - motion.last_tilt) > COMMAND_DELTA:
        tilt_out = tilt_cmd
        motion.last_tilt = tilt_cmd
    if pan_out is None and tilt_out is None:
        return None
    return pan_out, tilt_out


@dataclass
class GazeMemory:
    """The one look target gaze is pursuing, plus per-frame stamp baselines.

    A stamp is stale only against the previous stamp of the same frame.
    Camera capture time is older than a head target stamped at publish
    time, so those two clocks are never compared.
    """

    has_target: bool = False
    target_frame: str = ''
    target_x: float = 0.0
    target_y: float = 0.0
    target_stamp_ns: int = 0
    last_camera_ns: int | None = None
    last_head_ns: int | None = None


def consider_look(
    memory: GazeMemory,
    frame_id: str,
    x: float,
    y: float,
    stamp_ns: int,
) -> bool:
    """Store one look point, or leave memory unchanged when it is stale.

    Any accepted point replaces the current target, whichever frame it
    uses. An equal or older stamp in the same frame is rejected. A
    camera stamp is not compared with a head stamp. The header stamp is
    the capture time gaze interpolates the servo history with.
    """
    if frame_id not in (CAMERA_FRAME, HEAD_FRAME):
        return False
    stamp_ns = int(stamp_ns)
    if frame_id == CAMERA_FRAME:
        previous = memory.last_camera_ns
    else:
        previous = memory.last_head_ns
    if previous is not None and stamp_ns <= previous:
        return False

    if frame_id == CAMERA_FRAME:
        memory.last_camera_ns = stamp_ns
    else:
        memory.last_head_ns = stamp_ns
    memory.has_target = True
    memory.target_frame = frame_id
    memory.target_x = float(x)
    memory.target_y = float(y)
    memory.target_stamp_ns = stamp_ns
    return True


def _status(state: str, kind: str, ident: str) -> str:
    if ident:
        return f'{state} {kind} {ident}'
    return f'{state} {kind}'


def face_stamp_is_stale(stamp_ns: int, previous_ns: int | None) -> bool:
    """True when this header stamp is a duplicate or older than the last one used.

    An equal stamp is the same frame again, so it is stale. The first stamp
    (previous None) is fresh. /faces and /people both use this check, each
    with its own previous stamp. The camera is on the head, so a repeated
    or older frame is a pose the head may already have left.
    """
    if previous_ns is None:
        return False
    return int(stamp_ns) <= int(previous_ns)


@dataclass(frozen=True)
class AttentionCycle:
    """One attention pass. publish_look is false when /look_at must stay quiet.

    look_frame is camera_normalized for an image point and head for an
    absolute pan/tilt search target.
    """

    status: str
    source: str
    priority: int
    publish_look: bool
    look_x: float | None = None
    look_y: float | None = None
    note: str = ''
    look_frame: str = CAMERA_FRAME


def _clean(value) -> str:
    return (value or '').strip()


def _track_id(person) -> str:
    return _clean(getattr(person, 'track_id', ''))


def is_unfamiliar(person) -> bool:
    """True when this track has no person_id and no provisional name.

    A TENTATIVE name is still a name. A person_id with a blank name is
    already tied to someone. Either one keeps the track out of an
    unknown search.
    """
    return not _clean(getattr(person, 'person_id', '')) and not _clean(
        getattr(person, 'name', ''))


def skipped_track_ids(command: AttentionCommand) -> set[str]:
    """Track ids an unknown request should pass over.

    The id field is a comma-separated list. An empty id passes over
    nobody. Other request kinds do not use this.
    """
    raw = _clean(command.id)
    if not raw:
        return set()
    return {part.strip() for part in raw.split(',') if part.strip()}


def pick_unfamiliar_person(people, skip: set[str]):
    """Largest unfamiliar face that is not in skip, or None.

    Area ties keep the first box, same as pick_largest_face. A missing
    track id cannot be locked, so it is not a candidate.
    """
    candidates = [
        person for person in people or []
        if is_unfamiliar(person) and _track_id(person) and _track_id(person) not in skip
    ]
    return pick_largest_face(candidates)


def pick_tracked_person(people, ident: str):
    """Match a request id to one tracked person, or None.

    Name is case-insensitive and trimmed, and it wins over person_id and
    track_id. person_id is next, then track_id. Duplicate names use the
    largest box. An empty id matches nothing.
    """
    key = _clean(ident)
    if not key or not people:
        return None
    name_key = key.lower()
    by_name = [person for person in people if _clean(getattr(person, 'name', '')).lower() == name_key]
    if by_name:
        return pick_largest_face(by_name)
    by_person = [
        person for person in people if _clean(getattr(person, 'person_id', '')) == key]
    if by_person:
        return pick_largest_face(by_person)
    by_track = [
        person for person in people if _clean(getattr(person, 'track_id', '')) == key]
    if by_track:
        return pick_largest_face(by_track)
    return None


def attention_cycle(
    command: AttentionCommand,
    faces,
    image_width: float = 640,
    image_height: float = 480,
    *,
    publish_look: bool,
    point_done: bool,
    people=None,
) -> AttentionCycle:
    """Status for this pass, and a look point only when publish_look is set.

    The 5 Hz timer calls this with publish_look false, so it refreshes
    /attention_status and never /look_at. A fresh /faces message sets
    publish_look for largest_face. A fresh /people message sets it for
    person. A point request sets it once; after point_done, later passes
    keep the status "done point" and publish no further look point.
    """
    kind = (command.kind or '').strip()
    source = command.source or ''
    priority = int(command.priority)
    if kind == 'point':
        if publish_look and not point_done:
            return AttentionCycle(
                'done point', source, priority, True,
                _clamp(float(command.x), -1.0, 1.0),
                _clamp(float(command.y), -1.0, 1.0),
            )
        return AttentionCycle('done point', source, priority, False)

    decision = resolve_attention(
        command, faces, image_width, image_height, people)
    if publish_look and decision.look_x is not None and decision.look_y is not None:
        return AttentionCycle(
            decision.status, decision.source, decision.priority, True,
            decision.look_x, decision.look_y, decision.note)
    return AttentionCycle(
        decision.status, decision.source, decision.priority, False,
        note=decision.note)


def resolve_attention(
    command: AttentionCommand,
    faces,
    image_width: float = 640,
    image_height: float = 480,
    people=None,
) -> AttentionDecision:
    """Turn one stored request plus the latest faces or people into a gaze point.

    source and priority are copied onto the decision and do not change
    which target is chosen. priority is reserved.

    "person" uses /people (name, then person_id, then track_id). "object"
    stays lost: nothing on the PC publishes an object as a
    camera_normalized point.
    """
    kind = (command.kind or '').strip()
    ident = command.id or ''
    source = command.source or ''
    priority = int(command.priority)
    if kind in ('', 'none'):
        return AttentionDecision('idle', source, priority, 'none', ident)

    if kind == 'point':
        # The one-shot publish is attention_cycle, not a face stream.
        return AttentionDecision('done point', source, priority, kind, ident)

    if kind == 'largest_face':
        face = pick_largest_face(faces or [])
        if face is None:
            return AttentionDecision(
                _status('lost', kind, ident), source, priority, kind, ident,
                note='no face in the latest array')
        err_x, err_y = normalized_error(face, image_width, image_height)
        return AttentionDecision(
            _status('tracking', kind, ident),
            source, priority, kind, ident, err_x, err_y)

    if kind == 'person':
        person = pick_tracked_person(people, ident)
        if person is None:
            return AttentionDecision(
                _status('lost', kind, ident), source, priority, kind, ident,
                note='person not in the latest /people')
        err_x, err_y = normalized_error(person, image_width, image_height)
        return AttentionDecision(
            _status('tracking', kind, ident),
            source, priority, kind, ident, err_x, err_y)

    if kind == 'object':
        return AttentionDecision(
            _status('lost', kind, ident), source, priority, kind, ident,
            note='no camera_normalized point for an object label')

    return AttentionDecision(
        _status('lost', kind, ident), source, priority, kind, ident,
        note='unknown kind')


# A last-seen target this far from the head still counts as an exit.
ANGLE_EXIT_MIN_RAD = 0.05


@dataclass(frozen=True)
class SearchConfig:
    """Search distances. The node reads these live.

    history_s, velocity_window_s, and sweep_half_s are the fixed windows
    (about 1 s of target angles, the last 0.5 s for exit speed, and a 1 s
    dwell on each sweep or scan waypoint). scan_pan_amplitude and
    scan_tilts are the wide search used when the target was never in view.
    find_timeout_s bounds that scan. search_timeout_s bounds a loss that
    started while tracking.
    """

    exit_burst_s: float = 1.0
    exit_step_rad: float = 0.3
    min_exit_speed: float = 0.05
    sweep_amplitude: float = 0.3
    search_timeout_s: float = 3.0
    history_s: float = 1.0
    velocity_window_s: float = 0.5
    sweep_half_s: float = 1.0
    scan_pan_amplitude: float = 1.2
    scan_tilts: tuple = (0.0, 0.2)
    find_timeout_s: float = 10.0


@dataclass
class SearchSnapshot:
    """Pose frozen when a search starts.

    mode 'exit' is a loss while tracking: pan and tilt are the last target
    angle, and the exit dirs step away from it. mode 'scan' is a target
    that was not in the first fresh message. scan_pan_sign is which pan
    end (+1 or -1) was nearer the head when the scan started.
    """

    lost_since_s: float
    pan: float
    tilt: float
    exit_pan_dir: float
    exit_tilt_dir: float
    skip_exit: bool
    mode: str = 'exit'
    scan_pan_sign: float = 1.0


@dataclass
class AttentionMachine:
    """Search bookkeeping for one attention request. No ROS."""

    phase: str = 'idle'
    snapshot: SearchSnapshot | None = None
    # (time_s, pan, tilt) of /gaze/target_angle while tracking. About 1 s.
    # Exit direction comes from this, not from head velocity.
    target_history: list = field(default_factory=list)
    # (time_s, image_x, image_y) while tracking. Kept so a later loss can
    # see where the target sat in the image. It does not set the exit sign.
    image_history: list = field(default_factory=list)
    # True after a person, largest_face, or unknown request until the
    # first fresh message of that kind. The cache from before the request
    # is not a sighting.
    awaiting_first: bool = False
    # Set when an unknown search first accepts a face. Later frames follow
    # this track id, including after the face is recognized or named.
    locked_track_id: str = ''


def _prune_history(samples: list, now_s: float, history_s: float) -> list:
    cutoff = now_s - history_s
    return [sample for sample in samples if sample[0] >= cutoff]


def record_target_sample(
    machine: AttentionMachine, time_s: float, pan: float, tilt: float,
    history_s: float = 1.0,
) -> None:
    """Append a raw target angle while tracking, and drop samples older than history_s.

    Samples are the unsmoothed /gaze/target_angle values. Search motion and
    head-servo readings are not recorded here.
    """
    if machine.phase != 'tracking':
        return
    machine.target_history.append((float(time_s), float(pan), float(tilt)))
    machine.target_history = _prune_history(machine.target_history, time_s, history_s)


def record_image_sample(
    machine: AttentionMachine, time_s: float, image_x: float, image_y: float,
    history_s: float = 1.0,
) -> None:
    """Append the target's normalized image point while tracking."""
    if machine.phase != 'tracking':
        return
    machine.image_history.append((float(time_s), float(image_x), float(image_y)))
    machine.image_history = _prune_history(machine.image_history, time_s, history_s)


def _speed_sign(velocity: float, min_speed: float) -> float:
    if abs(velocity) < min_speed:
        return 0.0
    if velocity > 0.0:
        return 1.0
    return -1.0


def _axis_velocity(samples, now_s: float, window_s: float, axis: int) -> float:
    """Oldest-to-newest slope inside (now_s - window_s, now_s]."""
    if window_s <= 0.0 or len(samples) < 2:
        return 0.0
    start = now_s - window_s
    window = sorted(
        (sample for sample in samples if start <= sample[0] <= now_s),
        key=lambda sample: sample[0])
    if len(window) < 2:
        return 0.0
    oldest = window[0]
    newest = window[-1]
    dt = newest[0] - oldest[0]
    if dt <= 0.0:
        return 0.0
    return (newest[axis] - oldest[axis]) / dt


def _window_samples(samples, now_s: float, window_s: float):
    if window_s <= 0.0:
        return []
    start = now_s - window_s
    return sorted(
        (sample for sample in samples if start <= sample[0] <= now_s),
        key=lambda sample: sample[0])


def _axis_exit_sign(
    samples, now_s: float, axis: int, head_angle: float | None, *,
    window_s: float, min_exit_speed: float, min_angle: float,
) -> float:
    """+1, -1, or 0 for one joint.

    Prefer the target-angle velocity over the last window when that window
    holds two samples and the speed reaches min_exit_speed. Otherwise use
    the sign of (last target angle - current head angle) when the head
    angle is known and the gap is over min_angle. Otherwise this axis has
    no direction.
    """
    window = _window_samples(samples, now_s, window_s)
    if len(window) >= 2:
        velocity = _axis_velocity(samples, now_s, window_s, axis)
        if abs(velocity) >= min_exit_speed:
            return _speed_sign(velocity, min_exit_speed)
    if samples and head_angle is not None:
        newest = max(samples, key=lambda sample: sample[0])
        gap = newest[axis] - float(head_angle)
        if abs(gap) > min_angle:
            if gap > 0.0:
                return 1.0
            return -1.0
    return 0.0


def exit_direction(
    samples, now_s: float, *,
    head_pan: float | None = None,
    head_tilt: float | None = None,
    window_s: float = 0.5,
    min_exit_speed: float = 0.05,
    min_angle: float = ANGLE_EXIT_MIN_RAD,
) -> tuple[float, float, bool]:
    """Pan sign, tilt sign, and whether the exit burst should be skipped.

    Signs come from target-angle velocity, then from the last target angle
    versus the current head angle. Head velocity is not an input. Image
    position is not an input. Both axes at 0 skips the burst and goes
    straight to the sweep.
    """
    pan_dir = _axis_exit_sign(
        samples, now_s, 1, head_pan,
        window_s=window_s, min_exit_speed=min_exit_speed, min_angle=min_angle)
    tilt_dir = _axis_exit_sign(
        samples, now_s, 2, head_tilt,
        window_s=window_s, min_exit_speed=min_exit_speed, min_angle=min_angle)
    return pan_dir, tilt_dir, pan_dir == 0.0 and tilt_dir == 0.0


def _last_target_angles(machine: AttentionMachine) -> tuple[float, float] | None:
    if not machine.target_history:
        return None
    newest = max(machine.target_history, key=lambda sample: sample[0])
    return newest[1], newest[2]


def _nearer_pan_sign(head_pan: float, amplitude: float) -> float:
    """+1 when +amplitude is nearer the head, else -1. A tie stays positive."""
    positive = abs(float(amplitude) - float(head_pan))
    negative = abs(-float(amplitude) - float(head_pan))
    if negative < positive:
        return -1.0
    return 1.0


def _scan_pose(
    snapshot: SearchSnapshot, elapsed: float, config: SearchConfig,
) -> tuple[float, float]:
    """One waypoint of the wide scan. Pan runs end to end at each tilt.

    The first waypoint is the pan end nearer the head at scan start
    (scan_pan_sign). Each tilt then visits that end and the opposite end,
    held for sweep_half_s. The pattern repeats until find_timeout_s.
    Angles are not clamped here.
    """
    amplitude = float(config.scan_pan_amplitude)
    tilts = tuple(config.scan_tilts) if config.scan_tilts else (0.0,)
    half = config.sweep_half_s if config.sweep_half_s > 0.0 else 1.0
    slot = int(elapsed / half) % (2 * len(tilts))
    tilt = float(tilts[slot // 2])
    sign = snapshot.scan_pan_sign if slot % 2 == 0 else -snapshot.scan_pan_sign
    return sign * amplitude, tilt


def search_head_target(
    snapshot: SearchSnapshot, now_s: float, config: SearchConfig,
) -> tuple[float, float] | None:
    """Absolute pan and tilt for this search tick, or None when time is up.

    An exit search holds one offset from the last target angle, then
    sweeps last-seen pan +/- sweep_amplitude with tilt held. A scan
    sweeps +/- scan_pan_amplitude at each scan tilt. Each call recomputes
    the pose from the snapshot and the clock. Nothing is queued. The pose
    is not clamped: gaze_node owns pan_limit and tilt_limit.
    """
    elapsed = now_s - snapshot.lost_since_s
    if snapshot.mode == 'scan':
        if elapsed >= config.find_timeout_s:
            return None
        return _scan_pose(snapshot, elapsed, config)
    if elapsed >= config.search_timeout_s:
        return None
    if (not snapshot.skip_exit) and elapsed < config.exit_burst_s:
        pan = snapshot.pan + snapshot.exit_pan_dir * config.exit_step_rad
        tilt = snapshot.tilt + snapshot.exit_tilt_dir * config.exit_step_rad
    else:
        sweep_t = elapsed if snapshot.skip_exit else elapsed - config.exit_burst_s
        if sweep_t < 0.0:
            sweep_t = 0.0
        half = config.sweep_half_s if config.sweep_half_s > 0.0 else 1.0
        sign = 1.0 if int(sweep_t / half) % 2 == 0 else -1.0
        pan = snapshot.pan + sign * config.sweep_amplitude
        tilt = snapshot.tilt
    return pan, tilt


def _clear_tracking_history(machine: AttentionMachine) -> None:
    machine.target_history = []
    machine.image_history = []


def _enter_search(
    machine: AttentionMachine, now_s: float, config: SearchConfig,
    head_pan: float | None, head_tilt: float | None,
) -> None:
    last = _last_target_angles(machine)
    if last is None:
        pan = 0.0 if head_pan is None else float(head_pan)
        tilt = 0.0 if head_tilt is None else float(head_tilt)
    else:
        pan, tilt = last
    pan_dir, tilt_dir, skip_exit = exit_direction(
        machine.target_history, now_s,
        head_pan=head_pan, head_tilt=head_tilt,
        window_s=config.velocity_window_s,
        min_exit_speed=config.min_exit_speed)
    machine.snapshot = SearchSnapshot(
        lost_since_s=now_s, pan=pan, tilt=tilt,
        exit_pan_dir=pan_dir, exit_tilt_dir=tilt_dir, skip_exit=skip_exit,
        mode='exit')
    machine.phase = 'searching'
    # The snapshot already holds the exit. Later samples are the search
    # itself, not the tracking that produced the direction.
    _clear_tracking_history(machine)


def _enter_scan(
    machine: AttentionMachine, now_s: float, config: SearchConfig,
    head_pan: float | None,
) -> None:
    head = 0.0 if head_pan is None else float(head_pan)
    machine.snapshot = SearchSnapshot(
        lost_since_s=now_s, pan=0.0, tilt=0.0,
        exit_pan_dir=0.0, exit_tilt_dir=0.0, skip_exit=True,
        mode='scan', scan_pan_sign=_nearer_pan_sign(head, config.scan_pan_amplitude))
    machine.phase = 'searching'
    machine.awaiting_first = False
    _clear_tracking_history(machine)


def _attention_status(
    command: AttentionCommand, state: str, machine: AttentionMachine | None = None,
) -> str:
    """Status text for one phase.

    unknown omits the id while searching or lost. While tracking, the id
    is the locked track, not the request id (that list is only tracks to
    pass over). Other kinds keep "<state> <kind> <id>".
    """
    kind = (command.kind or '').strip()
    if kind == 'unknown':
        if state == 'tracking':
            track = machine.locked_track_id if machine is not None else ''
            if track:
                return f'tracking unknown {track}'
            return 'tracking unknown'
        if state == 'lost':
            return 'lost unknown'
        return 'searching unknown'
    return _status(state, kind, command.id or '')


def _phase_status(machine: AttentionMachine, command: AttentionCommand) -> str:
    kind = (command.kind or '').strip()
    if machine.phase == 'idle' or kind in ('', 'none'):
        return 'idle'
    if machine.phase == 'done' or kind == 'point':
        return 'done point'
    if machine.phase == 'tracking':
        return _attention_status(command, 'tracking', machine)
    if machine.phase in ('searching', 'awaiting'):
        return _attention_status(command, 'searching', machine)
    return _attention_status(command, 'lost', machine)


def _hold(machine: AttentionMachine, command: AttentionCommand) -> AttentionCycle:
    return AttentionCycle(
        _phase_status(machine, command),
        command.source or '', int(command.priority), False)


def _lost_cycle(
    command: AttentionCommand, note: str = '',
    machine: AttentionMachine | None = None,
) -> AttentionCycle:
    return AttentionCycle(
        _attention_status(command, 'lost', machine),
        command.source or '', int(command.priority), False, note=note)


def _search_cycle(
    machine: AttentionMachine,
    command: AttentionCommand,
    now_s: float,
    config: SearchConfig,
    *,
    publish: bool,
    note: str = '',
) -> AttentionCycle:
    source = command.source or ''
    priority = int(command.priority)
    if machine.snapshot is None:
        machine.phase = 'lost'
        return _lost_cycle(command, note, machine)
    target = search_head_target(machine.snapshot, now_s, config)
    if target is None:
        machine.phase = 'lost'
        machine.snapshot = None
        return _lost_cycle(command, note, machine)
    pan, tilt = target
    status = _attention_status(command, 'searching', machine)
    if not publish:
        return AttentionCycle(status, source, priority, False, note=note)
    return AttentionCycle(
        status, source, priority, True, pan, tilt, note, HEAD_FRAME)


def resolve_unknown(
    command: AttentionCommand,
    people,
    locked_track_id: str,
    image_width: float = 640,
    image_height: float = 480,
) -> AttentionDecision:
    """Look point for an unknown request.

    Before a track is locked, the target is the largest unfamiliar face
    that the request id does not tell us to pass over. After the lock,
    the target is that track id even when the face now has a name or
    person_id. A different unfamiliar face does not replace it.
    """
    source = command.source or ''
    priority = int(command.priority)
    locked = _clean(locked_track_id)
    person = None
    if locked:
        for candidate in people or []:
            if _track_id(candidate) == locked:
                person = candidate
                break
    else:
        person = pick_unfamiliar_person(people, skipped_track_ids(command))
    if person is None:
        return AttentionDecision(
            'lost unknown', source, priority, 'unknown', locked,
            note='no unfamiliar face in the latest /people')
    err_x, err_y = normalized_error(person, image_width, image_height)
    track_id = _track_id(person)
    return AttentionDecision(
        f'tracking unknown {track_id}', source, priority, 'unknown', track_id,
        err_x, err_y)


def step_attention(
    machine: AttentionMachine,
    command: AttentionCommand,
    *,
    now_s: float,
    event: str,
    faces=None,
    people=None,
    point_done: bool = False,
    config: SearchConfig | None = None,
    image_width: float = 640,
    image_height: float = 480,
    pan: float | None = None,
    tilt: float | None = None,
) -> AttentionCycle:
    """Advance one attention event and say what to publish.

    event is 'request', 'faces', 'people', or 'timer'. A point request
    never searches. person and unknown only change state on /people, and
    largest_face only on /faces. The timer is what publishes head-frame
    search targets. A fresh message that contains the target publishes
    a camera_normalized point and returns to tracking.

    A person, largest_face, or unknown request waits for the next fresh
    message. If that message does not contain the target, the search is
    a wide scan. unknown's target is an unfamiliar face (no person_id
    and no name). The first one found is locked by track id, and a
    later name or person_id does not drop it. Losing a target that was
    being tracked uses the exit burst instead. pan and tilt are the
    current head angles, used for the exit fallback and for which scan
    end is nearer. Timeouts and scan distances are the same SearchConfig
    fields person uses. This function does not clamp.
    """
    config = config or SearchConfig()
    kind = (command.kind or '').strip()
    source = command.source or ''
    priority = int(command.priority)

    if event == 'request':
        # The latest request replaces the previous target and its search.
        # Cached faces from before this request are not a sighting.
        machine.phase = 'idle'
        machine.snapshot = None
        machine.awaiting_first = False
        machine.locked_track_id = ''
        _clear_tracking_history(machine)

    if kind in ('', 'none'):
        machine.phase = 'idle'
        machine.snapshot = None
        machine.awaiting_first = False
        return AttentionCycle('idle', source, priority, False)

    if kind == 'point':
        machine.phase = 'done'
        machine.snapshot = None
        machine.awaiting_first = False
        if event == 'request' and not point_done:
            return AttentionCycle(
                'done point', source, priority, True,
                _clamp(float(command.x), -1.0, 1.0),
                _clamp(float(command.y), -1.0, 1.0),
                '', CAMERA_FRAME)
        return AttentionCycle('done point', source, priority, False)

    if kind not in ('largest_face', 'person', 'unknown'):
        decision = resolve_attention(
            command, faces, image_width, image_height, people)
        machine.phase = 'lost'
        machine.snapshot = None
        machine.awaiting_first = False
        machine.locked_track_id = ''
        return AttentionCycle(
            decision.status, source, priority, False, note=decision.note)

    if event == 'request':
        machine.phase = 'awaiting'
        machine.awaiting_first = True
        return AttentionCycle(
            _attention_status(command, 'searching', machine),
            source, priority, False)

    # A face array must not end a person or unknown search, and /people
    # must not end a largest_face search.
    if event == 'faces' and kind != 'largest_face':
        return _hold(machine, command)
    if event == 'people' and kind not in ('person', 'unknown'):
        return _hold(machine, command)

    if machine.awaiting_first and event == 'timer':
        return AttentionCycle(
            _attention_status(command, 'searching', machine),
            source, priority, False)

    if kind == 'unknown':
        decision = resolve_unknown(
            command, people, machine.locked_track_id, image_width, image_height)
    else:
        decision = resolve_attention(
            command, faces, image_width, image_height, people)
    visible = decision.look_x is not None and decision.look_y is not None
    if machine.awaiting_first and event in ('faces', 'people'):
        machine.awaiting_first = False
        if not visible:
            _enter_scan(machine, now_s, config, pan)
            return _search_cycle(
                machine, command, now_s, config,
                publish=False, note=decision.note)
    if visible:
        if kind == 'unknown' and decision.id:
            machine.locked_track_id = decision.id
        machine.phase = 'tracking'
        machine.snapshot = None
        machine.awaiting_first = False
        if event in ('faces', 'people'):
            record_image_sample(
                machine, now_s, decision.look_x, decision.look_y, config.history_s)
        publish = event in ('faces', 'people')
        if not publish:
            return AttentionCycle(
                decision.status, decision.source, decision.priority, False,
                note=decision.note)
        return AttentionCycle(
            decision.status, decision.source, decision.priority, True,
            decision.look_x, decision.look_y, decision.note, CAMERA_FRAME)

    if machine.phase == 'tracking':
        _enter_search(machine, now_s, config, pan, tilt)
    if machine.phase == 'searching':
        # Head targets are published on the timer. The message that lost
        # the target only changes the status.
        return _search_cycle(
            machine, command, now_s, config,
            publish=event == 'timer', note=decision.note)
    machine.phase = 'lost'
    machine.snapshot = None
    return AttentionCycle(
        decision.status, decision.source, decision.priority, False,
        note=decision.note)
