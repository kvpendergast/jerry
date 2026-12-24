"""Publish /people from synthetic /faces on a private domain and a temp db.

This never opens ~/.deskbot/people.db. db_path is a pytest tmp_path passed
as a ROS parameter before MemoryNode is constructed.
"""

import os
import time
from pathlib import Path

# Set before rclpy is imported so this process stays off the desk domain.
os.environ['ROS_DOMAIN_ID'] = '93'
os.environ['ROS_LOCALHOST_ONLY'] = '1'

import numpy as np
import rclpy
from rclpy.node import Node

from deskbot_interfaces.msg import Face, FaceArray, PersonEvent, TrackedPersonArray
from deskbot_interfaces.srv import BindName
from deskbot_memory.memory_node import MemoryNode

REAL_DB = Path.home() / '.deskbot' / 'people.db'


class _Probe(Node):
    def __init__(self) -> None:
        super().__init__('param_probe')
        self.declare_parameter('db_path', str(REAL_DB))
        self.db_path = self.get_parameter('db_path').value


def _face_array(sec: int, nanosec: int, box=None) -> FaceArray:
    msg = FaceArray()
    msg.header.stamp.sec = sec
    msg.header.stamp.nanosec = nanosec
    msg.header.frame_id = 'camera'
    if box is None:
        return msg
    face = Face()
    face.x, face.y, face.width, face.height = box
    face.score = 0.9
    vector = np.ones(512, dtype=np.float32)
    vector /= np.linalg.norm(vector)
    face.embedding = [float(value) for value in vector]
    msg.faces.append(face)
    return msg


def _unit(values) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


FRIEND = _unit(np.ones(512))
STRANGER = _unit(np.concatenate([np.full(256, -1.0), np.ones(256)]))


def _start(tmp_path, *overrides):
    db_path = tmp_path / 'people.db'
    assert db_path != REAL_DB
    rclpy.init(args=['--ros-args', '-p', f'db_path:={db_path}', *overrides])
    probe = _Probe()
    try:
        assert Path(probe.db_path) == db_path
    finally:
        probe.destroy_node()
    node = MemoryNode()
    assert node._db_path == db_path
    return node


def _bind(node, track_id: str, name: str) -> None:
    client = node.create_client(BindName, '/bind_name')
    assert client.wait_for_service(timeout_sec=2.0)
    request = BindName.Request()
    request.track_id = track_id
    request.name = name
    future = client.call_async(request)
    rclpy.spin_until_future_complete(node, future, timeout_sec=3.0)
    assert future.result() is not None and future.result().success


def _spin_until(node, predicate, timeout_s: float) -> None:
    deadline = node.get_clock().now().nanoseconds + int(timeout_s * 1e9)
    while node.get_clock().now().nanoseconds < deadline:
        rclpy.spin_once(node, timeout_sec=0.05)
        if predicate():
            return
    raise AssertionError('timed out waiting for /people')


def test_people_header_name_and_empty_array(tmp_path):
    node = _start(tmp_path)
    received = []
    node.create_subscription(
        TrackedPersonArray, '/people', received.append, 10)
    publisher = node.create_publisher(FaceArray, '/faces', 10)
    try:
        first = _face_array(12, 34, (10, 20, 30, 40))

        def publish_first():
            publisher.publish(first)
            return received and received[-1].header.stamp.sec == 12

        _spin_until(node, publish_first, 3.0)
        people = received[-1]
        assert people.header.stamp.sec == 12
        assert people.header.stamp.nanosec == 34
        assert people.header.frame_id == 'camera'
        assert len(people.people) == 1
        person = people.people[0]
        assert person.track_id == 't1'
        assert person.name == ''
        assert person.state == 'TENTATIVE'
        assert (person.x, person.y, person.width, person.height) == (10, 20, 30, 40)

        _bind(node, 't1', 'Test')

        named = _face_array(13, 1, (10, 20, 30, 40))

        def publish_named():
            publisher.publish(named)
            return (
                received
                and received[-1].header.stamp.sec == 13
                and received[-1].people
                and received[-1].people[0].name == 'Test'
            )

        _spin_until(node, publish_named, 3.0)
        assert received[-1].people[0].state == 'KNOWN'
        assert received[-1].people[0].score > 0.0
        assert received[-1].header.stamp.nanosec == 1
        assert received[-1].header.frame_id == 'camera'

        empty = _face_array(14, 2)

        def publish_empty():
            publisher.publish(empty)
            return (
                received
                and received[-1].header.stamp.sec == 14
                and len(received[-1].people) == 0
            )

        _spin_until(node, publish_empty, 3.0)
        assert received[-1].header.stamp.nanosec == 2
        assert received[-1].header.frame_id == 'camera'
    finally:
        node.destroy_node()
        rclpy.shutdown()


def _drain(node, spins: int = 10) -> None:
    for _ in range(spins):
        rclpy.spin_once(node, timeout_sec=0.02)


def _publish_faces(node, publisher, received, sec, specs):
    msg = FaceArray()
    msg.header.stamp.sec = sec
    msg.header.stamp.nanosec = 1
    msg.header.frame_id = 'camera'
    for box, vector in specs:
        face = Face()
        face.x, face.y, face.width, face.height = box
        face.score = 0.9
        face.embedding = [float(value) for value in vector]
        msg.faces.append(face)

    publisher.publish(msg)
    _spin_until(
        node,
        lambda: received and received[-1].header.stamp.sec == sec,
        3.0,
    )
    # /person_events can arrive after /people. Drain before the caller checks.
    _drain(node)
    return received[-1]


def test_provisional_name_before_recognized(tmp_path):
    node = _start(
        tmp_path,
        '-p', 'lost_timeout_s:=0.3',
        '-p', 'greet_cooldown_s:=0.0',
    )
    received = []
    events = []
    node.create_subscription(TrackedPersonArray, '/people', received.append, 10)
    node.create_subscription(PersonEvent, '/person_events', events.append, 10)
    publisher = node.create_publisher(FaceArray, '/faces', 10)
    friend_box = (10, 20, 30, 40)
    stranger_box = (400, 300, 50, 60)
    try:
        _publish_faces(node, publisher, received, 1, [(friend_box, FRIEND)])
        assert received[-1].people[0].name == ''
        assert received[-1].people[0].state == 'TENTATIVE'
        _bind(node, 't1', 'Test')

        time.sleep(0.4)
        empty = _face_array(2, 1)
        publisher.publish(empty)
        _spin_until(
            node,
            lambda: received and received[-1].header.stamp.sec == 2 and not received[-1].people,
            3.0,
        )
        _drain(node)
        assert node._tracks['t1'].state == 'LOST'

        pair = [(friend_box, FRIEND), (stranger_box, STRANGER)]
        first = _publish_faces(node, publisher, received, 3, pair)
        by_x = {person.x: person for person in first.people}
        friend = by_x[friend_box[0]]
        stranger = by_x[stranger_box[0]]
        assert friend.state == 'TENTATIVE'
        assert friend.name == 'Test'
        assert friend.person_id
        assert friend.score >= node._match_threshold
        # The track itself stays unnamed until confirm_frames.
        stored = node._tracks[friend.track_id]
        assert stored.state == 'TENTATIVE'
        assert stored.name == ''
        assert stored.person_id == ''
        assert stranger.state == 'TENTATIVE'
        assert stranger.name == ''
        assert stranger.person_id == ''
        assert not any(event.type == PersonEvent.RECOGNIZED for event in events)

        for sec in (4, 5, 6):
            _publish_faces(node, publisher, received, sec, pair)
            assert not any(event.type == PersonEvent.RECOGNIZED for event in events)
            named = next(person for person in received[-1].people if person.x == friend_box[0])
            assert named.state == 'TENTATIVE'
            assert named.name == 'Test'

        known = _publish_faces(node, publisher, received, 7, pair)
        named = next(person for person in known.people if person.x == friend_box[0])
        assert named.state == 'KNOWN'
        assert named.name == 'Test'
        recognized = [event for event in events if event.type == PersonEvent.RECOGNIZED]
        assert len(recognized) == 1
        assert recognized[0].name == 'Test'
        assert recognized[0].track_id == named.track_id
    finally:
        node.destroy_node()
        rclpy.shutdown()
