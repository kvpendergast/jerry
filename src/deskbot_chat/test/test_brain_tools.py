"""Brain remember_person and focus_on against a temporary people db.

The LLM is not called. ROS_DOMAIN_ID is private and db_path is a pytest
tmp_path, so this never opens ~/.deskbot/people.db.
"""

import os
import sqlite3
import threading
import time
from pathlib import Path

os.environ['ROS_DOMAIN_ID'] = '94'
os.environ['ROS_LOCALHOST_ONLY'] = '1'

import numpy as np
import pytest
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter

from pydantic_ai import models
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from deskbot_chat.brain_node import DEFAULT_SYSTEM_PROMPT, TOOLS, BrainNode
from deskbot_interfaces.msg import AttentionRequest, Face, FaceArray
from deskbot_memory.memory_node import MemoryNode
from std_msgs.msg import String

models.ALLOW_MODEL_REQUESTS = False

REAL_DB = Path.home() / '.deskbot' / 'people.db'


def _idle_model(messages, info):
    return ModelResponse(parts=[TextPart('ok')])


def _tool_model(calls, name, args):
    def complete(messages, info):
        calls['n'] += 1
        return ModelResponse(parts=[ToolCallPart(name, args)])

    return FunctionModel(complete)


def _unit(values) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


FRIEND = _unit(np.ones(512))
STRANGER = _unit(np.concatenate([np.full(256, -1.0), np.ones(256)]))
OTHER = _unit(np.concatenate([np.ones(256), np.full(256, -1.0)]))


def test_system_prompt_lists_the_tools():
    descriptions = {
        'remember_person': (
            'Name an unfamiliar face. If nobody new is in view, '
            'look around for them.'
        ),
        'find_new_person': 'Look around for a face you do not know yet.',
        'focus_on': 'Turn to look for a person you already know.',
        'stop_focus': 'Stop looking for a person.',
    }
    by_name = {tool['function']['name']: tool['function'] for tool in TOOLS}
    for name, line in descriptions.items():
        assert by_name[name]['description'] == line
        assert line in DEFAULT_SYSTEM_PROMPT


class _World:
    def __init__(self, tmp_path: Path) -> None:
        self.db_path = tmp_path / 'people.db'
        assert self.db_path != REAL_DB
        rclpy.init()
        self.memory = MemoryNode(parameter_overrides=[
            Parameter('db_path', Parameter.Type.STRING, str(self.db_path)),
        ])
        assert self.memory._db_path == self.db_path
        assert self.memory._db_path != REAL_DB
        self.brain = BrainNode()
        # The live provider is not called. Camera events stay out of the tool tests.
        self.brain.use_model(FunctionModel(_idle_model))
        # First PydanticAI turn pays import/setup cost. Warm it before tools run.
        self.brain.make_reply('warmup')
        self.brain._history = []
        original_dispatch = self.brain._dispatch

        def _dispatch(item):
            if item[0] == 'event':
                return ''
            return original_dispatch(item)

        self.brain._dispatch = _dispatch
        self.executor = MultiThreadedExecutor()
        self.executor.add_node(self.memory)
        self.executor.add_node(self.brain)
        self._thread = threading.Thread(target=self.executor.spin, daemon=True)
        self._thread.start()
        self._faces = self.brain.create_publisher(FaceArray, '/faces', 10)
        self.requests = []
        self.replies = []
        self.brain.create_subscription(
            AttentionRequest, '/attention_request', self.requests.append, 10)
        self.brain.create_subscription(String, '/text_out', self.replies.append, 10)
        self._status = self.brain.create_publisher(String, '/attention_status', 10)
        assert self.brain._list_people.wait_for_service(timeout_sec=10.0)
        assert self.brain._bind.wait_for_service(timeout_sec=10.0)

    def shutdown(self) -> None:
        self.executor.shutdown()
        self._thread.join(timeout=2.0)
        self.brain.llm.close()
        self.brain.destroy_node()
        self.memory.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    def publish_faces(self, sec: int, specs) -> tuple:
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
        stamp = sec * 1_000_000_000 + 1
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            self._faces.publish(msg)
            with self.brain._lock:
                if self.brain._people_stamp_ns == stamp:
                    return self.brain._people
            time.sleep(0.05)
        raise AssertionError(f'timed out waiting for /people stamp {sec}')

    def embedding_count(self) -> int:
        connection = sqlite3.connect(self.db_path)
        try:
            return connection.execute('SELECT COUNT(*) FROM embeddings').fetchone()[0]
        finally:
            connection.close()

    def stored_names(self) -> list:
        connection = sqlite3.connect(self.db_path)
        try:
            return [row[0] for row in connection.execute('SELECT name FROM people ORDER BY name')]
        finally:
            connection.close()

    def wait_requests(self, count: int) -> None:
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            if len(self.requests) >= count:
                return
            time.sleep(0.02)
        if len(self.requests) >= count:
            return
        raise AssertionError(f'expected {count} attention requests, saw {len(self.requests)}')

    def publish_status(self, text: str) -> None:
        msg = String()
        msg.data = text
        self._status.publish(msg)

    def wait_replies(self, count: int) -> None:
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            if len(self.replies) >= count:
                return
            time.sleep(0.02)
        if len(self.replies) >= count:
            return
        raise AssertionError(
            f'expected {count} replies, saw {[msg.data for msg in self.replies]}')

    def wait_track(self, track_id: str) -> None:
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            with self.brain._lock:
                if self.brain._unknown_track == track_id:
                    return
            time.sleep(0.02)
        with self.brain._lock:
            if self.brain._unknown_track == track_id:
                return
        raise AssertionError(f'attention track did not become {track_id}')


@pytest.fixture
def world(tmp_path):
    item = None
    try:
        item = _World(tmp_path)
        yield item
    finally:
        if item is not None:
            item.shutdown()
        elif rclpy.ok():
            rclpy.shutdown()


def test_remember_person_with_no_unfamiliar_face(world):
    people = world.publish_faces(1, [])
    assert people == ()
    assert world.brain.remember_person('Alex') == 'Let me find them.'
    world.wait_requests(1)
    assert world.requests[-1].kind == 'unknown'
    assert world.requests[-1].id == ''
    assert world.requests[-1].source == 'brain'
    assert world.brain._pending_name == 'Alex'
    assert world.stored_names() == []


def test_remember_person_names_the_one_unknown_face(world):
    people = world.publish_faces(1, [((10, 20, 30, 40), FRIEND)])
    assert len(people) == 1
    assert people[0]['name'] == ''
    assert people[0]['person_id'] == ''

    calls = {'n': 0}
    world.brain.use_model(_tool_model(calls, 'remember_person', {'name': 'Alex'}))
    assert world.brain.make_reply('this is Alex') == "Got it, that's Alex"
    assert calls['n'] == 1
    assert world.stored_names() == ['Alex']
    assert world.brain._known_name('alex') == 'Alex'


def test_remember_person_asks_when_several_faces_are_unknown(world):
    people = world.publish_faces(1, [
        ((10, 20, 30, 40), FRIEND),
        ((400, 300, 50, 60), STRANGER),
    ])
    assert len(people) == 2
    assert all(person['name'] == '' and person['person_id'] == '' for person in people)
    reply = world.brain.remember_person('Alex')
    assert reply == "There's more than one unfamiliar face in view. Which one do you mean?"
    assert world.stored_names() == []
    assert world.embedding_count() == 0


def test_remember_person_asks_instead_of_merging_an_existing_name(world):
    world.publish_faces(1, [((10, 20, 30, 40), FRIEND)])
    assert world.brain.remember_person('Alex') == "Got it, that's Alex"
    before = world.embedding_count()
    assert before > 0
    people = world.publish_faces(2, [
        ((10, 20, 30, 40), FRIEND),
        ((400, 300, 50, 60), STRANGER),
    ])
    unknown = [person for person in people if not person['name'] and not person['person_id']]
    named = [person for person in people if person['name']]
    assert len(unknown) == 1
    assert len(named) == 1
    reply = world.brain.remember_person('Alex')
    assert reply == (
        "I already know Alex. Should I add this face to Alex, or pick a different name?"
    )
    assert world.embedding_count() == before
    assert world.stored_names() == ['Alex']


def test_focus_on_unknown_name_does_not_publish(world):
    reply = world.brain.focus_on('Alex')
    assert reply == "I don't know anyone named Alex."
    time.sleep(0.3)
    assert world.requests == []
    assert world.brain._focus_name is None


def test_focus_on_known_name_publishes_and_announces_once(world):
    world.publish_faces(1, [((10, 20, 30, 40), FRIEND)])
    assert world.brain.remember_person('Alex') == "Got it, that's Alex"
    world.publish_faces(2, [((400, 300, 50, 60), STRANGER)])
    assert world.brain.remember_person('Ada') == "Got it, that's Ada"

    calls = {'n': 0}
    world.brain.use_model(_tool_model(calls, 'focus_on', {'name': 'alex'}))
    assert world.brain.make_reply('focus on Alex') == 'Looking for Alex'
    assert calls['n'] == 1
    world.wait_requests(1)
    request = world.requests[-1]
    assert request.kind == 'person'
    assert request.id == 'Alex'
    assert request.source == 'brain'

    # A newer request replaces the one being watched.
    assert world.brain.focus_on('Ada') == 'Looking for Ada'
    world.wait_requests(2)
    assert world.requests[-1].kind == 'person'
    assert world.requests[-1].id == 'Ada'
    assert world.requests[-1].source == 'brain'

    world.publish_status('lost person Alex')
    world.publish_status('tracking person Ada')
    world.publish_status('tracking person Ada')
    world.wait_replies(1)
    assert [msg.data for msg in world.replies] == ["There's Ada"]
    world.publish_status('lost person Ada')
    time.sleep(0.3)
    assert [msg.data for msg in world.replies] == ["There's Ada"]

    assert world.brain.stop_focus() == "Okay, I'll stop looking."
    world.wait_requests(3)
    assert world.requests[-1].kind == 'none'
    assert world.requests[-1].source == 'brain'
    world.publish_status('tracking person Ada')
    time.sleep(0.3)
    assert [msg.data for msg in world.replies] == ["There's Ada"]


def _reply_text(world) -> list:
    return [msg.data for msg in world.replies]


def test_remember_person_binds_the_tracked_unknown_face(world):
    people = world.publish_faces(1, [
        ((10, 20, 30, 40), FRIEND),
        ((400, 300, 80, 90), STRANGER),
    ])
    assert len(people) == 2
    tracked = people[0]['track_id']
    other = people[1]['track_id']
    world.publish_status(f'tracking unknown {tracked}')
    world.wait_track(tracked)
    assert world.brain.remember_person('Alex') == "Got it, that's Alex"
    again = world.publish_faces(2, [
        ((10, 20, 30, 40), FRIEND),
        ((400, 300, 80, 90), STRANGER),
    ])
    named = [person for person in again if person['name'] == 'Alex']
    unknown = [
        person for person in again
        if not person['name'] and not person['person_id']
    ]
    assert [person['track_id'] for person in named] == [tracked]
    assert [person['track_id'] for person in unknown] == [other]


def test_remember_person_search_confirms_binds_or_keeps_looking(world):
    assert world.publish_faces(1, []) == ()
    assert world.brain.remember_person('Sam') == 'Let me find them.'
    assert world.brain._pending_name == 'Sam'
    world.wait_requests(1)

    # Status from before this search is not an outcome.
    world.publish_status('lost unknown')
    world.publish_status('tracking unknown t-old')
    time.sleep(0.3)
    assert _reply_text(world) == []
    assert world.brain._pending_name == 'Sam'

    people = world.publish_faces(2, [((10, 20, 40, 40), FRIEND)])
    track = people[0]['track_id']
    world.publish_status('searching unknown')
    world.publish_status(f'tracking unknown {track}')
    world.publish_status(f'tracking unknown {track}')
    world.wait_replies(1)
    assert _reply_text(world) == ['Is this Sam?']

    assert world.brain.answer_pending(False) == ''
    assert world.stored_names() == []
    assert world.brain._pending_name == 'Sam'
    assert world.brain._confirm_track is None
    world.wait_requests(2)
    assert world.requests[-1].kind == 'unknown'
    assert world.requests[-1].id == track
    assert world.requests[-1].source == 'brain'

    # The rejected track is not asked again. A lost report ends the search.
    world.publish_status(f'tracking unknown {track}')
    time.sleep(0.2)
    assert _reply_text(world) == ['Is this Sam?']
    world.publish_status('searching unknown')
    world.publish_status('lost unknown')
    world.publish_status('lost unknown')
    world.wait_replies(2)
    assert _reply_text(world) == ['Is this Sam?', "I couldn't find anyone new."]
    assert world.brain._pending_name is None
    assert world.stored_names() == []


def test_remember_person_search_binds_on_yes(world):
    assert world.publish_faces(1, []) == ()
    assert world.brain.remember_person('Sam') == 'Let me find them.'
    people = world.publish_faces(2, [((10, 20, 40, 40), FRIEND)])
    track = people[0]['track_id']
    world.publish_status('searching unknown')
    world.publish_status(f'tracking unknown {track}')
    world.wait_replies(1)
    assert _reply_text(world) == ['Is this Sam?']
    assert world.brain._dispatch(('text', 'yes')) == "Got it, that's Sam"
    assert world.stored_names() == ['Sam']
    assert world.brain._pending_name is None
    world.publish_status('lost unknown')
    time.sleep(0.3)
    assert _reply_text(world) == ['Is this Sam?']


def test_remember_person_search_keeps_the_existing_name_question(world):
    world.publish_faces(1, [((10, 20, 30, 40), FRIEND)])
    assert world.brain.remember_person('Alex') == "Got it, that's Alex"
    before = world.embedding_count()
    # Only the known face is in view, so this name starts a search.
    people = world.publish_faces(2, [((10, 20, 30, 40), FRIEND)])
    assert people[0]['name'] == 'Alex'
    assert world.brain.remember_person('Alex') == 'Let me find them.'
    assert world.brain._pending_name == 'Alex'
    world.publish_status('searching unknown')
    world.publish_status('tracking unknown t-new')
    world.wait_replies(1)
    assert _reply_text(world) == ['Is this Alex?']
    reply = world.brain.answer_pending(True)
    assert reply == (
        "I already know Alex. Should I add this face to Alex, or pick a different name?"
    )
    assert world.embedding_count() == before
    assert world.stored_names() == ['Alex']
    assert world.brain._pending_name is None


def test_new_request_or_stop_cancels_a_pending_name(world):
    assert world.publish_faces(1, []) == ()
    assert world.brain.remember_person('Alex') == 'Let me find them.'
    assert world.brain.find_new_person() == 'Looking for someone new.'
    assert world.brain._pending_name is None
    world.wait_requests(2)
    assert world.requests[-1].kind == 'unknown'
    assert world.requests[-1].id == ''
    world.publish_status('lost unknown')
    world.publish_status('searching unknown')
    world.publish_status('tracking unknown t1')
    world.publish_status('tracking unknown t1')
    world.wait_replies(1)
    assert _reply_text(world) == ["I see someone I don't know. Who's this?"]
    world.publish_status('lost unknown')
    world.publish_status('lost unknown')
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        with world.brain._lock:
            if world.brain._unknown_track is None:
                break
        time.sleep(0.02)
    world.publish_status('lost unknown')
    time.sleep(0.1)
    assert _reply_text(world) == ["I see someone I don't know. Who's this?"]

    assert world.brain.remember_person('Ada') == 'Let me find them.'
    assert world.brain._pending_name == 'Ada'
    assert world.brain.stop_focus() == "Okay, I'll stop looking."
    assert world.brain._pending_name is None
    world.wait_requests(4)
    assert world.requests[-1].kind == 'none'
    world.publish_status('searching unknown')
    world.publish_status('tracking unknown t2')
    world.publish_status('lost unknown')
    time.sleep(0.3)
    assert _reply_text(world) == ["I see someone I don't know. Who's this?"]

    world.publish_faces(2, [((10, 20, 30, 40), FRIEND)])
    assert world.brain.remember_person('Alex') == "Got it, that's Alex"
    assert world.publish_faces(3, []) == ()
    assert world.brain.remember_person('Sam') == 'Let me find them.'
    assert world.brain.focus_on('Alex') == 'Looking for Alex'
    assert world.brain._pending_name is None
    world.publish_status('tracking unknown t3')
    world.publish_status('searching unknown')
    world.publish_status('tracking person Alex')
    world.wait_replies(2)
    assert _reply_text(world)[-1] == "There's Alex"
    assert 'Is this Sam?' not in _reply_text(world)


def test_find_new_person_is_a_tool_and_ignores_a_stale_loss(world):
    calls = {'n': 0}
    world.brain.use_model(_tool_model(calls, 'find_new_person', {}))
    assert world.brain.make_reply('look for someone new') == 'Looking for someone new.'
    assert calls['n'] == 1
    world.wait_requests(1)
    assert world.requests[-1].kind == 'unknown'
    assert world.requests[-1].source == 'brain'
    world.publish_status('lost unknown')
    time.sleep(0.3)
    assert _reply_text(world) == []
    world.publish_status('searching unknown')
    world.publish_status('lost unknown')
    world.publish_status('lost unknown')
    world.wait_replies(1)
    assert _reply_text(world) == ["I didn't find anyone new."]
