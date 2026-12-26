"""Chat brain. Picks a PydanticAI model from config and runs Deskbot tools.

The default model is xAI/Grok (`xai:grok-4.3`, or the bare ROS param
`grok-4.3`). Other providers use a `provider:model` string such as
`openai:...`, `anthropic:...`, `google:...`, `openrouter:...`, or
`ollama:...`. The shell loads API keys from the environment. This file
does not read .env and never logs a key.

Text from /text_in and camera events from /person_events share one worker
queue, so they stay in order. The model call and the memory service calls
run on that worker. Subscriptions only enqueue, the way a Node handler
hands work off so the event loop stays free.

A /voice/turn_in JSON envelope published just before /text_in carries a
turn id. The same id comes back on /voice/turn_out just before /text_out,
with the brain's timestamps. /text_in and /text_out stay plain text.
A line typed on the terminal has no envelope, so its id is left empty.

When stream_replies is on, each finished sentence is also published on
/voice/reply_stream as it is ready, then one end message whose text is the
full reply. /text_out is still that full reply, once, at the end. Replies
that are not generated as a stream (attention, a confirmation, an error)
are one sentence plus end on the same topic, so they are still spoken.

/voice/cancel ({"turn_id", "reply_id"}) asks the worker to stop the reply
it is streaming. The model stream is cancelled when one is open. Sentences
already published stay published. History keeps those sentences (and any
tool call that already finished) and drops the rest. The next turn runs
normally. A cancel that names a different turn is ignored.

remember_person, find_new_person, focus_on, and stop_focus are tools on
that same path. focus_on, find_new_person, and a remember_person search
publish /attention_request and return. The outcome is read later from
/attention_status and spoken once for that request.
"""

import queue
import threading
import time

import rclpy
from pydantic_ai import Tool
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from deskbot_interfaces.msg import AttentionRequest, PersonEvent, TrackedPersonArray
from deskbot_interfaces.srv import BindName, ListPeople
from std_msgs.msg import String

from deskbot_chat.llm import (
    MAX_TURNS,
    DeskbotLlm,
    PartialReplyError,
    history_after_cancel,
)
from deskbot_chat.sentences import split_sentences

try:
    from deskbot_voice.latency import (
        CANCEL_TOPIC,
        REPLY_STREAM_TOPIC,
        TURN_IN_TOPIC,
        TURN_OUT_TOPIC,
        TurnMatcher,
        decode_cancel,
        encode_reply_event,
        encode_turn_out,
        new_turn_id,
    )
except ImportError:  # source checkout, before this package is installed
    import sys
    from pathlib import Path
    _voice_src = Path(__file__).resolve().parents[2] / 'deskbot_voice'
    if _voice_src.is_dir():
        _voice_path = str(_voice_src)
        if _voice_path not in sys.path:
            sys.path.insert(0, _voice_path)
        import deskbot_voice
        if _voice_path not in deskbot_voice.__path__:
            deskbot_voice.__path__.append(_voice_path)
    from deskbot_voice.latency import (
        CANCEL_TOPIC,
        REPLY_STREAM_TOPIC,
        TURN_IN_TOPIC,
        TURN_OUT_TOPIC,
        TurnMatcher,
        decode_cancel,
        encode_reply_event,
        encode_turn_out,
        new_turn_id,
    )
from deskbot_chat.llm_config import (
    default_base_url_from_env,
    default_model_from_env,
    missing_credentials_message,
    redact_secrets,
    resolve_config,
)

SERVICE_TIMEOUT = 2.0
# One turn starts at a user message (speech or a camera event) and includes
# the assistant reply plus any tool call and its result. Keep the latest 20.
DEFAULT_SYSTEM_PROMPT = (
    'You are Deskbot, a small desk robot with a camera on a pan-tilt head. '
    "You're chatting through a text terminal for now. "
    'Keep replies to one to three short sentences. '
    "Lines starting with [event] are camera observations, not things anyone said. "
    'When a known person appears, greet them by name in one short, warm line. '
    'When an unknown person appears, say hi and ask their name. '
    'When someone answers with their name after you asked, call remember_person '
    'with that name. Only call it when the person clearly gave their name; if it '
    "is unclear, ask again. Never invent names, and never mention track ids aloud. "
    "Don't comment on someone leaving unless they're mid-conversation. "
    'When someone asks you to look at a person you know, call focus_on. '
    'When they say to stop looking, call stop_focus. '
    'When someone introduces a person who may not be in view yet, call remember_person. '
    'When they ask you to find someone you have not met, call find_new_person. '
    'Tools: '
    'remember_person(name): Name an unfamiliar face. If nobody new is in view, '
    'look around for them. '
    'find_new_person(): Look around for a face you do not know yet. '
    'focus_on(name): Turn to look for a person you already know. '
    'stop_focus(): Stop looking for a person.'
)
UNREACHABLE = "Sorry, I couldn't reach my brain just now"
TOOLS = [
    {
        'type': 'function',
        'function': {
            'name': 'bind_name',
            'description': (
                'Remember the name of a person the camera is tracking. '
                'Use the track_id from the latest unknown-person event.'
            ),
            'parameters': {
                'type': 'object',
                'properties': {
                    'track_id': {'type': 'string'},
                    'name': {'type': 'string'},
                },
                'required': ['track_id', 'name'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'remember_person',
            'description': (
                'Name an unfamiliar face. If nobody new is in view, '
                'look around for them.'
            ),
            'parameters': {
                'type': 'object',
                'properties': {
                    'name': {'type': 'string'},
                },
                'required': ['name'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'find_new_person',
            'description': 'Look around for a face you do not know yet.',
            'parameters': {'type': 'object', 'properties': {}},
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'focus_on',
            'description': 'Turn to look for a person you already know.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'name': {'type': 'string'},
                },
                'required': ['name'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'stop_focus',
            'description': 'Stop looking for a person.',
            'parameters': {'type': 'object', 'properties': {}},
        },
    },
]


class BrainNode(Node):
    def __init__(self) -> None:
        # A Node is one process on the ROS graph, like one Node.js process.
        super().__init__('brain_node')
        # Default xai:grok-4.3. Bare grok-4.3 still maps to xAI.
        self.declare_parameter('model', default_model_from_env())
        self.declare_parameter('base_url', default_base_url_from_env())
        self.declare_parameter('system_prompt', DEFAULT_SYSTEM_PROMPT)
        self.declare_parameter('latency_logging', True)
        self.declare_parameter('stream_replies', True)
        self.model = self.get_parameter('model').get_parameter_value().string_value
        self.base_url = self.get_parameter('base_url').get_parameter_value().string_value
        self.system_prompt = (
            self.get_parameter('system_prompt').get_parameter_value().string_value)
        self._latency_logging = bool(self.get_parameter('latency_logging').value)
        self._stream_replies = bool(self.get_parameter('stream_replies').value)
        self.llm_config = resolve_config(self.model, self.base_url)
        self.model = self.llm_config.model_id
        # Depth 10 is the default queue size.
        self.create_subscription(String, '/text_in', self.on_text_in, 10)
        self.create_subscription(PersonEvent, '/person_events', self.on_person_event, 10)
        self._reply_pub = self.create_publisher(String, '/text_out', 10)
        self._stream_pub = None
        if self._stream_replies:
            self._stream_pub = self.create_publisher(String, REPLY_STREAM_TOPIC, 20)
        self.create_subscription(String, CANCEL_TOPIC, self.on_cancel, 10)
        self._turns = None
        self._turn_out_pub = None
        if self._latency_logging:
            self._turns = TurnMatcher()
            self.create_subscription(String, TURN_IN_TOPIC, self.on_turn_in, 10)
            self._turn_out_pub = self.create_publisher(String, TURN_OUT_TOPIC, 10)
        self._attention_pub = self.create_publisher(AttentionRequest, '/attention_request', 10)
        # The service response has to arrive while the worker is blocked in
        # call_async. A reentrant group lets that callback run on the executor.
        group = ReentrantCallbackGroup()
        self._bind = self.create_client(BindName, '/bind_name', callback_group=group)
        self._list_people = self.create_client(
            ListPeople, '/list_people', callback_group=group)
        self.create_subscription(TrackedPersonArray, '/people', self._on_people, 10)
        self.create_subscription(String, '/attention_status', self._on_attention_status, 10)
        self._lock = threading.Lock()
        # Newest /people tracks, copied out of the message. (stamp_ns, people).
        self._people_stamp_ns = None
        self._people: tuple = ()
        # The focus request this brain published, and whether its outcome was spoken.
        self._focus_name = None
        self._focus_announced = False
        # Unknown search this brain published. need_search ignores status
        # from the previous request until this one reports "searching unknown".
        self._unknown_active = False
        self._unknown_announced = False
        self._unknown_need_search = False
        # Track id from the latest accepted "tracking unknown <id>".
        self._unknown_track = None
        # remember_person is looking for this name. confirm_track is the
        # face we already asked about. rejected_tracks were a "no".
        self._pending_name = None
        self._confirm_track = None
        self._rejected_tracks: set[str] = set()
        self._pending = queue.Queue()
        self._history: list = []
        # Worker-only. Set for the text item currently in _dispatch.
        self._llm_marks = None
        self._turn_timing = None
        self._turn_cache = ''
        self._turn_lookup_text = ''
        # (reply_id, next seq) once a streamed reply has emitted sentences.
        self._stream_state = None
        # The reply the worker is generating, and a cancel that arrived early.
        self._cancel = threading.Event()
        self._inflight_turn = ''
        self._inflight_reply = ''
        self._pending_cancel: tuple[str, str] | None = None
        self.llm = DeskbotLlm(
            config=self.llm_config,
            instructions=self.system_prompt,
            tools=self._agent_tools(),
            deps=self,
        )
        if not self.llm.ready:
            self.get_logger().error(
                redact_secrets(self.llm.not_ready_reason)
                or missing_credentials_message(self.llm_config))
            self.get_logger().error(
                'Brain will stay up and reply that it cannot answer.')
        else:
            self.get_logger().info(f'brain using model {self.model}')
        self._worker = threading.Thread(target=self._worker_loop, name='llm', daemon=True)
        self._worker.start()

    def use_model(self, model) -> None:
        """Replace the live model. Unit tests pass TestModel or FunctionModel."""
        self.llm.use_model(model)

    def _agent_tools(self) -> list:
        tools = []
        for spec in TOOLS:
            function = spec['function']
            name = function['name']
            tools.append(Tool(
                getattr(self, f'_tool_{name}'),
                takes_ctx=False,
                name=name,
                description=function['description'],
            ))
        return tools

    def _tool_bind_name(self, track_id: str, name: str) -> dict:
        return self._run_tool('bind_name', {'track_id': track_id, 'name': name})

    def _tool_remember_person(self, name: str) -> dict:
        return self._run_tool('remember_person', {'name': name})

    def _tool_find_new_person(self) -> dict:
        return self._run_tool('find_new_person', {})

    def _tool_focus_on(self, name: str) -> dict:
        return self._run_tool('focus_on', {'name': name})

    def _tool_stop_focus(self) -> dict:
        return self._run_tool('stop_focus', {})

    def on_turn_in(self, msg: String) -> None:
        if self._turns is not None:
            self._turns.note_turn_in(msg.data)

    def on_cancel(self, msg: String) -> None:
        payload = decode_cancel(msg.data)
        if payload is None:
            return
        self.request_cancel(payload['turn_id'], payload['reply_id'])

    def request_cancel(self, turn_id: str = '', reply_id: str = '') -> bool:
        """Stop the in-flight reply when the ids match. True if it did."""
        turn_id = turn_id or ''
        reply_id = reply_id or ''
        if not turn_id and not reply_id:
            return False
        with self._lock:
            active_turn = self._inflight_turn
            active_reply = self._inflight_reply
            if not active_turn and not active_reply:
                self._pending_cancel = (turn_id, reply_id)
                return False
            if not self._cancel_matches(turn_id, reply_id, active_turn, active_reply):
                return False
        self._cancel.set()
        self.llm.cancel_active()
        self.get_logger().info(
            f'Cancelling reply {active_reply or "-"} turn {active_turn or turn_id or "-"}')
        return True

    @staticmethod
    def _cancel_matches(turn_id: str, reply_id: str, active_turn: str, active_reply: str) -> bool:
        if not active_turn and not active_reply:
            return False
        if reply_id and active_reply and reply_id != active_reply:
            return False
        if turn_id and active_turn and turn_id != active_turn:
            return False
        if reply_id and active_reply and reply_id == active_reply:
            return True
        if turn_id and active_turn and turn_id == active_turn:
            return True
        # The brain has not learned one of the ids yet, and nothing contradicted.
        return bool(turn_id or reply_id)

    def _arm_inflight(self, turn_id: str, reply_id: str) -> None:
        with self._lock:
            self._inflight_turn = turn_id or ''
            self._inflight_reply = reply_id or ''
            pending = self._pending_cancel
            self._pending_cancel = None
        if pending and self._cancel_matches(
                pending[0], pending[1], self._inflight_turn, self._inflight_reply):
            self._cancel.set()
            self.llm.cancel_active()

    def _refresh_inflight_turn(self) -> None:
        found = self._lookup_turn_id()
        if not found:
            return
        with self._lock:
            self._inflight_turn = found
            pending = self._pending_cancel
        if pending and self._cancel_matches(
                pending[0], pending[1], found, self._inflight_reply):
            self._cancel.set()
            self.llm.cancel_active()

    def _disarm_inflight(self) -> None:
        self._cancel.clear()
        with self._lock:
            self._inflight_turn = ''
            self._inflight_reply = ''
            self._pending_cancel = None

    def on_text_in(self, msg: String) -> None:
        text = msg.data
        self.get_logger().info(f'Received: {text}')
        self._pending.put(('text', text))

    def on_person_event(self, msg: PersonEvent) -> None:
        # Copy the fields now. The message object can be reused after this returns.
        line, calls_model = self._event_text(msg)
        if line is None:
            return
        self.get_logger().info(line)
        self._pending.put(('event', line, calls_model))

    def _event_text(self, msg: PersonEvent):
        track_id = msg.track_id
        name = msg.name.strip()
        if msg.type == PersonEvent.RECOGNIZED:
            return f'[event] {name} just came into view (track {track_id}).', True
        if msg.type == PersonEvent.UNKNOWN:
            return (
                f'[event] An unknown person just came into view (track {track_id}).',
                True,
            )
        if msg.type == PersonEvent.LEFT:
            who = name if name else 'The unknown person'
            return f'[event] {who} left (track {track_id}).', False
        return None, False

    def make_reply(self, text: str) -> str:
        # Called only from the worker. Speech and camera events both come through here
        # when they need a model reply.
        return self._speak(text)

    def _speak(self, text: str) -> str:
        marks = self._llm_marks
        if isinstance(marks, dict) and 'llm_start' not in marks:
            marks['llm_start'] = time.time()
        start_history = list(self._history)
        try:
            if self._stream_replies:
                content, self._history = self._speak_stream(text)
            else:
                self._arm_inflight(self._lookup_turn_id(), '')
                content, self._history = self.llm.complete_turn(text, self._history)
                if self._cancel.is_set():
                    # The blocking call cannot be cut off. Nothing was spoken.
                    content, self._history = history_after_cancel(start_history, text, [])
        except PartialReplyError:
            self._history = start_history
            raise
        except Exception:
            self._history = start_history
            raise
        return content

    def _speak_stream(self, text: str) -> tuple[str, list]:
        reply_id = new_turn_id()
        seq = {'n': 0}
        self._arm_inflight(self._lookup_turn_id(), reply_id)

        def on_sentence(sentence: str) -> None:
            if self._cancel.is_set():
                return
            self._refresh_inflight_turn()
            if self._cancel.is_set():
                return
            timing = None
            if seq['n'] == 0 and isinstance(self._llm_marks, dict):
                self._llm_marks['first_sentence'] = time.time()
                timing = self._timing_snapshot()
            self._publish_event(
                self._lookup_turn_id(), reply_id, seq['n'], 'sentence', sentence, timing)
            seq['n'] += 1
            self._stream_state = (reply_id, seq['n'])

        def on_text(_fragment: str) -> None:
            if self._cancel.is_set():
                return
            if isinstance(self._llm_marks, dict) and 'llm_first_token' not in self._llm_marks:
                self._llm_marks['llm_first_token'] = time.time()

        return self.llm.stream_turn(
            text, self._history, on_sentence, on_text, should_stop=self._cancel.is_set)

    def _lookup_turn_id(self) -> str:
        if self._turn_cache:
            return self._turn_cache
        if not self._turn_lookup_text or self._turns is None:
            return ''
        found = self._turns.take_for_text(self._turn_lookup_text)
        if found:
            self._turn_cache = found
        return self._turn_cache

    def _timing_snapshot(self) -> dict:
        snap = {}
        if isinstance(self._turn_timing, dict):
            snap.update(self._turn_timing)
        if isinstance(self._llm_marks, dict):
            snap.update(self._llm_marks)
        return snap

    def _publish_event(
        self,
        turn_id: str,
        reply_id: str,
        seq: int,
        kind: str,
        text: str,
        timing: dict | None,
    ) -> None:
        if self._stream_pub is None:
            return
        message = String()
        message.data = encode_reply_event(turn_id, reply_id, seq, kind, text, timing)
        self._stream_pub.publish(message)

    def _remember_only(self, text: str) -> None:
        self._history = self.llm.remember_user(text, self._history)

    def _trim_history(self) -> None:
        from deskbot_chat.llm import trim_history
        self._history = trim_history(self._history, MAX_TURNS)

    def _on_people(self, msg: TrackedPersonArray) -> None:
        # Keep the newest frame. An older stamp is a picture we already passed.
        stamp_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
        people = tuple(
            {
                'track_id': str(person.track_id),
                'person_id': str(person.person_id),
                'name': str(person.name),
            }
            for person in msg.people
        )
        with self._lock:
            if self._people_stamp_ns is not None and stamp_ns < self._people_stamp_ns:
                return
            self._people_stamp_ns = stamp_ns
            self._people = people

    def _on_attention_status(self, msg: String) -> None:
        # One outcome for the request this brain is still watching.
        # searching is not an outcome. A newer request replaces the watch,
        # so a late status for the previous request is ignored.
        text = msg.data.strip()
        with self._lock:
            reply = self._status_reply(text)
        if reply:
            self._publish(reply)

    def _status_reply(self, text: str):
        """Caller holds self._lock. Return a sentence, or None."""
        if text == 'searching unknown':
            if self._unknown_active and self._unknown_need_search:
                self._unknown_need_search = False
                self._unknown_track = None
            return None
        if text.startswith('tracking unknown '):
            if self._unknown_need_search:
                return None
            track = text[len('tracking unknown '):].strip()
            if not track:
                return None
            self._unknown_track = track
            return self._unknown_outcome(track, lost=False)
        if text == 'lost unknown':
            if self._unknown_need_search:
                return None
            self._unknown_track = None
            return self._unknown_outcome('', lost=True)
        self._unknown_track = None
        return self._focus_outcome(text)

    def _unknown_outcome(self, track: str, lost: bool):
        if lost:
            if self._pending_name and self._unknown_active:
                self._pending_name = None
                self._confirm_track = None
                self._rejected_tracks = set()
                self._unknown_active = False
                return "I couldn't find anyone new."
            if self._unknown_active and not self._unknown_announced:
                self._unknown_announced = True
                self._unknown_active = False
                return "I didn't find anyone new."
            return None
        if not self._unknown_active:
            return None
        if self._pending_name:
            if track in self._rejected_tracks or self._confirm_track == track:
                return None
            self._confirm_track = track
            return f'Is this {self._pending_name}?'
        if self._unknown_announced:
            return None
        self._unknown_announced = True
        return "I see someone I don't know. Who's this?"

    def _focus_outcome(self, text: str):
        name = self._focus_name
        if name is None or self._focus_announced:
            return None
        if text == f'tracking person {name}':
            self._focus_announced = True
            return f"There's {name}"
        if text == f'lost person {name}':
            self._focus_announced = True
            return f"I couldn't find {name}"
        return None

    def _run_tool(self, name: str, args: dict) -> dict:
        self.get_logger().info(f'tool {name} {args}')
        if name == 'bind_name':
            return self._bind_name(
                str(args.get('track_id', '')).strip(),
                str(args.get('name', '')).strip())
        if name == 'remember_person':
            return {'say': self.remember_person(str(args.get('name', '')))}
        if name == 'find_new_person':
            return {'say': self.find_new_person()}
        if name == 'focus_on':
            return {'say': self.focus_on(str(args.get('name', '')))}
        if name == 'stop_focus':
            return {'say': self.stop_focus()}
        return {'error': f'unknown tool {name}'}

    def _call(self, client, request):
        future = client.call_async(request)
        deadline = time.monotonic() + SERVICE_TIMEOUT
        while not future.done():
            if time.monotonic() > deadline:
                return None
            time.sleep(0.02)
        return future.result()

    def _bind_name(self, track_id: str, name: str) -> dict:
        if not self._bind.wait_for_service(timeout_sec=SERVICE_TIMEOUT):
            return {'error': 'bind_name service unavailable'}
        request = BindName.Request()
        request.track_id = track_id
        request.name = name
        result = self._call(self._bind, request)
        if result is None:
            return {'error': 'bind_name failed'}
        return {'success': bool(result.success), 'person_id': result.person_id}

    def _known_name(self, name: str):
        """Stored spelling for this name, or None. Raises TimeoutError if the service is down."""
        if not self._list_people.wait_for_service(timeout_sec=SERVICE_TIMEOUT):
            raise TimeoutError('list_people unavailable')
        result = self._call(self._list_people, ListPeople.Request())
        if result is None:
            raise TimeoutError('list_people failed')
        key = name.strip().lower()
        for stored in result.names:
            if str(stored).strip().lower() == key:
                return str(stored)
        return None

    def _unknown_faces(self) -> list:
        with self._lock:
            people = self._people
        return [
            person for person in people
            if not person['person_id'].strip() and not person['name'].strip()
        ]

    def _silence_unknown_locked(self) -> None:
        """Drop a pending name and ignore unknown status until a new search.

        Caller holds self._lock. Does not publish. A late "tracking unknown"
        or "lost unknown" from the request we just replaced is ignored.
        """
        self._pending_name = None
        self._confirm_track = None
        self._rejected_tracks = set()
        self._unknown_active = False
        self._unknown_announced = True
        self._unknown_need_search = True
        self._unknown_track = None

    def _arm_unknown_locked(self, pending_name) -> None:
        """Watch a new unknown request. Caller holds self._lock."""
        self._focus_name = None
        self._focus_announced = False
        self._unknown_active = True
        self._unknown_announced = False
        self._unknown_need_search = True
        self._unknown_track = None
        self._pending_name = pending_name
        self._confirm_track = None
        self._rejected_tracks = set()

    def _publish_unknown(self, skip_ids: str) -> None:
        request = AttentionRequest()
        request.kind = 'unknown'
        request.id = skip_ids
        request.source = 'brain'
        self._attention_pub.publish(request)

    def _bind_unfamiliar_track(self, track_id: str, name: str) -> str:
        """Bind one track, or ask when that name is already in memory."""
        try:
            stored = self._known_name(name)
        except TimeoutError:
            return "I can't check who I know right now."
        if stored is not None:
            return (
                f"I already know {stored}. Should I add this face to {stored}, "
                'or pick a different name?'
            )
        result = self._bind_name(track_id, name)
        if not result.get('success'):
            return "I couldn't save that name."
        return f"Got it, that's {name}"

    def remember_person(self, name: str) -> str:
        """Name an unfamiliar face, or look for one when the view has none.

        Attention's locked unknown track wins over the newest /people list.
        One unfamiliar face in that list is bound. More than one is a
        question. None starts an unknown search and stores the name.
        A name already in memory is not merged; the caller is asked.
        Calling this cancels a name left pending by an older search.
        """
        name = str(name or '').strip()
        if not name:
            return 'I need a name before I can remember someone.'
        with self._lock:
            track = None if self._unknown_need_search else self._unknown_track
            self._pending_name = None
            self._confirm_track = None
        if track:
            with self._lock:
                self._silence_unknown_locked()
            return self._bind_unfamiliar_track(track, name)
        unknown = self._unknown_faces()
        if len(unknown) > 1:
            with self._lock:
                self._silence_unknown_locked()
            return "There's more than one unfamiliar face in view. Which one do you mean?"
        if len(unknown) == 1:
            with self._lock:
                self._silence_unknown_locked()
            return self._bind_unfamiliar_track(unknown[0]['track_id'], name)
        with self._lock:
            self._arm_unknown_locked(name)
        self._publish_unknown('')
        return 'Let me find them.'

    def find_new_person(self) -> str:
        """Publish an unknown attention request and return without waiting.

        /attention_status later says whether a new face was found. A name
        left pending by remember_person is cleared.
        """
        with self._lock:
            self._arm_unknown_locked(None)
        self._publish_unknown('')
        return 'Looking for someone new.'

    def answer_pending(self, accepted: bool) -> str:
        """Answer "Is this <name>?" for a search remember_person started.

        Yes binds that track, still asking when the name is already known.
        No clears the question and keeps the search going, passing over
        the rejected track, until attention reports lost.
        """
        with self._lock:
            name = self._pending_name
            track = self._confirm_track
            if not name or not track:
                return ''
            if not accepted:
                self._rejected_tracks.add(track)
                self._confirm_track = None
                skip = ','.join(sorted(self._rejected_tracks))
                self._unknown_need_search = True
                self._unknown_track = None
                self._unknown_announced = False
            else:
                self._confirm_track = None
        if not accepted:
            self._publish_unknown(skip)
            return ''
        result = self._bind_unfamiliar_track(track, name)
        with self._lock:
            if result.startswith('Got it') or result.startswith('I already know'):
                self._pending_name = None
                self._confirm_track = None
                self._unknown_active = False
                self._unknown_announced = True
                self._unknown_need_search = True
                self._unknown_track = None
            else:
                self._confirm_track = track
        return result

    def _confirmation_answer(self, text: str):
        """True, False, or None when nobody is waiting on "Is this <name>?"."""
        with self._lock:
            if self._confirm_track is None or not self._pending_name:
                return None
        word = text.strip().lower()
        first = word.split(' ', 1)[0].strip('.,!?:;') if word else ''
        if first in ('yes', 'yeah', 'yep', 'yup', 'y'):
            return True
        if first in ('no', 'nope', 'nah', 'n'):
            return False
        return None

    def focus_on(self, name: str) -> str:
        """Publish a person attention request when memory already has the name.

        The reply returns as soon as the request is published. /attention_status
        is what later says whether they were found.
        """
        name = str(name or '').strip()
        if not name:
            return 'Tell me who to look for.'
        with self._lock:
            self._silence_unknown_locked()
            self._focus_name = None
            self._focus_announced = False
        try:
            stored = self._known_name(name)
        except TimeoutError:
            return "I can't check who I know right now."
        if stored is None:
            return f"I don't know anyone named {name}."
        request = AttentionRequest()
        request.kind = 'person'
        request.id = stored
        request.source = 'brain'
        with self._lock:
            self._focus_name = stored
            self._focus_announced = False
        self._attention_pub.publish(request)
        return f'Looking for {stored}'

    def stop_focus(self) -> str:
        with self._lock:
            self._silence_unknown_locked()
            self._focus_name = None
            self._focus_announced = False
        request = AttentionRequest()
        request.kind = 'none'
        request.source = 'brain'
        self._attention_pub.publish(request)
        return "Okay, I'll stop looking."

    def _worker_loop(self) -> None:
        while rclpy.ok():
            try:
                item = self._pending.get(timeout=0.2)
            except queue.Empty:
                continue
            # A direct _dispatch from a test may have left stream state behind.
            self._stream_state = None
            self._turn_cache = ''
            self._turn_lookup_text = ''
            self._turn_timing = None
            timing = None
            if self._latency_logging and item[0] == 'text':
                # The envelope is usually already queued. If it arrives while
                # the model runs, take_for_text is tried again before publish.
                self._turn_lookup_text = item[1]
                timing = {'brain_received': time.time()}
                self._turn_timing = timing
                self._llm_marks = {}
            try:
                reply = self._dispatch(item)
            except PartialReplyError as exc:
                # Sentences already published stay spoken. Do not repeat them
                # and do not replace them with UNREACHABLE.
                self.get_logger().error(
                    f'LLM stream failed after a partial reply: {redact_secrets(str(exc))}')
                reply = exc.spoken
            except Exception as exc:  # noqa: BLE001 — any failure becomes a spoken reply
                self.get_logger().error(f'LLM request failed: {redact_secrets(str(exc))}')
                reply = UNREACHABLE
            finally:
                stream_state = self._stream_state
                self._stream_state = None
                if timing is not None:
                    timing.update(self._llm_marks or {})
                    timing['llm_done'] = time.time()
                turn_id = self._lookup_turn_id() if timing is not None else ''
                self._llm_marks = None
                self._turn_timing = None
                self._turn_lookup_text = ''
            try:
                if reply:
                    self._publish(reply, turn_id, timing, stream_state=stream_state)
            finally:
                self._disarm_inflight()

    def _dispatch(self, item) -> str:
        kind = item[0]
        missing = self.llm.not_ready_reason or missing_credentials_message(self.llm_config)
        if kind == 'text':
            answer = self._confirmation_answer(item[1])
            if answer is not None:
                return self.answer_pending(answer)
            if not self.llm.ready:
                return missing
            return self.make_reply(item[1])
        line, calls_model = item[1], item[2]
        if not calls_model:
            self._remember_only(line)
            return ''
        if not self.llm.ready:
            self._remember_only(line)
            return missing
        return self._speak(line)

    def _publish(
        self,
        text: str,
        turn_id: str = '',
        timing: dict | None = None,
        stream_state=None,
    ) -> None:
        # Sentences already went out during the model call. The end message
        # carries the full reply. Any other spoken line is one sentence plus end.
        if self._stream_replies and self._stream_pub is not None:
            if stream_state is None:
                self._publish_whole_stream(turn_id, text, timing)
            else:
                reply_id, seq = stream_state
                self._publish_event(turn_id, reply_id, seq, 'end', text, timing)
        # Envelope first. /text_out stays the plain reply for terminal_node.
        if self._turn_out_pub is not None:
            envelope = String()
            envelope.data = encode_turn_out(turn_id or '', text, timing)
            self._turn_out_pub.publish(envelope)
        reply = String()
        reply.data = text
        self._reply_pub.publish(reply)

    def _publish_whole_stream(self, turn_id: str, text: str, timing: dict | None) -> None:
        sentences = split_sentences(text)
        if not sentences:
            return
        reply_id = new_turn_id()
        for index, sentence in enumerate(sentences):
            self._publish_event(
                turn_id,
                reply_id,
                index,
                'sentence',
                sentence,
                timing if index == 0 else None,
            )
        self._publish_event(turn_id, reply_id, len(sentences), 'end', text, timing)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = BrainNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        # spin() blocks and dispatches subscriptions. Ctrl+C stops it.
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
