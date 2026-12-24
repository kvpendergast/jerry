"""Chat brain. Calls Grok through the same xAI endpoint as deskbot_sim.

The sim brain posts JSON to https://api.x.ai/v1/chat/completions with urllib
and the XAI_API_KEY already in the process environment. This node does that
too. The shell loads the key from ~/.bashrc. This file does not read .env
and never logs the key. The ROS parameter `model` defaults to grok-4.3.

Text from /text_in and camera events from /person_events share one worker
queue, so they stay in order. The HTTP call and the memory service calls
run on that worker. Subscriptions only enqueue, the way a Node handler
hands work off so the event loop stays free.

remember_person, find_new_person, focus_on, and stop_focus are tools on
that same path. focus_on, find_new_person, and a remember_person search
publish /attention_request and return. The outcome is read later from
/attention_status and spoken once for that request.
"""

import json
import os
import queue
import threading
import time
import urllib.error
import urllib.request

import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from deskbot_interfaces.msg import AttentionRequest, PersonEvent, TrackedPersonArray
from deskbot_interfaces.srv import BindName, ListPeople
from std_msgs.msg import String

API_URL = 'https://api.x.ai/v1/chat/completions'
HTTP_TIMEOUT = 30
SERVICE_TIMEOUT = 2.0
MAX_TOOL_ROUNDS = 5
# One turn starts at a user message (speech or a camera event) and includes
# the assistant reply plus any tool call and its result. Keep the latest 20.
MAX_TURNS = 20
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
MISSING_KEY = "Brain is running but XAI_API_KEY is not set, so I can't answer."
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
        # grok-4.3: same default as deskbot_sim's brain.
        self.declare_parameter('model', 'grok-4.3')
        self.declare_parameter('system_prompt', DEFAULT_SYSTEM_PROMPT)
        self.model = self.get_parameter('model').get_parameter_value().string_value
        self.system_prompt = (
            self.get_parameter('system_prompt').get_parameter_value().string_value)
        # The key is whatever the shell already exported. Do not log it.
        self.api_key = os.environ.get('XAI_API_KEY', '').strip()
        # Depth 10 is the default queue size.
        self.create_subscription(String, '/text_in', self.on_text_in, 10)
        self.create_subscription(PersonEvent, '/person_events', self.on_person_event, 10)
        self._reply_pub = self.create_publisher(String, '/text_out', 10)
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
        self._history: list[dict] = []
        if not self.api_key:
            self.get_logger().error(
                'XAI_API_KEY is not set. Brain will stay up and reply that it cannot answer.')
        else:
            self.get_logger().info(f'brain using Grok model {self.model}')
        self._worker = threading.Thread(target=self._worker_loop, name='grok', daemon=True)
        self._worker.start()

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
        start = len(self._history)
        self._history.append({'role': 'user', 'content': text})
        try:
            content = self._complete_turn()
        except Exception:
            del self._history[start:]
            raise
        self._trim_history()
        return content

    def _remember_only(self, text: str) -> None:
        self._history.append({'role': 'user', 'content': text})
        self._trim_history()

    def _complete_turn(self) -> str:
        # messages shares the history dicts, then grows with this turn's tool calls.
        messages = [{'role': 'system', 'content': self.system_prompt}, *self._history]
        for _ in range(MAX_TOOL_ROUNDS):
            message = self._complete(messages)
            tool_calls = message.get('tool_calls') or []
            content = (message.get('content') or '').strip()
            if not tool_calls:
                if content:
                    self._history.append({'role': 'assistant', 'content': content})
                return content
            assistant = {
                'role': 'assistant',
                'content': message.get('content') or '',
                'tool_calls': tool_calls,
            }
            self._history.append(assistant)
            messages.append(assistant)
            said = []
            for call in tool_calls:
                name = call.get('function', {}).get('name', '')
                raw_args = call.get('function', {}).get('arguments') or '{}'
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except json.JSONDecodeError:
                    args = {}
                result = self._run_tool(name, args if isinstance(args, dict) else {})
                if isinstance(result, dict) and result.get('say'):
                    said.append(str(result['say']))
                tool_msg = {
                    'role': 'tool',
                    'tool_call_id': call.get('id', name),
                    'content': json.dumps(result),
                }
                self._history.append(tool_msg)
                messages.append(tool_msg)
            if said:
                # These tools already chose the sentence. Don't wait on another
                # model round, and don't wait on the search to finish.
                content = said[-1]
                self._history.append({'role': 'assistant', 'content': content})
                return content
        limit = 'I hit the tool-call limit before I could finish.'
        self._history.append({'role': 'assistant', 'content': limit})
        return limit

    def _complete(self, messages: list) -> dict:
        body = json.dumps({
            'model': self.model,
            'messages': messages,
            'tools': TOOLS,
            'temperature': 0.2,
        }).encode('utf-8')
        request = urllib.request.Request(
            API_URL,
            data=body,
            headers={
                'Authorization': f'Bearer {self.api_key}',
                'Content-Type': 'application/json',
            },
            method='POST',
        )
        try:
            with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT) as response:
                payload = json.loads(response.read().decode('utf-8'))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode('utf-8', errors='replace')[:300]
            raise RuntimeError(f'Grok HTTP {exc.code}: {detail}') from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f'Grok request failed: {exc.reason}') from exc
        choices = payload.get('choices') or []
        if not choices:
            raise RuntimeError(f'Grok returned no choices: {payload}')
        return choices[0].get('message') or {}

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

    def _trim_history(self) -> None:
        turns = []
        current = []
        for message in self._history:
            if message.get('role') == 'user' and current:
                turns.append(current)
                current = [message]
            else:
                current.append(message)
        if current:
            turns.append(current)
        if len(turns) > MAX_TURNS:
            turns = turns[-MAX_TURNS:]
        self._history = [message for turn in turns for message in turn]

    def _worker_loop(self) -> None:
        while rclpy.ok():
            try:
                item = self._pending.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                reply = self._dispatch(item)
            except Exception as exc:  # noqa: BLE001 — any failure becomes a spoken reply
                self.get_logger().error(f'Grok request failed: {exc}')
                reply = UNREACHABLE
            if reply:
                self._publish(reply)

    def _dispatch(self, item) -> str:
        kind = item[0]
        if kind == 'text':
            answer = self._confirmation_answer(item[1])
            if answer is not None:
                return self.answer_pending(answer)
            if not self.api_key:
                return MISSING_KEY
            return self.make_reply(item[1])
        line, calls_model = item[1], item[2]
        if not calls_model:
            self._remember_only(line)
            return ''
        if not self.api_key:
            self._remember_only(line)
            return MISSING_KEY
        return self._speak(line)

    def _publish(self, text: str) -> None:
        reply = String()
        reply.data = text
        self._reply_pub.publish(reply)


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
