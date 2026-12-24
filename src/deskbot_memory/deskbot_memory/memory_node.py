"""Track faces from /faces and remember people in SQLite.

This node uses system Python and system NumPy. It does not need the
InsightFace venv. The sim's ~/.deskbot/memory.json is a different file.

    source /opt/ros/jazzy/setup.bash
    source ~/projects/ros2_ws/install/setup.bash
    ros2 run deskbot_memory memory_node
"""

import sqlite3
import time
import uuid
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Header
from deskbot_interfaces.msg import FaceArray, PersonEvent, TrackedPerson, TrackedPersonArray
from deskbot_interfaces.srv import BindName, ListPeople

TENTATIVE = 'TENTATIVE'
KNOWN = 'KNOWN'
UNKNOWN = 'UNKNOWN'
AWAITING_NAME = 'AWAITING_NAME'
LOST = 'LOST'

# Box overlap has to be real, not a one-pixel touch, before it beats embeddings.
MIN_IOU = 0.1
# A face can jump boxes. This cosine is the fallback link to an active track.
TRACK_SIMILARITY = 0.4
# How long a LOST track can still accept bind_name.
LOST_KEEP_S = 60.0
# Learn a new angle only while the match is real but not already a strong one.
LEARN_BELOW = 0.65
EMBEDDING_DIM = 512
MAX_EMBEDDINGS = 30
TOP_EMBEDDINGS = 5


def _normalize(vector) -> np.ndarray:
    values = np.asarray(vector, dtype=np.float32).reshape(-1)
    if values.shape[0] != EMBEDDING_DIM:
        raise ValueError(f'expected {EMBEDDING_DIM} floats, got {values.shape[0]}')
    norm = float(np.linalg.norm(values))
    if norm > 0.0:
        values = values / norm
    return values


def _iou(box_a, box_b) -> float:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax + aw, bx + bw)
    iy2 = min(ay + ah, by + bh)
    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = aw * ah + bw * bh - intersection
    if union <= 0:
        return 0.0
    return intersection / union


class Track:
    def __init__(self, track_id: str, now: float) -> None:
        self.id = track_id
        self.state = TENTATIVE
        self.frames = 0
        self.mean = None
        self.count = 0
        self.top = []
        self.box = None
        self.last_seen = now
        self.lost_at = 0.0
        self.person_id = ''
        self.name = ''
        self.best_person_id = ''
        self.best_name = ''
        self.best_score = 0.0
        self.learned = False


class MemoryNode(Node):
    def __init__(self, **kwargs) -> None:
        super().__init__('memory_node', **kwargs)
        self.declare_parameter('match_threshold', 0.5)
        self.declare_parameter('unknown_threshold', 0.35)
        self.declare_parameter('confirm_frames', 5)
        self.declare_parameter('max_undecided_frames', 15)
        self.declare_parameter('lost_timeout_s', 3.0)
        self.declare_parameter('greet_cooldown_s', 600.0)
        self.declare_parameter('db_path', '~/.deskbot/people.db')

        self._match_threshold = self._float_param('match_threshold')
        self._unknown_threshold = self._float_param('unknown_threshold')
        self._confirm_frames = self._int_param('confirm_frames')
        self._max_undecided_frames = self._int_param('max_undecided_frames')
        self._lost_timeout_s = self._float_param('lost_timeout_s')
        self._greet_cooldown_s = self._float_param('greet_cooldown_s')
        db_path = self.get_parameter('db_path').get_parameter_value().string_value
        self._db_path = Path(db_path).expanduser()

        self._tracks = {}
        self._next_id = 1
        self._header = Header()
        self._greeted_at = {}
        self._people = {}
        self._emb_ids = []
        self._emb_person = []
        self._emb_created = []
        self._matrix = np.zeros((0, EMBEDDING_DIM), dtype=np.float32)

        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        # Callbacks run on the executor thread, which is not always the thread
        # that opened the file. The node's callbacks share one group, so they
        # do not use the connection concurrently.
        self._db = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._db.execute(
            'CREATE TABLE IF NOT EXISTS people ('
            'id TEXT PRIMARY KEY, name TEXT NOT NULL, '
            'created_at REAL NOT NULL, last_seen REAL)')
        self._db.execute(
            'CREATE TABLE IF NOT EXISTS embeddings ('
            'id TEXT PRIMARY KEY, person_id TEXT NOT NULL, '
            'vector BLOB NOT NULL, created_at REAL NOT NULL)')
        self._db.commit()
        self._load()
        self.get_logger().info(
            f'people db {self._db_path} ({len(self._people)} people, '
            f'{len(self._emb_ids)} embeddings)')

        self._events = self.create_publisher(PersonEvent, '/person_events', 10)
        # Same header stamp as the /faces message that produced the tracks.
        self._people_pub = self.create_publisher(TrackedPersonArray, '/people', 10)
        # /faces is the reliable FaceArray from face_node. Depth 10 is the default.
        self.create_subscription(FaceArray, '/faces', self._on_faces, 10)
        self.create_service(BindName, '/bind_name', self._on_bind)
        # Names and ids only. The brain uses this before focus_on and before
        # it would merge a new face into someone it already knows.
        self.create_service(ListPeople, '/list_people', self._on_list_people)
        # Empty frames still arrive while someone is gone. This timer covers a gap
        # where no messages show up at all, so LOST does not wait on the next face.
        self.create_timer(0.2, self._age_tracks)

    def _float_param(self, name: str) -> float:
        return self.get_parameter(name).get_parameter_value().double_value

    def _int_param(self, name: str) -> int:
        return self.get_parameter(name).get_parameter_value().integer_value

    def _load(self) -> None:
        for person_id, name, created_at, last_seen in self._db.execute(
                'SELECT id, name, created_at, last_seen FROM people'):
            self._people[person_id] = {
                'name': name,
                'created_at': created_at,
                'last_seen': last_seen,
            }
        vectors = []
        for emb_id, person_id, blob, created_at in self._db.execute(
                'SELECT id, person_id, vector, created_at FROM embeddings ORDER BY created_at'):
            values = np.frombuffer(bytes(blob), dtype=np.float32).copy()
            if values.shape[0] != EMBEDDING_DIM or person_id not in self._people:
                self.get_logger().error(f'skipping embedding {emb_id}')
                continue
            self._emb_ids.append(emb_id)
            self._emb_person.append(person_id)
            self._emb_created.append(created_at)
            vectors.append(_normalize(values))
        if vectors:
            self._matrix = np.stack(vectors).astype(np.float32)

    def _on_faces(self, msg: FaceArray) -> None:
        self._header = Header()
        self._header.stamp = msg.header.stamp
        self._header.frame_id = msg.header.frame_id
        faces = []
        for face in msg.faces:
            try:
                embedding = _normalize(face.embedding)
            except ValueError as exc:
                self.get_logger().warning(f'skipping a face: {exc}')
                continue
            faces.append({
                'box': (int(face.x), int(face.y), int(face.width), int(face.height)),
                'score': float(face.score),
                'embedding': embedding,
            })
        observed = self._match_faces(faces)
        self._age_tracks()
        self._publish_people(observed, msg.header)

    def _active_tracks(self):
        return [track for track in self._tracks.values() if track.state != LOST]

    def _match_faces(self, faces):
        active = self._active_tracks()
        matched = {}
        used_tracks = set()
        box_pairs = []
        for face_index, face in enumerate(faces):
            for track in active:
                if track.box is None:
                    continue
                box_pairs.append((_iou(face['box'], track.box), face_index, track.id))
        box_pairs.sort(reverse=True)
        for overlap, face_index, track_id in box_pairs:
            if overlap < MIN_IOU:
                break
            if face_index in matched or track_id in used_tracks:
                continue
            matched[face_index] = track_id
            used_tracks.add(track_id)
        for face_index, face in enumerate(faces):
            if face_index in matched:
                continue
            best_id = ''
            best_score = TRACK_SIMILARITY
            for track in active:
                if track.id in used_tracks or track.mean is None:
                    continue
                score = float(face['embedding'] @ track.mean)
                if score > best_score:
                    best_score = score
                    best_id = track.id
            if best_id:
                matched[face_index] = best_id
                used_tracks.add(best_id)
        now = time.monotonic()
        observed = []
        for face_index, face in enumerate(faces):
            track_id = matched.get(face_index)
            if track_id is None:
                track = self._new_track(now)
            else:
                track = self._tracks[track_id]
            self._observe(track, face, now)
            observed.append(track)
        return observed

    def _new_track(self, now: float) -> Track:
        track = Track(f't{self._next_id}', now)
        self._next_id += 1
        self._tracks[track.id] = track
        self._log_state(track, '', 0.0)
        return track

    def _observe(self, track: Track, face, now: float) -> None:
        track.last_seen = now
        track.box = face['box']
        track.frames += 1
        self._update_embedding(track, face['embedding'], face['score'])
        if track.state == TENTATIVE:
            # Gallery match for /people. The KNOWN transition still waits
            # for confirm_frames inside _consider_identity.
            self._remember_best_match(track)
            self._consider_identity(track)
        elif track.state == KNOWN:
            self._maybe_learn(track)

    def _update_embedding(self, track: Track, embedding, det_score: float) -> None:
        if track.count == 0:
            track.mean = embedding.copy()
            track.count = 1
        else:
            weight = track.count / (track.count + 1)
            track.mean = track.mean * weight + embedding * (1.0 - weight)
            track.count += 1
            track.mean = _normalize(track.mean)
        track.top.append((det_score, embedding.copy()))
        track.top.sort(key=lambda item: item[0], reverse=True)
        del track.top[TOP_EMBEDDINGS:]

    def _remember_best_match(self, track: Track) -> None:
        """Store the gallery match. This does not change track state."""
        if track.mean is None:
            return
        person_id, name, score = self._best_person(track.mean)
        track.best_person_id = person_id
        track.best_name = name
        track.best_score = score

    def _consider_identity(self, track: Track) -> None:
        if track.frames < self._confirm_frames:
            return
        # _observe already stored this frame's match.
        person_id = track.best_person_id
        name = track.best_name
        score = track.best_score
        if score >= self._match_threshold and person_id:
            self._become_known(track, person_id, name, score)
            return
        if score <= self._unknown_threshold or not person_id:
            self._become_unknown(track, name, score)
            return
        if track.frames >= self._max_undecided_frames:
            self._become_unknown(track, name, score)
            return
        self.get_logger().info(
            f'track {track.id} still {TENTATIVE} best={name or "-"} score={score:.3f}')

    def _best_person(self, embedding):
        if self._matrix.shape[0] == 0:
            return '', '', 0.0
        scores = self._matrix @ embedding
        best = {}
        for index, score in enumerate(scores):
            person_id = self._emb_person[index]
            value = float(score)
            if person_id not in best or value > best[person_id]:
                best[person_id] = value
        person_id = max(best, key=best.get)
        return person_id, self._people[person_id]['name'], best[person_id]

    def _person_score(self, embedding, person_id: str) -> float:
        if not person_id:
            return 0.0
        scores = [
            float(self._matrix[index] @ embedding)
            for index, owner in enumerate(self._emb_person)
            if owner == person_id
        ]
        if not scores:
            return 0.0
        return max(scores)

    def _become_known(self, track: Track, person_id: str, name: str, score: float) -> None:
        track.person_id = person_id
        track.name = name
        self._set_state(track, KNOWN, name, score)
        self._touch_last_seen(person_id)
        greeted = self._greeted_at.get(person_id, 0.0)
        if time.monotonic() - greeted < self._greet_cooldown_s:
            self.get_logger().info(
                f'track {track.id} {KNOWN} no greet best={name} score={score:.3f}')
            return
        self._greeted_at[person_id] = time.monotonic()
        self._publish(PersonEvent.RECOGNIZED, track, score)

    def _become_unknown(self, track: Track, name: str, score: float) -> None:
        track.person_id = ''
        track.name = ''
        self._set_state(track, UNKNOWN, name, score)
        self._publish(PersonEvent.UNKNOWN, track, score)
        self._set_state(track, AWAITING_NAME, name, score)

    def _maybe_learn(self, track: Track) -> None:
        if track.learned or track.mean is None:
            return
        score = self._person_score(track.mean, track.person_id)
        track.best_score = score
        track.best_name = track.name
        if self._match_threshold <= score < LEARN_BELOW:
            self._store_vectors(track.person_id, [track.mean])
            track.learned = True
            self.get_logger().info(
                f'track {track.id} learned an angle of {track.name} score={score:.3f}')

    def _age_tracks(self) -> None:
        now = time.monotonic()
        drop = []
        for track in list(self._tracks.values()):
            if track.state == LOST:
                if now - track.lost_at >= LOST_KEEP_S:
                    drop.append(track.id)
                continue
            if now - track.last_seen < self._lost_timeout_s:
                continue
            if track.state in (KNOWN, AWAITING_NAME):
                self._set_state(track, LOST, track.best_name, track.best_score)
                track.lost_at = now
                self._publish(PersonEvent.LEFT, track, track.best_score)
                continue
            drop.append(track.id)
        for track_id in drop:
            del self._tracks[track_id]

    def _set_state(self, track: Track, state: str, name: str, score: float) -> None:
        previous = track.state
        track.state = state
        shown = name or '-'
        self.get_logger().info(
            f'track {track.id} {previous} -> {state} best={shown} score={score:.3f}')

    def _log_state(self, track: Track, name: str, score: float) -> None:
        shown = name or '-'
        self.get_logger().info(
            f'track {track.id} -> {track.state} best={shown} score={score:.3f}')

    def _publish_people(self, tracks, header) -> None:
        # Header is the /faces header, unchanged, so a downstream stamp check
        # sees the same frame the boxes came from.
        msg = TrackedPersonArray()
        msg.header.stamp = header.stamp
        msg.header.frame_id = header.frame_id
        for track in tracks:
            if track.state == LOST or track.box is None:
                continue
            person = TrackedPerson()
            person.track_id = track.id
            # State, events, and greetings still use track.name. A strong
            # TENTATIVE match is provisional on /people only.
            if (
                track.state == TENTATIVE
                and track.best_score >= self._match_threshold
                and track.best_person_id
            ):
                person.person_id = track.best_person_id
                person.name = track.best_name or ''
            else:
                person.person_id = '' if track.state == TENTATIVE else (track.person_id or '')
                person.name = '' if track.state == TENTATIVE else (track.name or '')
            person.state = track.state
            person.score = float(track.best_score)
            person.x, person.y, person.width, person.height = track.box
            msg.people.append(person)
        self._people_pub.publish(msg)

    def _publish(self, event_type: int, track: Track, confidence: float) -> None:
        event = PersonEvent()
        event.header = self._header
        event.type = event_type
        event.track_id = track.id
        if event_type == PersonEvent.UNKNOWN:
            event.person_id = ''
            event.name = ''
        else:
            event.person_id = track.person_id
            event.name = track.name
        event.confidence = float(confidence)
        event.pan = 0.0
        event.tilt = 0.0
        self._events.publish(event)

    def _on_list_people(self, request, response):
        # Read-only. Insertion order is the order people were enrolled.
        for person_id, person in self._people.items():
            response.person_ids.append(person_id)
            response.names.append(person['name'])
        return response

    def _on_bind(self, request, response):
        response.success = False
        response.person_id = ''
        name = request.name.strip()
        track = self._live_track(request.track_id.strip())
        if track is None or track.mean is None or not name:
            self.get_logger().error(
                f'bind_name failed for track={request.track_id!r} name={request.name!r}')
            return response
        person_id = self._find_person(name)
        if person_id is None:
            person_id = str(uuid.uuid4())
            created = time.time()
            self._db.execute(
                'INSERT INTO people (id, name, created_at, last_seen) VALUES (?, ?, ?, ?)',
                (person_id, name, created, created))
            self._people[person_id] = {
                'name': name,
                'created_at': created,
                'last_seen': created,
            }
        else:
            name = self._people[person_id]['name']
        vectors = [track.mean] + [item[1] for item in track.top]
        self._store_vectors(person_id, vectors)
        self._touch_last_seen(person_id)
        track.person_id = person_id
        track.name = name
        track.best_name = name
        track.best_person_id = person_id
        track.learned = True
        # The gallery now includes this face. Replace the 0 score from before enrollment.
        track.best_score = self._best_person(track.mean)[2]
        track.last_seen = time.monotonic()
        if track.state != KNOWN:
            self._set_state(track, KNOWN, name, track.best_score)
        else:
            track.state = KNOWN
        self._greeted_at[person_id] = time.monotonic()
        response.success = True
        response.person_id = person_id
        self.get_logger().info(
            f'bind_name {track.id} -> {name} ({person_id}) score={track.best_score:.3f}')
        return response

    def _live_track(self, track_id: str):
        track = self._tracks.get(track_id)
        if track is None:
            return None
        if track.state == LOST and time.monotonic() - track.lost_at > LOST_KEEP_S:
            return None
        return track

    def _find_person(self, name: str):
        key = name.strip().lower()
        for person_id, person in self._people.items():
            if person['name'].strip().lower() == key:
                return person_id
        return None

    def _store_vectors(self, person_id: str, vectors) -> None:
        created = time.time()
        for offset, vector in enumerate(vectors):
            emb_id = str(uuid.uuid4())
            stamp = created + offset * 0.001
            blob = np.asarray(_normalize(vector), dtype=np.float32).tobytes()
            self._db.execute(
                'INSERT INTO embeddings (id, person_id, vector, created_at) '
                'VALUES (?, ?, ?, ?)',
                (emb_id, person_id, blob, stamp))
        self._trim_embeddings(person_id)
        self._db.commit()
        self._reload_embeddings()

    def _trim_embeddings(self, person_id: str) -> None:
        rows = list(self._db.execute(
            'SELECT id FROM embeddings WHERE person_id=? ORDER BY created_at',
            (person_id,)))
        extra = len(rows) - MAX_EMBEDDINGS
        if extra <= 0:
            return
        for (emb_id,) in rows[:extra]:
            self._db.execute('DELETE FROM embeddings WHERE id=?', (emb_id,))

    def _reload_embeddings(self) -> None:
        self._emb_ids = []
        self._emb_person = []
        self._emb_created = []
        vectors = []
        for emb_id, person_id, blob, created_at in self._db.execute(
                'SELECT id, person_id, vector, created_at FROM embeddings ORDER BY created_at'):
            self._emb_ids.append(emb_id)
            self._emb_person.append(person_id)
            self._emb_created.append(created_at)
            vectors.append(_normalize(np.frombuffer(bytes(blob), dtype=np.float32).copy()))
        if vectors:
            self._matrix = np.stack(vectors).astype(np.float32)
        else:
            self._matrix = np.zeros((0, EMBEDDING_DIM), dtype=np.float32)

    def _touch_last_seen(self, person_id: str) -> None:
        seen = time.time()
        self._people[person_id]['last_seen'] = seen
        self._db.execute('UPDATE people SET last_seen=? WHERE id=?', (seen, person_id))
        self._db.commit()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MemoryNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
