"""Tasks between swarms over HTTP (plan F3), gateway to gateway, never through
the plane. Standard library only.

The lifecycle: ``submit`` → task id, ``status``, ``updates``, ``result``,
``cancel``. Every message either way is an envelope signed by the sending
swarm's gateway key, so a response that does not verify under the key our
spec declares for the peer is refused, an update included. Run it over HTTPS;
the signatures, not the channel, say who spoke.

``cancel`` fences the task on our side first, so nothing the peer sends later
for it is taken, and only then tells the peer, best effort: it works even if
the peer never answers. A peer that has given a part of the task on cancels
that part too, and so on down.

A task is held only while its sender says so (``renew``, Ch.4 §4c): past its
lease nothing is sent on for it, until the sender is heard again.
"""
from __future__ import annotations

import http.client
import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from axor_core.contracts.assignment import Assignment
from axor_core.contracts.taint import TaintSource
from axor_core.federation import ladder as ld
from axor_core.federation.swarm_gateway import InboundTask, SwarmGateway
from axor_core.node.messaging import MessageEnvelope
from axor_core.policy.gates import GateDecision
from axor_core.taint.causal_root import CausalRoot

MAX_BODY = 1 << 20
MAX_PATH = 32


class PeerRefused(Exception):
    """The peer, or our gateway, refused a message."""


def envelope_to_dict(env: MessageEnvelope) -> dict:
    # one that does not know the route leaves it unread, and it narrows only
    route = {"route": {"path": list(env.path), "hops": env.hops, "lease_s": env.lease_s,
                       "signature": env.route_signature.hex()}} if env.path else {}
    return {**route, "msg_id": env.msg_id, "from": env.from_node, "to": env.to_node,
            "edge_kind": env.edge_kind, "value": env.value,
            "root": {"sources": sorted(s.value for s in env.root.sources),
                     "sensitive": env.root.sensitive},
            "assignment": env.assignment.as_dict() if env.assignment else None,
            "message_class": env.message_class,
            "signature": env.signature.hex(), "algorithm": env.algorithm}


def envelope_from_dict(d: Any) -> MessageEnvelope:
    """The envelope a peer sent; ValueError for anything malformed."""
    try:
        a, route = d["assignment"], d.get("route")
        if route is not None:
            path = route["path"]
            if not isinstance(path, list) or not 0 < len(path) <= MAX_PATH:
                raise ValueError("bad path")
            route = {"path": tuple(str(p) for p in path), "hops": int(route["hops"]),
                     "lease_s": int(route["lease_s"]),
                     "route_signature": bytes.fromhex(str(route["signature"]))}
        return MessageEnvelope(
            msg_id=str(d["msg_id"]), from_node=str(d["from"]), to_node=str(d["to"]),
            edge_kind=str(d["edge_kind"]), value=d["value"],
            root=CausalRoot(sources=frozenset(TaintSource(s) for s in d["root"]["sources"]),
                            sensitive=bool(d["root"]["sensitive"])),
            assignment=None if a is None else Assignment.from_dict(a),
            message_class=str(d.get("message_class", "default")),
            signature=bytes.fromhex(str(d["signature"])), algorithm=str(d["algorithm"]),
            **(route or {}))
    except (TypeError, KeyError, ValueError, OverflowError) as e:
        raise ValueError(f"malformed envelope: {e}") from e


@dataclass
class _Task:
    inbound: InboundTask
    status: str = "running"
    updates: list[dict] = field(default_factory=list)
    result: dict | None = None
    envelope: dict = field(default_factory=dict)     # as the peer signed it


class PeerTaskServer:
    """Our gateway's HTTP side: takes peers' tasks and answers about them.
    ``on_task`` hands a taken task to its lane; the lane reports back through
    :meth:`update` and :meth:`finish`. ``on_lease(task, until)`` is told how
    long the task's sender stands behind it (None: it gave no lease), when the
    task is taken and at each renewal, on the server's own thread."""

    def __init__(self, gateway: SwarmGateway, on_task: Callable[[InboundTask], None], *,
                 host: str = "127.0.0.1", port: int = 0,
                 clock: Callable[[], float] = time.time,
                 card: Mapping | Callable[[], Mapping] | None = None,
                 on_lease: Callable[[InboundTask, float | None], None] | None = None) -> None:
        self._on_lease = on_lease
        self._gw, self._on_task, self._clock = gateway, on_task, clock
        # our signed card, served to peers at GET /card (a callable: signed afresh)
        self._card = card
        self._tasks: dict[tuple[str, str], _Task] = {}
        self._lock = threading.Lock()
        self._http = ThreadingHTTPServer((host, port), self._handler())
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        host, port = self._http.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> None:
        self._thread = threading.Thread(target=self._http.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._http.shutdown()
        self._http.server_close()

    def cancelled(self, task: InboundTask) -> bool:
        with self._lock:
            return self._tasks[(task.peer, task.origin.task_id)].status == "cancelled"

    def envelope(self, task: InboundTask) -> dict:
        """The peer's signed envelope the task came in, to keep across a restart."""
        with self._lock:
            return self._tasks[(task.peer, task.origin.task_id)].envelope

    def resume(self, envelope: Mapping) -> InboundTask | GateDecision:
        """A task taken before a restart, from its kept envelope: checked as
        when it came, and answered about again. Not handed to a lane: it was."""
        env = envelope_from_dict(envelope)
        with self._lock:
            got = self._gw.inbound(env, now=self._clock())
            if not isinstance(got, GateDecision):
                self._tasks[(got.peer, got.origin.task_id)] = _Task(got, envelope=dict(envelope))
        if not isinstance(got, GateDecision):
            self._leased(got)
        return got

    def _leased(self, task: InboundTask) -> None:
        if self._on_lease is not None:
            self._on_lease(task, self._gw.lease_until(task))

    def update(self, task: InboundTask, value: object, root: CausalRoot) -> None:
        env = self._signed(task, {"kind": "update", "body": value}, root)
        with self._lock:
            self._tasks[(task.peer, task.origin.task_id)].updates.append(env)

    def finish(self, task: InboundTask, value: object, root: CausalRoot) -> None:
        env = self._signed(task, {"kind": "result", "body": value}, root)
        with self._lock:
            t = self._tasks[(task.peer, task.origin.task_id)]
            if t.status == "running":
                t.status, t.result = "done", env

    def _signed(self, task: InboundTask, value: object, root: CausalRoot) -> dict:
        env = self._gw.reply(task, value, root)
        if isinstance(env, GateDecision):
            raise PeerRefused(env.reason)
        return envelope_to_dict(env)

    # ── HTTP ──────────────────────────────────────────────────────────────────

    def _route(self, method: str, path: str, body: Any) -> tuple[int, Any]:
        if method == "POST" and path == "/tasks":
            try:
                env = envelope_from_dict(body)
            except ValueError as e:
                return 400, {"refused": str(e)}
            with self._lock:   # one at a time: a replayed envelope is taken once
                got = self._gw.inbound(env, now=self._clock())
                if isinstance(got, GateDecision):
                    return 403, {"refused": got.reason}
                before = self._tasks.get((got.peer, got.origin.task_id))
                self._tasks[(got.peer, got.origin.task_id)] = _Task(got, envelope=body)
            if before is not None:      # a new attempt: what the last one gave on ends
                self._gw.cancel(before.inbound)
            self._on_task(got)
            self._leased(got)
            return 200, self._signed(got, {"kind": "accepted"}, CausalRoot.constant())
        if method == "GET" and path == "/card" and self._card is not None:
            return 200, self._card() if callable(self._card) else self._card
        if method == "POST" and path == "/card":
            why = self._gw.greet(body, now=self._clock())
            return (200, {"open": True}) if why is None else (403, {"refused": why})
        parts = path.strip("/").split("/")
        if len(parts) != 4 or parts[0] != "tasks":
            return 404, {"refused": "no such route"}
        _, peer, task_id, verb = parts
        with self._lock:
            task = self._tasks.get((peer, task_id))
        if task is None:
            return 404, {"refused": "no such task"}
        if method == "POST" and verb == "cancel":
            with self._lock:
                if task.status == "running":
                    task.status = "cancelled"
            self._gw.cancel(task.inbound)
            return 200, self._signed(task.inbound, {"kind": "cancelled"}, CausalRoot.constant())
        if method == "POST" and verb == "renew":
            try:
                env = envelope_from_dict(body)
            except ValueError as e:
                return 400, {"refused": str(e)}
            with self._lock:
                why = "the task is not running" if task.status == "cancelled" else \
                    self._gw.renewed(task.inbound, env, now=self._clock())
            if why is not None:
                return 403, {"refused": why}
            self._leased(task.inbound)
            return 200, self._signed(task.inbound, {"kind": "renewed"}, CausalRoot.constant())
        if method != "GET":
            return 404, {"refused": "no such route"}
        if verb == "status":
            return 200, self._signed(task.inbound, {"kind": "status", "status": task.status},
                                     CausalRoot.constant())
        if verb == "updates":
            with self._lock:
                return 200, {"updates": list(task.updates)}
        if verb == "result":
            return (200, task.result) if task.result else (404, {"refused": "not done"})
        return 404, {"refused": "no such route"}

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        route = self._route

        class Handler(BaseHTTPRequestHandler):
            def _serve(self, method: str) -> None:
                try:
                    size = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    return self._send(400, {"refused": "bad length"})
                if not 0 <= size <= MAX_BODY:
                    return self._send(413, {"refused": "too large"})
                try:
                    body = json.loads(self.rfile.read(size) or b"null")
                except (ValueError, RecursionError):
                    return self._send(400, {"refused": "not json"})
                self._send(*route(method, self.path, body))

            def _send(self, code: int, payload: Any) -> None:
                data = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                self._serve("GET")

            def do_POST(self) -> None:
                self._serve("POST")

            def log_message(self, *args: Any) -> None:
                pass

        return Handler


class HttpPeerTransport:
    """Our side of tasks we send to one peer, through our gateway."""

    def __init__(self, gateway: SwarmGateway, peer: str, base_url: str, *,
                 timeout: float = 10.0, clock: Callable[[], float] = time.time) -> None:
        self._gw, self._peer, self._url = gateway, peer, base_url.rstrip("/")
        self._timeout, self._clock = timeout, clock
        self._ours = gateway.swarm

    def submit(self, from_lane: str, lane: str, text: object, root: CausalRoot,
               *, message_class: str = "default", task_id: str | None = None,
               because: InboundTask | None = None) -> Assignment:
        """Send a task; with ``task_id``, the next attempt at an earlier one.
        ``because``: the task from a peer it is a part of. It is then sent only
        while that one stands, and is cancelled with it."""
        env = self._gw.outbound(from_lane, f"peer:{self._peer}/{lane}", text, root,
                                now=self._clock(), message_class=message_class,
                                task_id=task_id, because=because)
        if isinstance(env, GateDecision):
            raise PeerRefused(env.reason)
        assert env.assignment is not None
        task = env.assignment
        failed: Exception | None = None
        try:
            self._take(self._call("POST", "/tasks", envelope_to_dict(env)), task, "accepted")
        except Exception as e:  # noqa: BLE001 - raised again below
            failed = e
        if not self._gw.on_cancel(task, lambda: self.cancel(task)):
            self.cancel(task)        # what it is a part of was cancelled meanwhile
            raise PeerRefused("the task it is a part of was cancelled") from failed
        if failed is not None:
            # the peer never took it: this attempt ends here
            self._gw.fence(task, "submit_failed")
            raise failed
        return task

    def renew(self, task: Assignment) -> bool:
        """Say that we still stand behind the task. False: the peer did not
        take it (it is away, or from before leases)."""
        env = self._gw.renewal(task, now=self._clock())
        if isinstance(env, GateDecision):
            return False
        try:
            self._take(self._call("POST", self._path(task, "renew"), envelope_to_dict(env)),
                       task, "renewed")
        except PeerRefused:
            return False
        return True

    def greet(self, card: Mapping, chain: Sequence[Mapping] | None = None) -> bool:
        """Show the peer our card, and the certificates that say whose swarm
        this is, so its channel to us is open too. False: it did not take it."""
        try:
            self._call("POST", "/card", {**card, **({"chain": list(chain)} if chain else {})})
        except PeerRefused:
            return False
        return True

    def status(self, task: Assignment) -> str:
        value, _ = self._take(self._call("GET", self._path(task, "status")), task,
                              "status", "status")
        return str(value["status"])

    def updates(self, task: Assignment, after: int = 0) -> list[tuple[object, ld.InboundVerdict]]:
        got = self._call("GET", self._path(task, "updates"))
        items = got.get("updates") if isinstance(got, Mapping) else None
        if not isinstance(items, list):
            raise PeerRefused("malformed updates")
        out = []
        for item in items[after:]:
            value, verdict = self._take(item, task, "update", "body")
            out.append((value["body"], verdict))
        return out

    def result(self, task: Assignment) -> tuple[object, ld.InboundVerdict] | None:
        try:
            got = self._call("GET", self._path(task, "result"))
        except PeerRefused as e:
            if "not done" in str(e):
                return None
            raise
        value, verdict = self._take(got, task, "result", "body")
        if self._gw.book.returned(task) != "settle":
            raise PeerRefused(f"a late result for {task.task_id!r} does not settle it")
        return value["body"], verdict

    def card(self) -> Any:
        """The peer's card, as its gateway serves it (checked when opened)."""
        return self._call("GET", "/card")

    def cancel(self, task: Assignment) -> None:
        """Fence the task on our side, then tell the peer if it answers."""
        self._gw.fence(task, "cancelled")
        try:
            self._call("POST", self._path(task, "cancel"), None)
        except PeerRefused:
            pass

    def _path(self, task: Assignment, verb: str) -> str:
        return f"/tasks/{self._ours}/{task.task_id}/{verb}"

    def _take(self, got: Any, task: Assignment, kind: str,
              needs: str = "") -> tuple[Any, ld.InboundVerdict]:
        try:
            env = envelope_from_dict(got)
        except ValueError as e:
            raise PeerRefused(str(e)) from e
        if env.assignment != task:
            raise PeerRefused(f"a reply about another task than {task.task_id!r}")
        if env.from_node != self._peer:
            raise PeerRefused(f"a reply from {env.from_node!r}, not {self._peer!r}")
        taken = self._gw.accept_reply(env, now=self._clock())
        if isinstance(taken, GateDecision):
            raise PeerRefused(taken.reason)
        value, verdict = taken
        if not isinstance(value, Mapping) or value.get("kind") != kind or (
                needs and needs not in value):
            raise PeerRefused(f"expected a {kind!r} reply")
        return value, verdict

    def _call(self, method: str, path: str, body: Any = None) -> Any:
        req = urllib.request.Request(
            self._url + path, method=method,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                return json.loads(resp.read(MAX_BODY))
        except (ValueError, RecursionError) as e:
            raise PeerRefused("the peer answered with no json") from e
        except urllib.error.HTTPError as e:
            try:
                why = json.loads(e.read(MAX_BODY)).get("refused", "")
            except (ValueError, AttributeError):
                why = ""
            raise PeerRefused(f"{e.code} {why}".strip()) from e
        except (OSError, http.client.HTTPException) as e:
            raise PeerRefused(f"the peer did not answer: {e}") from e
