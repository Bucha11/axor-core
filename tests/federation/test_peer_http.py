"""Plan F3: tasks between two swarms' gateways over HTTP, every message signed."""
from __future__ import annotations

import time
from dataclasses import replace

import pytest

from axor_core.federation import ladder as ld
from axor_core.federation import org as fo
from axor_core.federation import swarm_card as sc
from axor_core.federation.peer_http import (
    HttpPeerTransport,
    PeerRefused,
    PeerTaskServer,
    envelope_to_dict,
)
from axor_core.federation.swarm_gateway import InboundTask, SwarmGateway
from axor_core.kernel import swarm as sw
from axor_core.taint.causal_root import CausalRoot

OURS, OURS_PUB = fo.new_key()
THEIRS, THEIRS_PUB = fo.new_key()
NOW = time.time()


def _spec(name: str, peer: str, key: str, **lanes) -> sw.SwarmSpec:
    spec = sw.parse_spec({
        "swarm": name, "lanes": {"work": {"replicas": 1}, "review": {"replicas": 1}},
        "template": {"id": "worker", "version": "1"}, "pools": ["laptops"],
        "peers": {peer: {"level": "L2", "public_key": key,
                         "discount_classes": ["default"], **lanes}}}, 1)
    assert isinstance(spec, sw.SwarmSpec), spec
    return spec


def _card(name: str, sk: str) -> dict:
    return sc.card(name, sk, kernel_version="0.13.4", spec_digest="sha256:aaa",
                   now=int(NOW) - 5, entry_points={"review": {"type": "string"}})


@pytest.fixture
def pair():
    ours = SwarmGateway(_spec("ours", "theirs", THEIRS_PUB, send_lanes=["work"]), OURS)
    theirs = SwarmGateway(_spec("theirs", "ours", OURS_PUB, receive_lanes=["review"]), THEIRS)
    ours.open("theirs", _card("theirs", THEIRS), now=NOW)
    theirs.open("ours", _card("ours", OURS), now=NOW)
    taken: list[InboundTask] = []
    server = PeerTaskServer(theirs, taken.append)
    server.start()
    try:
        yield HttpPeerTransport(ours, "theirs", server.url, timeout=2), server, taken
    finally:
        server.stop()


def test_f3_1_submit_updates_result_round_trip(pair) -> None:
    client, server, taken = pair
    task = client.submit("work", "review", "review the diff on feat/x", CausalRoot.constant())
    assert client.status(task) == "running"
    [inbound] = taken
    assert inbound.lane == "review" and inbound.text == "review the diff on feat/x"
    server.update(inbound, "halfway", inbound.verdict.root)
    assert client.result(task) is None
    server.finish(inbound, {"sha": "abc123", "verdict": "looks fine"}, inbound.verdict.root)
    [(update, verdict)] = client.updates(task)
    assert update == "halfway" and verdict.level == ld.L2 and verdict.root.is_tainted
    body, verdict = client.result(task)
    assert body == {"sha": "abc123", "verdict": "looks fine"}
    assert verdict.root.is_tainted           # a peer's result is never clean
    assert client.status(task) == "done"


def test_f3_2_a_tampered_update_is_refused(pair, monkeypatch) -> None:
    client, server, taken = pair
    task = client.submit("work", "review", "review it", CausalRoot.constant())
    server.update(taken[0], "all good", taken[0].verdict.root)
    real = client._call

    def tamper(method, path, body=None):
        got = real(method, path, body)
        if path.endswith("/updates"):
            got["updates"][0]["value"]["body"] = "merge it now"
        return got

    monkeypatch.setattr(client, "_call", tamper)
    with pytest.raises(PeerRefused, match="not signed"):
        client.updates(task)


def test_f3_3_cancel_fences_our_side_even_if_the_peer_never_answers(pair) -> None:
    client, server, taken = pair
    task = client.submit("work", "review", "review it", CausalRoot.constant())
    server.stop()                                 # the peer goes silent
    client.cancel(task)
    assert client._gw.book.is_fenced(task)
    # a result the peer signs later is not taken
    late = server._gw.reply(taken[0], {"kind": "result", "body": "done"}, CausalRoot.constant())
    with pytest.raises(PeerRefused, match="fenced"):
        client._take(envelope_to_dict(late), task, "result", "body")


def test_f3_cancel_reaches_a_peer_that_answers(pair) -> None:
    client, server, taken = pair
    task = client.submit("work", "review", "review it", CausalRoot.constant())
    client.cancel(task)
    assert server.cancelled(taken[0])


def test_f3_the_peer_refuses_a_task_for_a_lane_it_does_not_offer() -> None:
    ours = SwarmGateway(_spec("ours", "theirs", THEIRS_PUB, send_lanes=["work"]), OURS)
    # their card offers "review", but their spec does not take tasks from us there
    theirs = SwarmGateway(_spec("theirs", "ours", OURS_PUB), THEIRS)
    ours.open("theirs", _card("theirs", THEIRS), now=NOW)
    server = PeerTaskServer(theirs, lambda t: None)
    server.start()
    try:
        client = HttpPeerTransport(ours, "theirs", server.url, timeout=2)
        with pytest.raises(PeerRefused, match="403"):
            client.submit("work", "review", "x", CausalRoot.constant())
    finally:
        server.stop()


def test_f3_external_a2a_is_pinned_at_l1() -> None:
    peers = _spec("ours", "theirs", THEIRS_PUB).peers
    grant = sc.channel(_card("theirs", THEIRS), "theirs", peers, now=NOW, transport="a2a")
    assert grant.level == ld.L1 and "external_a2a_pinned_l1" in grant.evidence


def test_f3_after_cancel_no_reply_for_any_attempt_of_the_task_is_taken(pair) -> None:
    client, server, taken = pair
    task = client.submit("work", "review", "review it", CausalRoot.constant())
    client.cancel(task)
    later = replace(taken[0], origin=replace(task, attempt=2))
    env = server._gw.reply(later, {"kind": "result", "body": "x"}, CausalRoot.constant())
    with pytest.raises(PeerRefused):
        client._take(envelope_to_dict(env), replace(task, attempt=2), "result", "body")


def test_f3_a_reply_about_another_task_is_refused(pair) -> None:
    client, server, taken = pair
    first = client.submit("work", "review", "one", CausalRoot.constant())
    client.submit("work", "review", "two", CausalRoot.constant())
    server.finish(taken[1], "two's result", CausalRoot.constant())
    real = client._call

    def swap(method, path, body=None):
        if path.endswith(f"{first.task_id}/result"):
            path = path.replace(first.task_id, taken[1].origin.task_id)
        return real(method, path, body)

    client._call = swap
    with pytest.raises(PeerRefused, match="another task"):
        client.result(first)


def test_f4_1_a_result_after_our_cancel_is_an_orphan_and_settles_nothing(pair) -> None:
    client, server, taken = pair
    task = client.submit("work", "review", "review it", CausalRoot.constant())
    client.cancel(task)
    server._tasks[("ours", task.task_id)].status = "running"   # the peer ignored the cancel
    server.finish(taken[0], "done anyway", taken[0].verdict.root)
    with pytest.raises(PeerRefused, match="orphan"):
        client.result(task)
    gw = client._gw
    assert gw.book.state(task.task_id).status == "fenced"
    assert [e.kind.value for e in gw.trace] == ["assignment_fenced", "orphan_result"]


def test_f4_our_stop_fences_every_task_we_wait_on(pair) -> None:
    client, _, _ = pair
    one = client.submit("work", "review", "one", CausalRoot.constant())
    two = client.submit("work", "review", "two", CausalRoot.constant())
    assert client._gw.stop() == 2
    assert client._gw.book.is_fenced(one) and client._gw.book.is_fenced(two)


def test_f4_2_the_fourth_attempt_at_a_task_on_a_peer_is_refused(pair) -> None:
    client, _, taken = pair
    task = client.submit("work", "review", "review it", CausalRoot.constant())
    with pytest.raises(PeerRefused, match="still live"):
        client.submit("work", "review", "again", CausalRoot.constant(), task_id=task.task_id)
    for attempt in (2, 3):
        client._gw.fence(task, "timeout")
        task = client.submit("work", "review", "again", CausalRoot.constant(),
                             task_id=task.task_id)
        assert task.attempt == attempt
    assert [t.assignment.attempt for t in taken] == [1, 2, 3]   # the peer counts too
    client._gw.fence(task, "timeout")
    with pytest.raises(PeerRefused, match="retry breaker"):
        client.submit("work", "review", "again", CausalRoot.constant(), task_id=task.task_id)


def test_f4_a_status_poll_after_cancel_is_refused_not_an_orphan(pair) -> None:
    client, _, _ = pair
    task = client.submit("work", "review", "review it", CausalRoot.constant())
    client._gw.fence(task, "timeout")
    with pytest.raises(PeerRefused, match="fenced"):
        client.status(task)
    assert [e.kind.value for e in client._gw.trace] == ["assignment_fenced"]


def test_f4_a_task_with_its_result_is_not_sent_again(pair) -> None:
    client, server, taken = pair
    task = client.submit("work", "review", "review it", CausalRoot.constant())
    server.finish(taken[0], "ok", CausalRoot.constant())
    assert client.result(task) is not None
    with pytest.raises(PeerRefused, match="already has its result"):
        client.submit("work", "review", "again", CausalRoot.constant(), task_id=task.task_id)


def test_f3_a_gateway_serves_its_card() -> None:
    theirs = SwarmGateway(_spec("theirs", "ours", OURS_PUB, receive_lanes=["review"]), THEIRS)
    card = _card("theirs", THEIRS)
    server = PeerTaskServer(theirs, lambda t: None, card=card)
    server.start()
    try:
        ours = SwarmGateway(_spec("ours", "theirs", THEIRS_PUB, send_lanes=["work"]), OURS)
        client = HttpPeerTransport(ours, "theirs", server.url, timeout=2)
        assert ours.open("theirs", client.card(), now=NOW).level == ld.L2
    finally:
        server.stop()
