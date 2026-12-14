"""Tests for the GUI's queue-backed tool confirmation handshake."""

from __future__ import annotations

import queue
import threading

import pytest

from openjarvis.gui import OpenJarvisGUI, _ConfirmationRequest, _GuiConfirmer


@pytest.fixture(autouse=True)
def isolated_environment():
    """These queue-only tests need neither tmp_path nor live config isolation."""
    yield


@pytest.fixture
def confirmer_harness():
    requests: queue.Queue[tuple[str, object]] = queue.Queue()
    pending_events: set[threading.Event] = set()
    pending_lock = threading.Lock()
    closing_event = threading.Event()
    confirmer = _GuiConfirmer(requests, pending_events, pending_lock, closing_event)
    workers: list[threading.Thread] = []

    def start(title: str = "Tool action", detail: str = "Action details"):
        result: queue.Queue[bool] = queue.Queue(maxsize=1)
        worker = threading.Thread(
            target=lambda: result.put(confirmer.confirm(title, detail)),
            daemon=True,
        )
        workers.append(worker)
        worker.start()
        return worker, result

    yield requests, pending_events, pending_lock, closing_event, start

    closing_event.set()
    with pending_lock:
        pending = tuple(pending_events)
    for event in pending:
        event.set()
    for worker in workers:
        worker.join(timeout=2)
    assert all(not worker.is_alive() for worker in workers), "confirmation worker did not stop"


def _get_request(requests: queue.Queue[tuple[str, object]]) -> _ConfirmationRequest:
    kind, payload = requests.get(timeout=2)
    assert kind == "confirmation"
    assert isinstance(payload, _ConfirmationRequest)
    return payload


def _finish_request(request: _ConfirmationRequest, approved: bool) -> None:
    request.decision = approved
    request.decision_event.set()


def test_confirm_enqueues_request_and_waits_for_resolution(confirmer_harness):
    requests, pending, _lock, _closing, start = confirmer_harness
    worker, result = start("Delete file", "Remove the selected temporary file")

    request = _get_request(requests)
    assert request.title == "Delete file"
    assert request.detail == "Remove the selected temporary file"
    assert request.decision_event in pending
    assert not request.decision_event.is_set()
    assert worker.is_alive()

    _finish_request(request, False)
    worker.join(timeout=2)
    assert not worker.is_alive()
    assert result.get(timeout=1) is False


def test_confirm_returns_true_after_approval(confirmer_harness):
    requests, _pending, _lock, _closing, start = confirmer_harness
    worker, result = start("Launch app", "Open the requested application")
    request = _get_request(requests)

    _finish_request(request, True)
    worker.join(timeout=2)
    assert not worker.is_alive()
    assert result.get(timeout=1) is True


def test_confirm_returns_false_after_decline(confirmer_harness):
    requests, _pending, _lock, _closing, start = confirmer_harness
    worker, result = start()
    request = _get_request(requests)

    _finish_request(request, False)
    worker.join(timeout=2)
    assert not worker.is_alive()
    assert result.get(timeout=1) is False


def test_shutdown_releases_waiting_confirmation(confirmer_harness):
    requests, pending, lock, closing, start = confirmer_harness
    worker, result = start()
    request = _get_request(requests)
    assert worker.is_alive()

    # Exercise the actual GUI shutdown helper without creating a Tk window.
    gui = object.__new__(OpenJarvisGUI)
    gui.pending_confirmation_events = pending
    gui.confirmation_lock = lock
    gui.closing_event = closing
    gui.tts_queue = queue.Queue()
    gui.tts_queue_lock = threading.Lock()
    gui.tts_shutdown_enqueued = False
    gui.speaker = None
    gui._release_confirmation_waiters()

    worker.join(timeout=2)
    assert not worker.is_alive()
    assert request.decision_event.is_set()
    assert result.get(timeout=1) is False
