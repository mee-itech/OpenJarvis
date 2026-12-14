"""Tests for the GUI's sequential, queue-backed speech worker."""

from __future__ import annotations

import queue
import threading

import pytest

from openjarvis.gui import (
    OpenJarvisGUI,
    _TTS_REQUEST_DONE,
    _TTS_SHUTDOWN,
)


@pytest.fixture(autouse=True)
def isolated_environment():
    """The worker tests use no config, filesystem tools, audio, or Tk window."""
    yield


class RecordingSpeaker:
    def __init__(self) -> None:
        self.spoken: list[str] = []
        self.call_threads: list[int] = []

    def speak(self, text: str, *, block: bool = True) -> None:
        self.spoken.append(text)
        self.call_threads.append(threading.get_ident())

    def stop(self) -> None:
        return None


def build_worker(speaker: RecordingSpeaker | None = None) -> OpenJarvisGUI:
    gui = object.__new__(OpenJarvisGUI)
    gui.closing_event = threading.Event()
    gui.tts_queue = queue.Queue()
    gui.tts_queue_lock = threading.Lock()
    gui.tts_shutdown_enqueued = False
    gui.result_queue = queue.Queue()
    gui.speaker = speaker
    return gui


def drain_events(events: queue.Queue[tuple[str, object]]) -> list[tuple[str, object]]:
    drained = []
    while True:
        try:
            drained.append(events.get_nowait())
        except queue.Empty:
            return drained


def test_streaming_callback_queues_complete_and_final_sentence_without_speaking():
    speaker = RecordingSpeaker()
    gui = build_worker(speaker)
    gui.speaker_error = None

    class ScriptedAgent:
        def ask_streaming(self, _message: str, on_text) -> None:
            on_text("First sentence. ")
            on_text("Final tail")

    gui.agent = ScriptedAgent()
    gui._ask_agent("prompt")

    assert gui.tts_queue.get_nowait() == "First sentence."
    assert gui.tts_queue.get_nowait() == "Final tail"
    assert gui.tts_queue.get_nowait() is _TTS_REQUEST_DONE
    assert gui.result_queue.get_nowait() == ("delta", "First sentence. ")
    assert gui.result_queue.get_nowait() == ("delta", "Final tail")
    assert gui.result_queue.get_nowait() == ("agent_done", "")
    assert speaker.spoken == [], "stream callback must never call speak()"


def test_streamed_complete_sentences_reach_fake_speaker_in_order():
    speaker = RecordingSpeaker()
    gui = build_worker(speaker)
    gui.speaker_error = None

    class ChunkedAgent:
        def ask_streaming(self, _message: str, on_text) -> None:
            on_text("First sentence. Sec")
            on_text("ond sentence! Final fragment")

    gui.agent = ChunkedAgent()
    gui._ask_agent("prompt")
    gui.tts_queue.put(_TTS_SHUTDOWN)
    worker = threading.Thread(target=gui._tts_worker, daemon=True)
    worker.start()
    worker.join(timeout=2)

    assert not worker.is_alive()
    assert speaker.spoken == [
        "First sentence.",
        "Second sentence!",
        "Final fragment",
    ]
    assert len(set(speaker.call_threads)) == 1
    assert drain_events(gui.result_queue).count(("speech_done", "")) == 1


def test_tts_worker_speaks_sentences_in_order_before_completion():
    speaker = RecordingSpeaker()
    gui = build_worker(speaker)
    gui.tts_queue.put("First sentence.")
    gui.tts_queue.put("Second sentence.")
    gui.tts_queue.put(_TTS_REQUEST_DONE)
    gui.tts_queue.put(_TTS_SHUTDOWN)
    worker = threading.Thread(target=gui._tts_worker, daemon=True)

    worker.start()
    worker.join(timeout=2)

    assert not worker.is_alive(), "TTS worker did not process its shutdown marker"
    assert speaker.spoken == ["First sentence.", "Second sentence."]
    assert gui.result_queue.get(timeout=1) == ("speaking", "")
    assert gui.result_queue.get(timeout=1) == ("speaking", "")
    assert gui.result_queue.get(timeout=1) == ("speech_done", "")
    assert len(set(speaker.call_threads)) == 1


def test_no_speaker_still_reports_one_completion_per_request():
    gui = build_worker()
    gui.tts_queue.put(_TTS_REQUEST_DONE)
    gui.tts_queue.put(_TTS_REQUEST_DONE)
    gui.tts_queue.put(_TTS_SHUTDOWN)
    worker = threading.Thread(target=gui._tts_worker, daemon=True)

    worker.start()
    worker.join(timeout=2)

    assert not worker.is_alive()
    events = drain_events(gui.result_queue)
    assert events.count(("speech_done", "")) == 2


def test_tts_failure_does_not_block_a_later_request():
    class FailFirstSpeaker(RecordingSpeaker):
        def speak(self, text: str, *, block: bool = True) -> None:
            super().speak(text, block=block)
            if len(self.spoken) == 1:
                raise RuntimeError("simulated TTS failure")

    speaker = FailFirstSpeaker()
    gui = build_worker(speaker)
    gui.tts_queue.put("This fails.")
    gui.tts_queue.put(_TTS_REQUEST_DONE)
    gui.tts_queue.put("This succeeds.")
    gui.tts_queue.put(_TTS_REQUEST_DONE)
    gui.tts_queue.put(_TTS_SHUTDOWN)
    worker = threading.Thread(target=gui._tts_worker, daemon=True)

    worker.start()
    worker.join(timeout=2)

    assert not worker.is_alive()
    assert speaker.spoken == ["This fails.", "This succeeds."]
    events = drain_events(gui.result_queue)
    assert events.count(("speech_done", "")) == 2
    assert any(kind == "tts_error" for kind, _ in events)


def test_failed_agent_request_still_completes_and_restores_ui_state():
    class FailedAgent:
        def ask_streaming(self, _message: str, _on_text) -> None:
            raise RuntimeError("simulated AI failure")

    class FakeWidget:
        def __init__(self) -> None:
            self.options = {}
            self.focused = False

        def configure(self, **options) -> None:
            self.options.update(options)

        def focus_set(self) -> None:
            self.focused = True

    class FakeRoot:
        def after(self, _milliseconds: int, _callback) -> None:
            return None

    gui = build_worker()
    gui.agent = FailedAgent()
    gui.speaker_error = None
    gui.processing = True
    gui.agent_request_done = False
    gui.speech_request_done = False
    gui.audio_status_label = FakeWidget()
    gui.send_button = FakeWidget()
    gui.input = FakeWidget()
    gui.root = FakeRoot()
    gui.streaming_response_label = None
    gui.streaming_response_text = ""
    gui._add_message = lambda *_args, **_kwargs: FakeWidget()

    gui._ask_agent("trigger failure")
    gui.tts_queue.put(_TTS_SHUTDOWN)
    worker = threading.Thread(target=gui._tts_worker, daemon=True)
    worker.start()
    worker.join(timeout=2)
    assert not worker.is_alive()

    gui._process_queue()

    assert gui.agent_request_done is True
    assert gui.speech_request_done is True
    assert gui.processing is False
    assert gui.send_button.options["state"] == "normal"
    assert gui.input.focused
    assert gui.audio_status_label.options["text"] == "IDLE"


def test_request_completes_when_speaker_is_unavailable():
    class SuccessfulAgent:
        def ask_streaming(self, _message: str, on_text) -> None:
            on_text("A text-only response.")

    class FakeWidget:
        def __init__(self) -> None:
            self.options = {}
            self.focused = False

        def configure(self, **options) -> None:
            self.options.update(options)

        def focus_set(self) -> None:
            self.focused = True

    class FakeRoot:
        def after(self, _milliseconds: int, _callback) -> None:
            return None

    gui = build_worker()
    gui.agent = SuccessfulAgent()
    gui.speaker_error = "Speaker unavailable in test"
    gui.processing = True
    gui.agent_request_done = False
    gui.speech_request_done = False
    gui.audio_status_label = FakeWidget()
    gui.send_button = FakeWidget()
    gui.input = FakeWidget()
    gui.root = FakeRoot()
    gui.streaming_response_label = None
    gui.streaming_response_text = ""
    gui._add_message = lambda *_args, **_kwargs: FakeWidget()

    gui._ask_agent("text only")
    gui.tts_queue.put(_TTS_SHUTDOWN)
    worker = threading.Thread(target=gui._tts_worker, daemon=True)
    worker.start()
    worker.join(timeout=2)
    assert not worker.is_alive()

    gui._process_queue()

    assert gui.agent_request_done is True
    assert gui.speech_request_done is True
    assert gui.processing is False
    assert gui.send_button.options["state"] == "normal"
    assert gui.audio_status_label.options["text"] == "IDLE"


def test_shutdown_racing_request_completion_reports_speech_done_once():
    gui = build_worker()
    gui.pending_confirmation_events = set()
    gui.confirmation_lock = threading.Lock()
    text_received = threading.Event()
    finish_stream = threading.Event()

    class PausedAgent:
        def ask_streaming(self, _message: str, on_text) -> None:
            on_text("Queued before shutdown. ")
            text_received.set()
            assert finish_stream.wait(timeout=2)

    gui.agent = PausedAgent()
    gui.speaker_error = None
    request_thread = threading.Thread(
        target=gui._ask_agent, args=("prompt",), daemon=True
    )
    request_thread.start()
    assert text_received.wait(timeout=1)

    gui._release_confirmation_waiters()
    finish_stream.set()
    request_thread.join(timeout=2)
    assert not request_thread.is_alive()

    speech_thread = threading.Thread(target=gui._tts_worker, daemon=True)
    speech_thread.start()
    speech_thread.join(timeout=2)
    assert not speech_thread.is_alive()
    events = drain_events(gui.result_queue)
    assert events.count(("speech_done", "")) == 1


def test_shutdown_discards_pending_speech_but_preserves_completion_marker():
    speaker = RecordingSpeaker()
    gui = build_worker(speaker)
    gui.pending_confirmation_events = set()
    gui.confirmation_lock = threading.Lock()
    gui.tts_queue.put("Do not play after shutdown.")
    gui.tts_queue.put(_TTS_REQUEST_DONE)

    gui._release_confirmation_waiters()
    worker = threading.Thread(target=gui._tts_worker, daemon=True)
    worker.start()
    worker.join(timeout=2)

    assert not worker.is_alive()
    assert speaker.spoken == []
    assert drain_events(gui.result_queue).count(("speech_done", "")) == 1


def test_shutdown_during_playback_stops_audio_without_waiting_in_tk_thread():
    class InterruptibleSpeaker(RecordingSpeaker):
        def __init__(self) -> None:
            super().__init__()
            self.speaking = threading.Event()
            self.stopped = threading.Event()
            self.stop_thread_id: int | None = None

        def speak(self, text: str, *, block: bool = True) -> None:
            self.spoken.append(text)
            self.call_threads.append(threading.get_ident())
            self.speaking.set()
            assert self.stopped.wait(timeout=2), "stop() did not release fake playback"

        def stop(self) -> None:
            self.stop_thread_id = threading.get_ident()
            self.stopped.set()

    speaker = InterruptibleSpeaker()
    gui = build_worker(speaker)
    gui.pending_confirmation_events = set()
    gui.confirmation_lock = threading.Lock()
    gui.tts_queue.put("Currently playing.")
    gui.tts_queue.put(_TTS_REQUEST_DONE)
    worker = threading.Thread(target=gui._tts_worker, daemon=True)
    worker.start()
    assert speaker.speaking.wait(timeout=1)

    # This synchronous call must arrange stop() elsewhere; the fake stop is
    # synchronized by Events and is never invoked on the calling thread.
    gui._release_confirmation_waiters()
    worker.join(timeout=2)

    assert not worker.is_alive()
    assert speaker.stop_thread_id is not None
    assert speaker.stop_thread_id != threading.get_ident()
    assert drain_events(gui.result_queue).count(("speech_done", "")) == 1


def test_shutdown_releases_idle_tts_worker():
    class SlowStopSpeaker(RecordingSpeaker):
        def __init__(self) -> None:
            super().__init__()
            self.stop_started = threading.Event()
            self.allow_stop = threading.Event()
            self.stop_thread_id: int | None = None

        def stop(self) -> None:
            self.stop_thread_id = threading.get_ident()
            self.stop_started.set()
            self.allow_stop.wait(timeout=2)

    speaker = SlowStopSpeaker()
    gui = build_worker(speaker)
    gui.pending_confirmation_events = set()
    gui.confirmation_lock = threading.Lock()
    worker = threading.Thread(target=gui._tts_worker, daemon=True)
    worker.start()

    gui._release_confirmation_waiters()
    worker.join(timeout=2)

    assert not worker.is_alive(), "TTS worker remained blocked after shutdown"
    assert gui.closing_event.is_set()
    assert gui.tts_shutdown_enqueued
    assert speaker.stop_started.wait(timeout=1)
    assert speaker.stop_thread_id != threading.get_ident()
    speaker.allow_stop.set()
    assert gui._enqueue_tts_item("late sentence") is False
