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


class TrackingResultQueue(queue.Queue):
    def __init__(self) -> None:
        super().__init__()
        self.speech_done_threads: list[str] = []

    def put(self, item, block=True, timeout=None) -> None:  # type: ignore[no-untyped-def]
        if isinstance(item, tuple) and item[0] == "speech_done":
            self.speech_done_threads.append(threading.current_thread().name)
        super().put(item, block=block, timeout=timeout)


class PreparedRecordingSpeaker(RecordingSpeaker):
    def __init__(self) -> None:
        super().__init__()
        self.prepared: list[str] = []
        self.active_playbacks = 0
        self.max_active_playbacks = 0
        self.first_playing = threading.Event()
        self.release_first = threading.Event()
        self.second_prepared = threading.Event()
        self.third_prepared = threading.Event()
        self._active_lock = threading.Lock()

    def prepare(self, text: str) -> str:
        self.prepared.append(text)
        if len(self.prepared) == 2:
            self.second_prepared.set()
        elif len(self.prepared) == 3:
            self.third_prepared.set()
        return text

    def play_prepared(self, prepared: object, *, block: bool = True) -> None:
        text = str(prepared)
        with self._active_lock:
            self.active_playbacks += 1
            self.max_active_playbacks = max(
                self.max_active_playbacks, self.active_playbacks
            )
        self.spoken.append(text)
        self.call_threads.append(threading.get_ident())
        try:
            if text == "First.":
                self.first_playing.set()
                assert self.release_first.wait(timeout=2)
        finally:
            with self._active_lock:
                self.active_playbacks -= 1

    def discard_prepared(self, _prepared: object) -> None:
        return None


def build_worker(speaker: RecordingSpeaker | None = None) -> OpenJarvisGUI:
    gui = object.__new__(OpenJarvisGUI)
    gui.closing_event = threading.Event()
    gui.tts_queue = queue.Queue()
    gui.prepared_tts_queue = queue.Queue()
    gui.tts_lookahead = threading.Semaphore(1)
    gui.tts_queue_lock = threading.Lock()
    gui.tts_shutdown_enqueued = False
    gui.pending_speech_completions = 0
    gui.result_queue = TrackingResultQueue()
    gui.speaker = speaker
    return gui


def start_workers(gui: OpenJarvisGUI) -> tuple[threading.Thread, threading.Thread]:
    preparer = threading.Thread(
        target=gui._tts_prepare_worker, name="test-tts-preparer", daemon=True
    )
    playback = threading.Thread(
        target=gui._tts_worker, name="test-tts-playback", daemon=True
    )
    preparer.start()
    playback.start()
    return preparer, playback


def join_workers(workers: tuple[threading.Thread, threading.Thread]) -> None:
    for worker in workers:
        worker.join(timeout=2)
    assert all(not worker.is_alive() for worker in workers), "TTS pipeline did not stop"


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
    workers = start_workers(gui)
    join_workers(workers)

    assert speaker.spoken == [
        "First sentence.",
        "Second sentence!",
        "Final fragment",
    ]
    assert len(set(speaker.call_threads)) == 1
    assert drain_events(gui.result_queue).count(("speech_done", "")) == 1


def test_preparer_stays_one_sentence_ahead_while_playback_is_active():
    class ObservedSemaphore:
        def __init__(self) -> None:
            self._semaphore = threading.Semaphore(1)
            self.calls = 0
            self.third_acquire_attempted = threading.Event()
            self._lock = threading.Lock()

        def acquire(self, timeout: float | None = None) -> bool:
            with self._lock:
                self.calls += 1
                if self.calls == 3:
                    self.third_acquire_attempted.set()
            return self._semaphore.acquire(timeout=timeout)

        def release(self) -> None:
            self._semaphore.release()

    speaker = PreparedRecordingSpeaker()
    gui = build_worker(speaker)
    gui.tts_lookahead = ObservedSemaphore()
    gui.speaker_error = None

    class ThreeSentenceAgent:
        def ask_streaming(self, _message: str, on_text) -> None:
            on_text("First. Second. Third.")

    gui.agent = ThreeSentenceAgent()
    gui._ask_agent("prompt")
    gui.tts_queue.put(_TTS_SHUTDOWN)
    workers = start_workers(gui)

    assert speaker.first_playing.wait(timeout=1)
    assert speaker.second_prepared.wait(timeout=1)
    assert gui.tts_lookahead.third_acquire_attempted.wait(timeout=1)
    assert speaker.prepared == ["First.", "Second."]
    before_release = drain_events(gui.result_queue)
    assert ("speech_done", "") not in before_release

    speaker.release_first.set()
    assert speaker.third_prepared.wait(timeout=1)
    join_workers(workers)

    assert speaker.spoken == ["First.", "Second.", "Third."]
    assert speaker.max_active_playbacks == 1
    assert len(set(speaker.call_threads)) == 1
    assert drain_events(gui.result_queue).count(("speech_done", "")) == 1


def test_tts_worker_speaks_sentences_in_order_before_completion():
    speaker = RecordingSpeaker()
    gui = build_worker(speaker)
    gui.tts_queue.put("First sentence.")
    gui.tts_queue.put("Second sentence.")
    gui.tts_queue.put(_TTS_REQUEST_DONE)
    gui.tts_queue.put(_TTS_SHUTDOWN)
    workers = start_workers(gui)
    join_workers(workers)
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
    workers = start_workers(gui)
    join_workers(workers)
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
    workers = start_workers(gui)
    join_workers(workers)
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
    workers = start_workers(gui)
    join_workers(workers)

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
    workers = start_workers(gui)
    join_workers(workers)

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
    gui.pending_speech_completions = 1
    request_thread = threading.Thread(
        target=gui._ask_agent, args=("prompt",), daemon=True
    )
    request_thread.start()
    assert text_received.wait(timeout=1)

    gui._release_confirmation_waiters()
    finish_stream.set()
    workers = start_workers(gui)
    request_thread.join(timeout=2)
    assert not request_thread.is_alive()

    join_workers(workers)
    events = drain_events(gui.result_queue)
    assert events.count(("speech_done", "")) == 1
    assert gui.result_queue.speech_done_threads == ["test-tts-playback"]


def test_shutdown_discards_pending_speech_but_preserves_completion_marker():
    speaker = RecordingSpeaker()
    gui = build_worker(speaker)
    gui.pending_confirmation_events = set()
    gui.confirmation_lock = threading.Lock()
    gui.tts_queue.put("Do not play after shutdown.")
    gui.tts_queue.put(_TTS_REQUEST_DONE)

    gui._release_confirmation_waiters()
    workers = start_workers(gui)
    join_workers(workers)

    assert speaker.spoken == []
    assert drain_events(gui.result_queue).count(("speech_done", "")) == 1


def test_shutdown_during_playback_stops_audio_without_waiting_in_tk_thread():
    class InterruptibleSpeaker(PreparedRecordingSpeaker):
        def __init__(self) -> None:
            super().__init__()
            self.stopped = threading.Event()
            self.stop_thread_id: int | None = None
            self.second_prepared = threading.Event()
            self.discarded: list[str] = []

        def prepare(self, text: str) -> str:
            self.prepared.append(text)
            if text == "Second.":
                self.second_prepared.set()
            return text

        def play_prepared(self, prepared: object, *, block: bool = True) -> None:
            text = str(prepared)
            self.spoken.append(text)
            self.call_threads.append(threading.get_ident())
            if text == "First.":
                self.first_playing.set()
                assert self.stopped.wait(timeout=2), "stop() did not release fake playback"

        def discard_prepared(self, prepared: object) -> None:
            self.discarded.append(str(prepared))

        def stop(self) -> None:
            self.stop_thread_id = threading.get_ident()
            self.stopped.set()

    speaker = InterruptibleSpeaker()
    gui = build_worker(speaker)
    gui.pending_confirmation_events = set()
    gui.confirmation_lock = threading.Lock()
    gui.tts_queue.put("First.")
    gui.tts_queue.put("Second.")
    gui.tts_queue.put("Third.")
    gui.tts_queue.put(_TTS_REQUEST_DONE)
    class ObservedSemaphore:
        def __init__(self) -> None:
            self._semaphore = threading.Semaphore(1)
            self.calls = 0
            self.third_attempt = threading.Event()
            self._lock = threading.Lock()

        def acquire(self, timeout: float | None = None) -> bool:
            with self._lock:
                self.calls += 1
                if self.calls == 3:
                    self.third_attempt.set()
            return self._semaphore.acquire(timeout=timeout)

        def release(self) -> None:
            self._semaphore.release()

    gui.tts_lookahead = ObservedSemaphore()
    workers = start_workers(gui)
    assert speaker.first_playing.wait(timeout=1)
    assert speaker.second_prepared.wait(timeout=1)
    assert gui.tts_lookahead.third_attempt.wait(timeout=1)

    # This synchronous call must arrange stop() elsewhere; the fake stop is
    # synchronized by Events and is never invoked on the calling thread.
    gui._release_confirmation_waiters()
    join_workers(workers)

    assert speaker.stop_thread_id is not None
    assert speaker.stop_thread_id != threading.get_ident()
    assert speaker.discarded == ["First.", "Second."]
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
    workers = start_workers(gui)

    gui._release_confirmation_waiters()
    join_workers(workers)

    assert gui.closing_event.is_set()
    assert gui.tts_shutdown_enqueued
    assert speaker.stop_started.wait(timeout=1)
    assert speaker.stop_thread_id != threading.get_ident()
    speaker.allow_stop.set()
    assert gui._enqueue_tts_item("late sentence") is False
