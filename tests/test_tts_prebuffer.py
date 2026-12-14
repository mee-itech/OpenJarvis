"""Tests for prepared speech, temporary files, and fallback behavior."""

from __future__ import annotations

from pathlib import Path

import pytest

from openjarvis.errors import SpeechError
from openjarvis.speech import tts
from openjarvis.speech.tts import ApiSpeaker, EdgeSpeaker, FallbackSpeaker


@pytest.fixture(autouse=True)
def isolated_environment():
    FakeCommunicate.fail = False
    yield
    FakeCommunicate.fail = False


class FakeCommunicate:
    fail = False

    def __init__(self, text: str, *_args, **_kwargs) -> None:
        self.text = text

    async def save(self, filename: str) -> None:
        if type(self).fail:
            raise RuntimeError("simulated synthesis failure")
        Path(filename).write_text(self.text, encoding="utf-8")


class FakeEdgeModule:
    Communicate = FakeCommunicate


class FakePlatform:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.played: list[tuple[Path, bool]] = []

    def play_audio_file(self, path: Path, *, block: bool = True) -> None:
        self.played.append((path, block))
        if self.fail:
            raise OSError("simulated playback failure")

    def stop_audio(self) -> None:
        return None


class GatedPlatform:
    """Block playback on an Event so cleanup can be checked deterministically."""

    def __init__(self, fail: bool = False) -> None:
        import threading

        self.fail = fail
        self.started = threading.Event()
        self.finish = threading.Event()
        self.returned = threading.Event()
        self.path: Path | None = None

    def play_audio_file(self, path: Path, *, block: bool = True) -> None:
        assert block is True
        assert path.exists()
        self.path = path
        self.started.set()
        try:
            assert self.finish.wait(timeout=3), "test did not release playback"
            if self.fail:
                raise OSError("simulated asynchronous playback failure")
        finally:
            self.returned.set()

    def stop_audio(self) -> None:
        return None


def make_edge_speaker(platform: FakePlatform | None = None) -> EdgeSpeaker:
    speaker = object.__new__(EdgeSpeaker)
    speaker._edge = FakeEdgeModule()
    speaker.voice = "en-US-TestNeural"
    speaker.rate = "-8%"
    speaker.pitch = "-5Hz"
    speaker.platform = platform or FakePlatform()
    return speaker


def test_edge_prepared_files_are_unique_and_cleaned_after_playback():
    platform = FakePlatform()
    speaker = make_edge_speaker(platform)

    first = speaker.prepare("First sentence.")
    second = speaker.prepare("Second sentence.")
    first_path = first.path
    second_path = second.path

    assert first_path != second_path
    assert first_path.exists() and second_path.exists()
    speaker.play_prepared(first)
    assert not first_path.exists()
    speaker.discard_prepared(second)
    assert not second_path.exists()
    assert platform.played == [(first_path, True)]


def test_existing_edge_speak_interface_remains_blocking_and_cleans_up():
    platform = FakePlatform()
    speaker = make_edge_speaker(platform)

    speaker.speak("Legacy speak call.")

    assert len(platform.played) == 1
    path, block = platform.played[0]
    assert block is True
    assert not path.exists()


def test_edge_synthesis_and_playback_failures_clean_temporary_files(monkeypatch):
    allocated: list[Path] = []
    original_mkstemp = tts.tempfile.mkstemp

    def tracking_mkstemp(*args, **kwargs):
        descriptor, filename = original_mkstemp(*args, **kwargs)
        allocated.append(Path(filename))
        return descriptor, filename

    monkeypatch.setattr(tts.tempfile, "mkstemp", tracking_mkstemp)
    speaker = make_edge_speaker(FakePlatform(fail=True))

    FakeCommunicate.fail = True
    with pytest.raises(SpeechError, match="synthesis"):
        speaker.prepare("Cannot synthesize.")
    FakeCommunicate.fail = False
    assert allocated and not allocated[-1].exists()

    prepared = speaker.prepare("Playback will fail.")
    path = prepared.path
    with pytest.raises(SpeechError, match="playback"):
        speaker.play_prepared(prepared)
    assert not path.exists()


def test_api_speaker_uses_unique_paths_and_cleans_blocking_playback_files():
    class FakeClient:
        def synthesize(self, text: str, **_kwargs) -> bytes:
            return text.encode("utf-8")

    class CapturingPlatform(FakePlatform):
        def play_audio_file(self, path: Path, *, block: bool = True) -> None:
            self.played.append((path, block))
            assert path.exists()

    speaker = object.__new__(ApiSpeaker)
    speaker.name = "fake"
    speaker._client = FakeClient()
    speaker.model = "fake-model"
    speaker.voice = "fake-voice"
    speaker.platform = CapturingPlatform()

    speaker.speak("First.")
    speaker.speak("Second.")

    paths = [path for path, _block in speaker.platform.played]
    assert len(set(paths)) == 2
    assert all(not path.exists() for path in paths)


@pytest.mark.parametrize("speaker_kind", ["edge", "api"])
@pytest.mark.parametrize("playback_fails", [False, True])
def test_nonblocking_playback_cleans_file_after_player_finishes(
    speaker_kind: str, playback_fails: bool, monkeypatch, caplog
):
    import threading

    platform = GatedPlatform(fail=playback_fails)
    if speaker_kind == "edge":
        speaker = make_edge_speaker(platform)  # type: ignore[arg-type]
    else:
        class FakeClient:
            def synthesize(self, text: str, **_kwargs) -> bytes:
                return text.encode("utf-8")

        speaker = object.__new__(ApiSpeaker)
        speaker.name = "fake"
        speaker._client = FakeClient()
        speaker.model = "fake-model"
        speaker.voice = "fake-voice"
        speaker.platform = platform

    cleanup_finished = threading.Event()
    remove_audio_path = tts._remove_audio_path

    def track_cleanup(path: Path) -> None:
        remove_audio_path(path)
        cleanup_finished.set()

    monkeypatch.setattr(tts, "_remove_audio_path", track_cleanup)
    speak_returned = threading.Event()
    speak_errors: list[Exception] = []

    def call_nonblocking_speak() -> None:
        try:
            speaker.speak("Non-blocking sentence.", block=False)
        except Exception as exc:
            speak_errors.append(exc)
        finally:
            speak_returned.set()

    caller = threading.Thread(target=call_nonblocking_speak, daemon=True)
    caller.start()
    try:
        assert platform.started.wait(timeout=2)
        assert speak_returned.wait(timeout=2), "block=False did not return promptly"
        assert platform.path is not None and platform.path.exists()
    finally:
        platform.finish.set()

    assert platform.returned.wait(timeout=2)
    assert cleanup_finished.wait(timeout=2)
    caller.join(timeout=2)
    assert not caller.is_alive()
    assert speak_errors == []
    assert platform.path is not None and not platform.path.exists()
    if playback_fails:
        assert "non-blocking playback failed" in caplog.text


def test_speaker_stop_waits_for_nonblocking_cleanup_without_waiting_for_audio_forever():
    import threading

    class StoppableGatedPlatform(GatedPlatform):
        def stop_audio(self) -> None:
            self.finish.set()

    platform = StoppableGatedPlatform()
    speaker = make_edge_speaker(platform)  # type: ignore[arg-type]
    speaker.speak("Stop during playback.", block=False)

    assert platform.started.wait(timeout=2)
    path = platform.path
    assert path is not None and path.exists()

    stopped = threading.Event()
    stopper = threading.Thread(target=lambda: (speaker.stop(), stopped.set()), daemon=True)
    stopper.start()
    try:
        assert stopped.wait(timeout=2), "speaker stop did not finish after playback stopped"
        assert platform.returned.is_set()
        assert not path.exists()
    finally:
        platform.finish.set()
        stopper.join(timeout=2)
    assert not stopper.is_alive()


def test_speaker_stop_uses_a_bounded_wait_when_platform_cannot_interrupt_playback(monkeypatch):
    import threading

    platform = GatedPlatform()
    speaker = make_edge_speaker(platform)  # type: ignore[arg-type]
    cleanup_finished = threading.Event()
    remove_audio_path = tts._remove_audio_path

    def track_cleanup(path: Path) -> None:
        remove_audio_path(path)
        cleanup_finished.set()

    monkeypatch.setattr(tts, "_remove_audio_path", track_cleanup)
    speaker.speak("Uninterruptible playback.", block=False)
    assert platform.started.wait(timeout=2)
    path = platform.path
    assert path is not None and path.exists()

    stopped = threading.Event()
    stopper = threading.Thread(target=lambda: (speaker.stop(), stopped.set()), daemon=True)
    stopper.start()
    try:
        assert stopped.wait(timeout=2), "speaker stop waited indefinitely for playback"
        assert path.exists(), "audio was deleted while playback could still read it"
    finally:
        platform.finish.set()
        stopper.join(timeout=2)

    assert not stopper.is_alive()
    assert platform.returned.wait(timeout=2)
    assert cleanup_finished.wait(timeout=2)
    assert not path.exists()


class FakeBackup:
    name = "backup"

    def __init__(self) -> None:
        self.spoken: list[str] = []

    def speak(self, text: str, *, block: bool = True) -> None:
        self.spoken.append(text)

    def stop(self) -> None:
        return None


def test_primary_synthesis_failure_switches_to_backup_for_current_and_later_text():
    class FailingPrimary:
        name = "edge"

        def __init__(self) -> None:
            self.prepare_calls = 0

        def prepare(self, _text: str) -> object:
            self.prepare_calls += 1
            raise SpeechError("edge synthesis failed")

        def speak(self, text: str, *, block: bool = True) -> None:
            raise AssertionError("failed primary must not be used")

        def stop(self) -> None:
            return None

    primary = FailingPrimary()
    backup = FakeBackup()
    speaker = FallbackSpeaker(primary, backup)

    current = speaker.prepare("First.")
    speaker.play_prepared(current)
    later = speaker.prepare("Second.")
    speaker.play_prepared(later)

    assert primary.prepare_calls == 1
    assert backup.spoken == ["First.", "Second."]
    assert speaker.name == "backup"


def test_unexpected_primary_preparation_exception_uses_backup_for_current_and_later_text():
    class UnexpectedPreparationPrimary:
        name = "edge"

        def __init__(self) -> None:
            self.prepare_calls = 0

        def prepare(self, _text: str) -> object:
            self.prepare_calls += 1
            raise RuntimeError("unexpected preparation failure")

        def speak(self, _text: str, *, block: bool = True) -> None:
            raise AssertionError("primary should have switched to backup")

        def stop(self) -> None:
            return None

    primary = UnexpectedPreparationPrimary()
    backup = FakeBackup()
    speaker = FallbackSpeaker(primary, backup)

    speaker.play_prepared(speaker.prepare("First."))
    speaker.play_prepared(speaker.prepare("Second."))

    assert primary.prepare_calls == 1
    assert backup.spoken == ["First.", "Second."]
    assert speaker.name == "backup"


def test_primary_playback_failure_discards_audio_and_uses_backup():
    class FailingPlaybackPrimary:
        name = "edge"

        def __init__(self) -> None:
            self.discarded: list[object] = []

        def prepare(self, text: str) -> object:
            return f"prepared:{text}"

        def play_prepared(self, _prepared: object, *, block: bool = True) -> None:
            raise SpeechError("edge playback failed")

        def discard_prepared(self, prepared: object) -> None:
            self.discarded.append(prepared)

        def speak(self, _text: str, *, block: bool = True) -> None:
            raise AssertionError("prepared primary path expected")

        def stop(self) -> None:
            return None

    primary = FailingPlaybackPrimary()
    backup = FakeBackup()
    speaker = FallbackSpeaker(primary, backup)
    prepared = speaker.prepare("Current sentence.")

    speaker.play_prepared(prepared)

    assert primary.discarded == ["prepared:Current sentence."]
    assert backup.spoken == ["Current sentence."]
    assert speaker.name == "backup"


def test_unexpected_primary_playback_exception_discards_audio_and_uses_backup():
    class UnexpectedPlaybackPrimary:
        name = "edge"

        def __init__(self) -> None:
            self.discarded: list[object] = []

        def prepare(self, text: str) -> object:
            return f"prepared:{text}"

        def play_prepared(self, _prepared: object, *, block: bool = True) -> None:
            raise OSError("unexpected playback failure")

        def discard_prepared(self, prepared: object) -> None:
            self.discarded.append(prepared)

        def speak(self, _text: str, *, block: bool = True) -> None:
            raise AssertionError("prepared primary path expected")

        def stop(self) -> None:
            return None

    primary = UnexpectedPlaybackPrimary()
    backup = FakeBackup()
    speaker = FallbackSpeaker(primary, backup)
    prepared = speaker.prepare("Current sentence.")

    speaker.play_prepared(prepared)
    speaker.play_prepared(speaker.prepare("Later sentence."))

    assert primary.discarded == ["prepared:Current sentence."]
    assert backup.spoken == ["Current sentence.", "Later sentence."]
    assert speaker.name == "backup"


def test_fallback_state_is_safe_when_synthesis_overlaps_playback_failure():
    import threading

    class RacingPrimary:
        name = "edge"

        def __init__(self) -> None:
            self.preparing_next = threading.Event()
            self.finish_next = threading.Event()
            self.discarded: list[object] = []

        def prepare(self, text: str) -> object:
            if text == "Next.":
                self.preparing_next.set()
                assert self.finish_next.wait(timeout=2)
            return f"prepared:{text}"

        def play_prepared(self, prepared: object, *, block: bool = True) -> None:
            if prepared == "prepared:Current.":
                raise SpeechError("simulated current playback failure")

        def discard_prepared(self, prepared: object) -> None:
            self.discarded.append(prepared)

        def speak(self, text: str, *, block: bool = True) -> None:
            raise AssertionError(f"unexpected direct primary speech: {text}")

        def stop(self) -> None:
            return None

    primary = RacingPrimary()
    backup = FakeBackup()
    speaker = FallbackSpeaker(primary, backup)
    current = speaker.prepare("Current.")
    next_result: list[object] = []
    prepare_thread = threading.Thread(
        target=lambda: next_result.append(speaker.prepare("Next.")), daemon=True
    )
    prepare_thread.start()
    assert primary.preparing_next.wait(timeout=1)

    speaker.play_prepared(current)
    primary.finish_next.set()
    prepare_thread.join(timeout=2)
    assert not prepare_thread.is_alive()
    speaker.play_prepared(next_result[0])

    assert backup.spoken == ["Current.", "Next."]
    assert primary.discarded == ["prepared:Current.", "prepared:Next."]
    assert speaker.name == "backup"
