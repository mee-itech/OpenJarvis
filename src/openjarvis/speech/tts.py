"""Text to speech.

Four engines behind one ``speak(text)`` call:

    edge   - Microsoft Edge's neural voices. Free, no API key, genuinely good. Needs a
             network round trip, so it is the default but not the fallback.
    system - pyttsx3 over SAPI5 / NSSpeech / espeak. Robotic, but works offline and
             always answers, which is why it is the fallback.
    openai - gpt-4o-mini-tts, if you are already paying for OpenAI.
    groq   - playai-tts.

Speaking blocks by default. That is deliberate: if the reply is still playing when the
microphone reopens, Jarvis transcribes itself and answers its own question.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ..config import DEFAULT_TTS_VOICES, Settings
from ..console import get_logger
from ..errors import SpeechError
from ..platforms import PlatformAdapter, get_adapter

log = get_logger("speech.tts")

_PLAYBACK_JOIN_TIMEOUT_SECONDS = 0.5
_playback_workers: dict[threading.Thread, PlatformAdapter] = {}
_playback_workers_lock = threading.Lock()


class Speaker(Protocol):
    name: str

    def speak(self, text: str, *, block: bool = True) -> None: ...

    def stop(self) -> None: ...


class PreparedSpeaker(Protocol):
    """Optional capability for separating speech synthesis from playback."""

    def prepare(self, text: str) -> object: ...

    def play_prepared(self, prepared: object, *, block: bool = True) -> None: ...

    def discard_prepared(self, prepared: object) -> None: ...


@dataclass(frozen=True)
class _PreparedAudio:
    text: str
    path: Path


@dataclass(frozen=True)
class _FallbackPrepared:
    text: str
    primary_prepared: object | None = None
    use_primary_prepared: bool = False
    use_backup: bool = False


def _new_audio_path(prefix: str) -> Path:
    """Reserve a unique audio path so simultaneous speakers cannot collide."""
    descriptor, filename = tempfile.mkstemp(prefix=prefix, suffix=".mp3")
    try:
        os.close(descriptor)
    except Exception:
        with contextlib.suppress(OSError):
            Path(filename).unlink(missing_ok=True)
        raise
    return Path(filename)


def _remove_audio_path(path: Path) -> None:
    path.unlink(missing_ok=True)


def _stop_audio_and_wait(platform: PlatformAdapter) -> None:
    """Stop playback and briefly wait for its cleanup worker to finish."""
    platform.stop_audio()
    current = threading.current_thread()
    with _playback_workers_lock:
        workers = [
            worker for worker, owner in _playback_workers.items()
            if owner is platform and worker is not current
        ]
    deadline = time.monotonic() + _PLAYBACK_JOIN_TIMEOUT_SECONDS
    for worker in workers:
        worker.join(max(0.0, deadline - time.monotonic()))


def _play_audio_file_and_cleanup(
    platform: PlatformAdapter, path: Path, *, block: bool, speaker_name: str
) -> None:
    """Play an audio file and delete it only after the player is finished.

    Platform adapters do not return a completion handle for non-blocking
    playback. Run their blocking mode on a daemon thread instead, which lets the
    public ``speak(block=False)`` call return promptly while the thread provides
    a reliable completion point for cleanup.
    """
    if block:
        try:
            platform.play_audio_file(path, block=True)
        finally:
            _remove_audio_path(path)
        return

    def play_and_cleanup() -> None:
        try:
            platform.play_audio_file(path, block=True)
        except Exception as exc:
            log.warning("%s non-blocking playback failed: %s", speaker_name, exc)
        finally:
            try:
                _remove_audio_path(path)
            except OSError as exc:
                log.warning("could not remove temporary %s audio %s: %s",
                            speaker_name, path, exc)
            finally:
                with _playback_workers_lock:
                    _playback_workers.pop(threading.current_thread(), None)

    worker = threading.Thread(
        target=play_and_cleanup,
        name=f"OpenJarvis-{speaker_name}-Playback",
        daemon=True,
    )
    with _playback_workers_lock:
        _playback_workers[worker] = platform
    try:
        worker.start()
    except Exception:
        with _playback_workers_lock:
            _playback_workers.pop(worker, None)
        _remove_audio_path(path)
        raise


class NullSpeaker:
    """Prints instead of speaking. Used by text mode and ``--no-speech``."""

    name = "none"

    def speak(self, text: str, *, block: bool = True) -> None:
        return None

    def stop(self) -> None:
        return None


class EdgeSpeaker:
    """Microsoft Edge neural voices via the edge-tts package."""

    name = "edge"

    def __init__(
        self,
        voice: str,
        rate_pct: int = 0,
        platform: PlatformAdapter | None = None,
        pitch_pct: int = 0,
    ):
        try:
            import edge_tts
        except ImportError as exc:
            raise SpeechError(
                f"edge-tts is not installed: {exc}",
                hint='Install the voice extras: pip install -e ".[voice]"',
            ) from exc
        self._edge = edge_tts
        self.voice = voice or DEFAULT_TTS_VOICES["edge"]
        # edge-tts wants a signed percentage string.
        self.rate = f"{rate_pct:+d}%"
        # edge-tts pitch is a signed number of hertz.
        self.pitch = f"{pitch_pct:+d}Hz"
        self.platform = platform or get_adapter()

    def speak(self, text: str, *, block: bool = True) -> None:
        if not text.strip():
            return
        prepared = self.prepare(text)
        try:
            _play_audio_file_and_cleanup(
                self.platform, prepared.path, block=block, speaker_name=self.name
            )
        except Exception as exc:
            raise SpeechError(f"edge-tts playback failed: {exc}") from exc

    def prepare(self, text: str) -> _PreparedAudio:
        """Synthesize text to a unique file without starting playback."""
        try:
            path = _new_audio_path("openjarvis_edge_tts_")
        except Exception as exc:
            raise SpeechError(f"edge-tts could not allocate audio: {exc}") from exc
        try:
            asyncio.run(self._synthesize(text, path))
        except Exception as exc:
            with contextlib.suppress(OSError):
                _remove_audio_path(path)
            raise SpeechError(f"edge-tts failed: {exc}") from exc
        return _PreparedAudio(text, path)

    def play_prepared(self, prepared: object, *, block: bool = True) -> None:
        if not isinstance(prepared, _PreparedAudio):
            raise TypeError("prepared audio was not created by EdgeSpeaker")
        try:
            _play_audio_file_and_cleanup(
                self.platform, prepared.path, block=block, speaker_name=self.name
            )
        except Exception as exc:
            raise SpeechError(f"edge-tts playback failed: {exc}") from exc

    def discard_prepared(self, prepared: object) -> None:
        if isinstance(prepared, _PreparedAudio):
            _remove_audio_path(prepared.path)

    async def _synthesize(self, text: str, path: Path) -> None:
        communicate = self._edge.Communicate(
            text, self.voice, rate=self.rate, pitch=self.pitch
        )
        await communicate.save(str(path))

    def stop(self) -> None:
        _stop_audio_and_wait(self.platform)


class SystemSpeaker:
    """Offline synthesis through pyttsx3."""

    name = "system"

    def __init__(self, voice: str = "", rate_wpm: int = 190) -> None:
        try:
            import pyttsx3
        except ImportError as exc:
            raise SpeechError(
                f"pyttsx3 is not installed: {exc}",
                hint='Install the voice extras: pip install -e ".[voice]"',
            ) from exc
        self._pyttsx3 = pyttsx3
        self._voice = voice
        self._rate = rate_wpm
        self._engine = self._make_engine()

    def _make_engine(self):  # type: ignore[no-untyped-def]
        engine = self._pyttsx3.init()
        engine.setProperty("rate", self._rate)
        if self._voice:
            for candidate in engine.getProperty("voices"):
                if self._voice.lower() in (candidate.name or "").lower():
                    engine.setProperty("voice", candidate.id)
                    break
        return engine

    def speak(self, text: str, *, block: bool = True) -> None:
        if not text.strip():
            return
        try:
            self._engine.say(text)
            self._engine.runAndWait()
        except RuntimeError:
            # pyttsx3's run loop can get wedged if a previous call was interrupted.
            log.debug("pyttsx3 run loop wedged, reinitialising")
            self._engine = self._make_engine()
            self._engine.say(text)
            self._engine.runAndWait()

    def stop(self) -> None:
        with contextlib.suppress(Exception):
            self._engine.stop()


class ApiSpeaker:
    """OpenAI- or Groq-hosted TTS."""

    def __init__(self, settings: Settings, provider: str) -> None:
        from ..llm.openai_compatible import build_audio_provider

        self.name = provider
        self.settings = settings
        self._client = build_audio_provider(settings, provider)
        self.model = settings.speech.resolved_tts_model()
        self.voice = settings.speech.resolved_tts_voice(provider)
        self.platform = get_adapter()

    def speak(self, text: str, *, block: bool = True) -> None:
        if not text.strip():
            return
        try:
            audio = self._client.synthesize(
                text, model=self.model, voice=self.voice, response_format="mp3"
            )
        except Exception as exc:
            raise SpeechError(f"{self.name} TTS failed: {exc}") from exc

        try:
            path = _new_audio_path(f"openjarvis_{self.name}_tts_")
        except Exception as exc:
            raise SpeechError(f"{self.name} TTS could not allocate audio: {exc}") from exc
        try:
            path.write_bytes(audio)
            _play_audio_file_and_cleanup(
                self.platform, path, block=block, speaker_name=self.name
            )
        except Exception as exc:
            with contextlib.suppress(OSError):
                _remove_audio_path(path)
            raise SpeechError(f"{self.name} TTS playback failed: {exc}") from exc

    def stop(self) -> None:
        _stop_audio_and_wait(self.platform)


class FallbackSpeaker:
    """Wraps a primary engine and swaps to a backup after it fails.

    Voice mode dies badly if the network drops mid-session, so the first failure is
    logged, spoken through the backup, and remembered - we do not retry the dead engine
    on every subsequent sentence.
    """

    def __init__(self, primary: Speaker, backup: Speaker) -> None:
        self._primary = primary
        self._backup = backup
        self._failed = False
        self._state_lock = threading.Lock()

    @property
    def name(self) -> str:
        with self._state_lock:
            failed = self._failed
        return self._backup.name if failed else self._primary.name

    def _mark_failed(self, exc: Exception) -> None:
        with self._state_lock:
            self._failed = True
        log.warning("%s TTS failed, switching to %s: %s",
                    self._primary.name, self._backup.name, exc)

    def speak(self, text: str, *, block: bool = True) -> None:
        with self._state_lock:
            failed = self._failed
        if not failed:
            try:
                self._primary.speak(text, block=block)
                return
            except Exception as exc:
                self._mark_failed(exc)
        self._backup.speak(text, block=block)

    def prepare(self, text: str) -> _FallbackPrepared:
        """Prepare primary audio when supported, without blocking fallback state."""
        with self._state_lock:
            failed = self._failed
        if failed:
            return _FallbackPrepared(text, use_backup=True)

        prepare = getattr(self._primary, "prepare", None)
        if not callable(prepare):
            return _FallbackPrepared(text)
        try:
            primary_prepared = prepare(text)
        except Exception as exc:
            self._mark_failed(exc)
            return _FallbackPrepared(text, use_backup=True)
        return _FallbackPrepared(
            text,
            primary_prepared=primary_prepared,
            use_primary_prepared=True,
        )

    def play_prepared(self, prepared: object, *, block: bool = True) -> None:
        if not isinstance(prepared, _FallbackPrepared):
            raise TypeError("prepared audio was not created by FallbackSpeaker")
        if prepared.use_backup:
            self._backup.speak(prepared.text, block=block)
            return
        if not prepared.use_primary_prepared:
            self.speak(prepared.text, block=block)
            return

        with self._state_lock:
            failed = self._failed
        if failed:
            self._discard_for_fallback(prepared)
            self._backup.speak(prepared.text, block=block)
            return

        play_prepared = getattr(self._primary, "play_prepared", None)
        if not callable(play_prepared):
            self._discard_for_fallback(prepared)
            self.speak(prepared.text, block=block)
            return
        try:
            play_prepared(prepared.primary_prepared, block=block)
        except Exception as exc:
            self._mark_failed(exc)
            self._discard_for_fallback(prepared)
            self._backup.speak(prepared.text, block=block)

    def _discard_for_fallback(self, prepared: _FallbackPrepared) -> None:
        try:
            self.discard_prepared(prepared)
        except Exception as exc:
            log.warning("could not remove failed prepared audio: %s", exc)

    def discard_prepared(self, prepared: object) -> None:
        if not isinstance(prepared, _FallbackPrepared):
            return
        if not prepared.use_primary_prepared:
            return
        discard = getattr(self._primary, "discard_prepared", None)
        if callable(discard):
            discard(prepared.primary_prepared)

    def stop(self) -> None:
        self._primary.stop()
        self._backup.stop()


def build_speaker(settings: Settings) -> Speaker:
    """Construct the configured engine, wrapped in its fallback where one is useful."""
    engine = settings.speech.tts_engine
    if engine == "none":
        return NullSpeaker()

    primary = _make(engine, settings)
    backup_name = settings.speech.tts_fallback
    if backup_name in (engine, "none"):
        return primary
    try:
        return FallbackSpeaker(primary, _make(backup_name, settings))
    except SpeechError as exc:
        log.debug("no TTS fallback available: %s", exc)
        return primary


def _make(engine: str, settings: Settings) -> Speaker:
    speech = settings.speech
    if engine == "edge":
        return EdgeSpeaker(
            speech.resolved_tts_voice("edge"),
            speech.tts_rate_pct,
            pitch_pct=speech.tts_pitch_pct,
        )
    if engine == "system":
        return SystemSpeaker(speech.resolved_tts_voice("system"), speech.tts_rate_wpm)
    if engine in ("openai", "groq"):
        return ApiSpeaker(settings, engine)
    return NullSpeaker()


async def list_edge_voices(prefix: str = "en-") -> list[tuple[str, str]]:
    """(short name, gender) for the Edge voices matching ``prefix``."""
    import edge_tts

    voices = await edge_tts.list_voices()
    return sorted(
        (v["ShortName"], v.get("Gender", ""))
        for v in voices
        if v["ShortName"].startswith(prefix)
    )
