"""Tkinter desktop interface for OpenJarvis with text chat and speech output.

Run from the repository root with ``python -m openjarvis.gui``. This module is
deliberately separate from the CLI and supports text chat and queued TTS output.
"""

from __future__ import annotations

import os
import queue
import re
import threading
import tkinter as tk
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from tkinter import messagebox, simpledialog

from .agent.loop import Agent, AgentEvents
from .config import Settings
from .llm.openai_compatible import build_provider
from .speech.tts import build_speaker
from .tools.registry import default_registry


BG = "#07111f"
PANEL = "#0b192a"
PANEL_LIGHT = "#10233a"
PANEL_HOVER = "#142a43"
CYAN = "#29d9ff"
BLUE = "#398cff"
TEXT = "#e6f3ff"
MUTED = "#849bb3"
GREEN = "#52e0b1"
LINE = "#17314a"
FONT = "Segoe UI"
_TTS_REQUEST_DONE = object()
_TTS_SHUTDOWN = object()


class _GuiConfirmer:
    """Request a user decision through Tk's main-thread queue and wait for it."""

    def __init__(
        self,
        result_queue: queue.Queue[tuple[str, object]],
        pending_events: set[threading.Event],
        pending_lock: threading.Lock,
        closing_event: threading.Event,
    ) -> None:
        self.result_queue = result_queue
        self.pending_events = pending_events
        self.pending_lock = pending_lock
        self.closing_event = closing_event

    def confirm(self, title: str, detail: str) -> bool:
        if self.closing_event.is_set():
            return False

        decision_event = threading.Event()
        request = _ConfirmationRequest(title, detail, decision_event)
        with self.pending_lock:
            if self.closing_event.is_set():
                return False
            self.pending_events.add(decision_event)

        try:
            self.result_queue.put(("confirmation", request))
            while not decision_event.wait(timeout=0.1):
                if self.closing_event.is_set():
                    decision_event.set()
            return request.decision and not self.closing_event.is_set()
        finally:
            with self.pending_lock:
                self.pending_events.discard(decision_event)


@dataclass
class _ConfirmationRequest:
    """Thread-safe payload shared between the worker and Tk confirmation dialog."""

    title: str
    detail: str
    decision_event: threading.Event
    decision: bool = False


@dataclass
class _PreparedTTSJob:
    """One ordered sentence and its optional pre-synthesized audio payload."""

    text: str
    prepared: object | None = None
    uses_prepared_audio: bool = False
    error: Exception | None = None


class OpenJarvisGUI:
    """Build and manage the OpenJarvis desktop chat."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("OpenJarvis")
        self.root.geometry("1360x820")
        self.root.minsize(900, 600)
        self.root.configure(bg=BG)
        self.active_nav = "Chat"
        self.result_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self.tts_queue: queue.Queue[object] = queue.Queue()
        self.prepared_tts_queue: queue.Queue[object] = queue.Queue()
        self.tts_lookahead = threading.Semaphore(1)
        self.tts_queue_lock = threading.Lock()
        self.tts_shutdown_enqueued = False
        self.pending_speech_completions = 0
        self.pending_confirmation_events: set[threading.Event] = set()
        self.confirmation_lock = threading.Lock()
        self.closing_event = threading.Event()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.bind("<Destroy>", self._on_root_destroyed, add="+")
        self.processing = False
        self.agent_request_done = False
        self.speech_request_done = False
        self.agent: Agent | None = None
        self.agent_error: str | None = None
        self.speaker = None
        self.speaker_error: str | None = None
        self.streaming_response_text = ""
        self.streaming_response_label: tk.Label | None = None
        self.nav_buttons: dict[str, tk.Button] = {}
        self.history_panel: tk.Frame | None = None
        self.history_list_frame: tk.Frame | None = None

        try:
            self.settings = Settings.load()
            self.settings.override(provider="groq")
            self.settings.speech.tts_engine = "edge"
            self.settings.speech.tts_voice = "en-US-ChristopherNeural"
            self.settings.speech.tts_rate_pct = -8
            self.settings.speech.tts_pitch_pct = -5
            self.agent = Agent(
                settings=self.settings,
                provider=build_provider(self.settings, provider="groq"),
                registry=default_registry(),
                confirmer=_GuiConfirmer(
                    self.result_queue,
                    self.pending_confirmation_events,
                    self.confirmation_lock,
                    self.closing_event,
                ),
                events=AgentEvents(),
            )
        except Exception as exc:
            self.agent_error = self._safe_error_text(exc)

        if hasattr(self, "settings"):
            try:
                self.speaker = build_speaker(self.settings)
            except Exception as exc:
                self.speaker_error = self._safe_error_text(exc)

        self._build_layout()
        self._add_message(
            "assistant",
            "Systems online. Send a message to start a conversation with OpenJarvis.",
            "JARVIS  /  READY",
        )
        self.tts_prepare_worker = threading.Thread(
            target=self._tts_prepare_worker,
            name="OpenJarvis-TTS-Prepare",
            daemon=True,
        )
        self.tts_worker = threading.Thread(
            target=self._tts_worker,
            name="OpenJarvis-TTS",
            daemon=True,
        )
        self.tts_prepare_worker.start()
        self.tts_worker.start()
        self.root.after(100, self._process_queue)

    @staticmethod
    def _safe_error_text(exc: Exception) -> str:
        """Format an error for chat while ensuring the Groq key is never shown."""
        message = str(exc) or exc.__class__.__name__
        api_key = os.environ.get("GROQ_API_KEY", "")
        if api_key:
            message = message.replace(api_key, "[redacted]")
        return f"{exc.__class__.__name__}: {message}"

    def _on_close(self) -> None:
        """Decline outstanding confirmations and unblock waiters before closing Tk."""
        self._release_confirmation_waiters()
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def _on_root_destroyed(self, event: tk.Event) -> None:
        """Also release waiters if Tk destroys the root outside the close button."""
        if event.widget is self.root:
            self._release_confirmation_waiters()

    def _release_confirmation_waiters(self) -> None:
        """Mark shutdown, wake confirmation waiters, and stop the TTS consumer."""
        if self.closing_event.is_set():
            return
        self.closing_event.set()
        with self.confirmation_lock:
            pending = tuple(self.pending_confirmation_events)
        for decision_event in pending:
            decision_event.set()
        with self.tts_queue_lock:
            if not self.tts_shutdown_enqueued:
                completion_markers = 0
                while True:
                    try:
                        item = self.tts_queue.get_nowait()
                    except queue.Empty:
                        break
                    if item is _TTS_REQUEST_DONE:
                        completion_markers += 1
                for _ in range(completion_markers):
                    self.tts_queue.put_nowait(_TTS_REQUEST_DONE)
                self.tts_queue.put_nowait(_TTS_SHUTDOWN)
                self.tts_shutdown_enqueued = True
        if self.speaker is not None:
            threading.Thread(
                target=self._stop_speaker_safely,
                name="OpenJarvis-TTS-Stop",
                daemon=True,
            ).start()

    def _stop_speaker_safely(self) -> None:
        """Attempt to stop current audio outside Tk's main thread."""
        try:
            if self.speaker is not None:
                self.speaker.stop()
        except Exception:
            pass

    def _show_confirmation_dialog(self, request: _ConfirmationRequest) -> None:
        """Present an explicit approve/decline dialog on Tk's main thread."""
        if self.closing_event.is_set():
            self._resolve_confirmation(request, False)
            return

        dialog: tk.Toplevel | None = None

        def finish(approved: bool) -> None:
            if request.decision_event.is_set():
                return
            self._resolve_confirmation(
                request, approved and not self.closing_event.is_set()
            )
            if dialog is not None:
                try:
                    dialog.grab_release()
                    dialog.destroy()
                except tk.TclError:
                    pass

        try:
            dialog = tk.Toplevel(self.root)
            dialog.title("Confirm tool action")
            dialog.transient(self.root)
            dialog.resizable(False, False)
            dialog.configure(bg=PANEL, padx=18, pady=16)
            dialog.protocol("WM_DELETE_WINDOW", lambda: finish(False))
            dialog.bind("<Escape>", lambda _event: finish(False))

            tk.Label(dialog, text="APPROVAL REQUIRED", bg=PANEL, fg=CYAN,
                     font=(FONT, 9, "bold")).pack(anchor="w", pady=(0, 10))
            tk.Label(dialog, text=request.title, bg=PANEL, fg=TEXT,
                     justify="left", wraplength=460, font=(FONT, 12, "bold")).pack(
                         anchor="w", fill="x", pady=(0, 8)
                     )
            tk.Label(dialog, text=request.detail, bg=PANEL, fg=MUTED,
                     justify="left", anchor="w", wraplength=460,
                     font=(FONT, 10)).pack(anchor="w", fill="x")

            buttons = tk.Frame(dialog, bg=PANEL)
            buttons.pack(fill="x", pady=(18, 0))
            tk.Button(
                buttons, text="DECLINE", command=lambda: finish(False),
                bg=PANEL_LIGHT, fg=TEXT, activebackground=PANEL_HOVER,
                activeforeground=TEXT, relief="flat", bd=0, padx=18, pady=8,
                font=(FONT, 9, "bold"), cursor="hand2",
            ).pack(side="right", padx=(8, 0))
            tk.Button(
                buttons, text="APPROVE", command=lambda: finish(True),
                bg=BLUE, fg="white", activebackground=CYAN,
                activeforeground=BG, relief="flat", bd=0, padx=18, pady=8,
                font=(FONT, 9, "bold"), cursor="hand2",
            ).pack(side="right")

            dialog.update_idletasks()
            x = self.root.winfo_rootx() + (self.root.winfo_width() - dialog.winfo_width()) // 2
            y = self.root.winfo_rooty() + (self.root.winfo_height() - dialog.winfo_height()) // 2
            dialog.geometry(f"+{max(0, x)}+{max(0, y)}")
            dialog.grab_set()
            dialog.focus_set()
        except Exception as exc:
            finish(False)
            if dialog is not None:
                try:
                    dialog.destroy()
                except tk.TclError:
                    pass
            if not self.closing_event.is_set():
                self._add_message(
                    "assistant",
                    f"Confirmation dialog failed; action declined: {self._safe_error_text(exc)}",
                )

    def _resolve_confirmation(self, request: _ConfirmationRequest, approved: bool) -> None:
        """Store the decision and release the worker waiting on its Event."""
        if request.decision_event.is_set():
            return
        request.decision = approved and not self.closing_event.is_set()
        with self.confirmation_lock:
            self.pending_confirmation_events.discard(request.decision_event)
        request.decision_event.set()

    def _build_layout(self) -> None:
        """Create the three responsive columns and their main panels."""
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(0, minsize=190, weight=0)
        self.root.grid_columnconfigure(1, minsize=420, weight=1)
        self.root.grid_columnconfigure(2, minsize=240, weight=0)

        self._build_sidebar()
        self._build_chat_panel()
        self._build_status_panel()

    def _build_sidebar(self) -> None:
        sidebar = tk.Frame(self.root, bg=PANEL, padx=18, pady=24)
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_rowconfigure(6, weight=1)

        brand = tk.Frame(sidebar, bg=PANEL)
        brand.pack(fill="x", pady=(2, 38))
        mark = tk.Canvas(brand, width=38, height=38, bg=PANEL, highlightthickness=0)
        mark.pack(side="left", padx=(0, 10))
        mark.create_oval(4, 4, 34, 34, outline=CYAN, width=2)
        mark.create_oval(12, 12, 26, 26, fill=BLUE, outline="")
        tk.Label(brand, text="OPEN", bg=PANEL, fg=TEXT, font=(FONT, 12, "bold")).pack(
            anchor="w", pady=(2, 0)
        )
        tk.Label(brand, text="JARVIS", bg=PANEL, fg=CYAN, font=(FONT, 10, "bold")).pack(
            anchor="w"
        )

        tk.Label(
            sidebar, text="WORKSPACE", bg=PANEL, fg=MUTED, font=(FONT, 8, "bold")
        ).pack(anchor="w", pady=(0, 10))
        for label, icon in (("Chat", "◈"), ("History", "◷"), ("Settings", "⚙")):
            self._nav_button(sidebar, label, icon)

        tk.Frame(sidebar, bg=LINE, height=1).pack(fill="x", pady=22)
        tk.Label(sidebar, text="SESSION", bg=PANEL, fg=MUTED, font=(FONT, 8, "bold")).pack(
            anchor="w", pady=(0, 10)
        )
        session_text = "GROQ PROVIDER\nConnection on request"
        tk.Label(
            sidebar,
            text=session_text,
            justify="left",
            bg=PANEL,
            fg=MUTED,
            font=(FONT, 9),
        ).pack(anchor="w")

        profile = tk.Frame(sidebar, bg=PANEL_LIGHT, padx=10, pady=10)
        profile.pack(side="bottom", fill="x")
        tk.Label(profile, text="JD", bg="#173954", fg=CYAN, width=3, height=1,
                 font=(FONT, 10, "bold")).pack(side="left", padx=(0, 9))
        tk.Label(profile, text="Local user\nDesktop session", bg=PANEL_LIGHT, fg=TEXT,
                 justify="left", font=(FONT, 9)).pack(side="left")

    def _nav_button(self, parent: tk.Widget, label: str, icon: str) -> None:
        button = tk.Button(
            parent,
            text=f"{icon}   {label}",
            command=lambda: self._select_nav(label),
            anchor="w",
            relief="flat",
            bd=0,
            padx=12,
            pady=10,
            bg=PANEL_LIGHT if label == self.active_nav else PANEL,
            fg=CYAN if label == self.active_nav else MUTED,
            activebackground=PANEL_HOVER,
            activeforeground=TEXT,
            font=(FONT, 10, "bold" if label == self.active_nav else "normal"),
            cursor="hand2",
        )
        button.pack(fill="x", pady=2)
        self.nav_buttons[label] = button

    def _select_nav(self, label: str) -> None:
        """Select Chat or display the saved-conversations view."""
        self.active_nav = label
        for name, button in self.nav_buttons.items():
            selected = name == label
            button.configure(
                bg=PANEL_LIGHT if selected else PANEL,
                fg=CYAN if selected else MUTED,
                font=(FONT, 10, "bold" if selected else "normal"),
            )
        if label == "History":
            self._show_history()
        else:
            self._show_chat()

    def _build_chat_panel(self) -> None:
        main = tk.Frame(self.root, bg=BG, padx=24, pady=20)
        self.main_panel = main
        main.grid(row=0, column=1, sticky="nsew")
        main.grid_rowconfigure(1, weight=1)
        main.grid_columnconfigure(0, weight=1)

        header = tk.Frame(main, bg=BG)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 18))
        self.view_title_label = tk.Label(
            header, text="Command Center", bg=BG, fg=TEXT, font=(FONT, 19, "bold")
        )
        self.view_title_label.pack(side="left")
        self.view_section_label = tk.Label(
            header, text="  /  CHAT", bg=BG, fg=CYAN, font=(FONT, 9, "bold")
        )
        self.view_section_label.pack(side="left", pady=(7, 0))
        tk.Label(header, text="●  ALL SYSTEMS NOMINAL", bg=BG, fg=GREEN,
                 font=(FONT, 8, "bold")).pack(side="right", pady=(7, 0))
        self.new_chat_button = tk.Button(
            header,
            text="NEW CHAT",
            command=self._new_conversation,
            bg=PANEL_LIGHT,
            fg=CYAN,
            activebackground=PANEL_HOVER,
            activeforeground=TEXT,
            relief="flat",
            bd=0,
            padx=12,
            pady=7,
            font=(FONT, 8, "bold"),
            cursor="hand2",
        )
        self.new_chat_button.pack(side="right", padx=(0, 12), pady=(2, 0))

        self.chat_card = tk.Frame(main, bg=PANEL, highlightbackground=LINE, highlightthickness=1)
        self.chat_card.grid(row=1, column=0, sticky="nsew")
        self.chat_card.grid_rowconfigure(0, weight=1)
        self.chat_card.grid_columnconfigure(0, weight=1)

        self.chat_canvas = tk.Canvas(self.chat_card, bg=PANEL, highlightthickness=0, bd=0)
        scrollbar = tk.Scrollbar(self.chat_card, orient="vertical", command=self.chat_canvas.yview,
                                 bg=PANEL, troughcolor=PANEL)
        self.chat_canvas.configure(yscrollcommand=scrollbar.set)
        self.chat_canvas.grid(row=0, column=0, sticky="nsew", padx=(12, 0), pady=12)
        scrollbar.grid(row=0, column=1, sticky="ns", pady=12, padx=(0, 6))
        self.message_frame = tk.Frame(self.chat_canvas, bg=PANEL)
        self.message_window = self.chat_canvas.create_window(
            (0, 0), window=self.message_frame, anchor="nw"
        )
        self.message_frame.bind("<Configure>", self._update_scroll_region)
        self.chat_canvas.bind("<Configure>", self._resize_message_frame)
        self.chat_canvas.bind_all("<MouseWheel>", self._scroll_chat)

        self.composer = tk.Frame(main, bg=PANEL, padx=12, pady=10,
                                 highlightbackground=LINE, highlightthickness=1)
        self.composer.grid(row=2, column=0, sticky="ew", pady=(14, 0))
        self.composer.grid_columnconfigure(0, weight=1)
        self.input_var = tk.StringVar()
        self.input = tk.Entry(
            self.composer, textvariable=self.input_var, bg=PANEL, fg=TEXT,
            insertbackground=CYAN, relief="flat", bd=0, font=(FONT, 11),
        )
        self.input.grid(row=0, column=0, sticky="ew", ipady=7, padx=(4, 12))
        self.input.insert(0, "Type a message to Jarvis...")
        self.input.configure(fg=MUTED)
        self.input.bind("<FocusIn>", self._clear_placeholder)
        self.input.bind("<Return>", self._send_from_keyboard)
        self.send_button = tk.Button(
            self.composer, text="SEND  ➤", command=self._send_message,
            bg=BLUE, fg="white", activebackground=CYAN, activeforeground=BG,
            relief="flat", bd=0, padx=16, pady=8, font=(FONT, 9, "bold"),
            cursor="hand2",
        )
        self.send_button.grid(row=0, column=1)
        self.chat_footer = tk.Label(
            main, text="Enter to send   ·   Groq AI", bg=BG, fg=MUTED, font=(FONT, 8)
        )
        self.chat_footer.grid(row=3, column=0, sticky="e", pady=(7, 0))

    def _show_chat(self) -> None:
        if self.history_panel is not None:
            self.history_panel.grid_remove()
        self.chat_card.grid()
        self.composer.grid()
        self.chat_footer.grid()
        self.view_title_label.configure(text="Command Center")
        self.view_section_label.configure(text="  /  CHAT")

    def _show_history(self) -> None:
        self.chat_card.grid_remove()
        self.composer.grid_remove()
        self.chat_footer.grid_remove()
        self.view_title_label.configure(text="Conversations")
        self.view_section_label.configure(text="  /  HISTORY")
        if self.history_panel is None:
            self._build_history_panel()
        self.history_panel.grid(row=1, column=0, rowspan=3, sticky="nsew")
        self._refresh_history_list()

    def _build_history_panel(self) -> None:
        panel = tk.Frame(
            self.main_panel,
            bg=PANEL,
            padx=16,
            pady=14,
            highlightbackground=LINE,
            highlightthickness=1,
        )
        self.history_panel = panel
        panel.grid_rowconfigure(1, weight=1)
        panel.grid_columnconfigure(0, weight=1)

        heading = tk.Frame(panel, bg=PANEL)
        heading.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        tk.Label(
            heading, text="SAVED CONVERSATIONS", bg=PANEL, fg=CYAN,
            font=(FONT, 9, "bold"),
        ).pack(side="left")
        tk.Button(
            heading,
            text="REFRESH",
            command=self._refresh_history_list,
            bg=PANEL_LIGHT,
            fg=TEXT,
            activebackground=PANEL_HOVER,
            activeforeground=TEXT,
            relief="flat",
            bd=0,
            padx=10,
            pady=6,
            font=(FONT, 8, "bold"),
            cursor="hand2",
        ).pack(side="right")

        list_host = tk.Frame(panel, bg=PANEL)
        list_host.grid(row=1, column=0, sticky="nsew")
        list_host.grid_rowconfigure(0, weight=1)
        list_host.grid_columnconfigure(0, weight=1)
        canvas = tk.Canvas(list_host, bg=PANEL, highlightthickness=0)
        scrollbar = tk.Scrollbar(list_host, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.history_list_frame = tk.Frame(canvas, bg=PANEL)
        list_window = canvas.create_window((0, 0), window=self.history_list_frame, anchor="nw")
        self.history_list_frame.bind(
            "<Configure>",
            lambda _event: canvas.configure(scrollregion=canvas.bbox("all")),
        )
        canvas.bind(
            "<Configure>", lambda event: canvas.itemconfigure(list_window, width=event.width)
        )

        tk.Button(
            panel,
            text="＋  NEW CONVERSATION",
            command=self._new_conversation,
            bg=BLUE,
            fg="white",
            activebackground=CYAN,
            activeforeground=BG,
            relief="flat",
            bd=0,
            padx=14,
            pady=9,
            font=(FONT, 9, "bold"),
            cursor="hand2",
        ).grid(row=2, column=0, sticky="ew", pady=(10, 0))

    def _refresh_history_list(self) -> None:
        if self.history_list_frame is None:
            return
        for child in self.history_list_frame.winfo_children():
            child.destroy()
        if self.agent is None:
            tk.Label(
                self.history_list_frame,
                text="Conversation storage is unavailable.",
                bg=PANEL,
                fg=MUTED,
                font=(FONT, 10),
            ).pack(anchor="w", padx=8, pady=12)
            return
        conversations = self.agent.list_conversations()
        if not conversations:
            tk.Label(
                self.history_list_frame,
                text="No saved conversations yet.",
                bg=PANEL,
                fg=MUTED,
                font=(FONT, 10),
            ).pack(anchor="w", padx=8, pady=12)
            return
        for conversation in conversations:
            row = tk.Frame(
                self.history_list_frame,
                bg=PANEL_LIGHT,
                padx=12,
                pady=10,
                highlightbackground=LINE,
                highlightthickness=1,
            )
            row.pack(fill="x", pady=5)
            details = tk.Frame(row, bg=PANEL_LIGHT)
            details.pack(side="left", fill="x", expand=True)
            tk.Label(
                details,
                text=conversation.title,
                bg=PANEL_LIGHT,
                fg=TEXT,
                anchor="w",
                font=(FONT, 10, "bold"),
            ).pack(fill="x")
            tk.Label(
                details,
                text=(
                    f"{self._display_timestamp(conversation.updated_at)}  ·  "
                    f"{conversation.message_count} messages"
                ),
                bg=PANEL_LIGHT,
                fg=MUTED,
                anchor="w",
                font=(FONT, 8),
            ).pack(fill="x", pady=(4, 0))
            actions = tk.Frame(row, bg=PANEL_LIGHT)
            actions.pack(side="right", padx=(10, 0))
            self._history_action(
                actions, "OPEN", lambda cid=conversation.id: self._open_conversation(cid), CYAN
            ).pack(side="left", padx=3)
            self._history_action(
                actions, "RENAME", lambda cid=conversation.id: self._rename_conversation(cid)
            ).pack(side="left", padx=3)
            self._history_action(
                actions,
                "DELETE",
                lambda cid=conversation.id: self._delete_conversation(cid),
                "#ff8290",
            ).pack(side="left", padx=3)

    @staticmethod
    def _history_action(
        parent: tk.Widget,
        label: str,
        command: Callable[[], None],
        foreground: str = TEXT,
    ) -> tk.Button:
        return tk.Button(
            parent,
            text=label,
            command=command,
            bg=PANEL,
            fg=foreground,
            activebackground=PANEL_HOVER,
            activeforeground=TEXT,
            relief="flat",
            bd=0,
            padx=8,
            pady=6,
            font=(FONT, 7, "bold"),
            cursor="hand2",
        )

    def _open_conversation(self, conversation_id: str) -> None:
        if self.processing:
            messagebox.showinfo("Request in progress", "Wait for the current response to finish.")
            return
        if self.agent is None or not self.agent.load_conversation(conversation_id):
            messagebox.showerror(
                "Conversation unavailable", "This conversation could not be opened."
            )
            self._refresh_history_list()
            return
        self._clear_chat_messages()
        for entry in self.agent.conversation_messages(conversation_id):
            message = entry.message
            if message.role == "user":
                self._add_message(
                    "user", message.content or "", self._display_timestamp(entry.created_at)
                )
            elif message.role == "assistant" and message.content:
                self._add_message(
                    "assistant", message.content, self._display_timestamp(entry.created_at)
                )
        self.streaming_response_label = None
        self.streaming_response_text = ""
        self._select_nav("Chat")

    @staticmethod
    def _display_timestamp(timestamp: str) -> str:
        try:
            return (
                datetime.strptime(timestamp, "%Y-%m-%d %H:%M:%S")
                .replace(tzinfo=timezone.utc)
                .astimezone()
                .strftime("%b %d, %Y %H:%M")
            )
        except ValueError:
            return timestamp

    def _rename_conversation(self, conversation_id: str) -> None:
        if self.processing:
            messagebox.showinfo("Request in progress", "Wait for the current response to finish.")
            return
        if self.agent is None:
            return
        existing = next(
            (item for item in self.agent.list_conversations() if item.id == conversation_id),
            None,
        )
        if existing is None:
            self._refresh_history_list()
            return
        title = simpledialog.askstring(
            "Rename conversation",
            "Conversation name:",
            initialvalue=existing.title,
            parent=self.root,
        )
        if title is None:
            return
        try:
            if not self.agent.rename_conversation(conversation_id, title):
                messagebox.showerror("Rename failed", "This conversation no longer exists.")
        except ValueError as exc:
            messagebox.showerror("Rename failed", str(exc))
        self._refresh_history_list()

    def _delete_conversation(self, conversation_id: str) -> None:
        if self.processing:
            messagebox.showinfo("Request in progress", "Wait for the current response to finish.")
            return
        if self.agent is None:
            return
        if not messagebox.askyesno(
            "Delete conversation",
            "Delete this saved conversation and all of its messages? This cannot be undone.",
            parent=self.root,
        ):
            return
        was_active = self.agent.conversation_id == conversation_id
        if not self.agent.delete_conversation(conversation_id):
            messagebox.showerror("Delete failed", "This conversation no longer exists.")
            self._refresh_history_list()
            return
        if was_active:
            self._new_conversation(show_welcome=True, create_agent_conversation=False)
        else:
            self._refresh_history_list()

    def _new_conversation(
        self, show_welcome: bool = True, *, create_agent_conversation: bool = True
    ) -> None:
        if self.processing:
            messagebox.showinfo("Request in progress", "Wait for the current response to finish.")
            return
        if self.agent is not None and create_agent_conversation:
            self.agent.start_new_conversation()
        self._refresh_history_list()
        self._clear_chat_messages()
        self.streaming_response_label = None
        self.streaming_response_text = ""
        self._select_nav("Chat")
        if show_welcome:
            self._add_message(
                "assistant",
                "Systems online. Send a message to start a conversation with OpenJarvis.",
                "JARVIS  /  READY",
            )

    def _clear_chat_messages(self) -> None:
        for child in self.message_frame.winfo_children():
            child.destroy()

    def _build_status_panel(self) -> None:
        side = tk.Frame(self.root, bg=PANEL, padx=18, pady=24)
        side.grid(row=0, column=2, sticky="nsew")
        tk.Label(side, text="SYSTEM STATUS", bg=PANEL, fg=TEXT,
                 font=(FONT, 10, "bold")).pack(anchor="w")
        tk.Label(side, text="LIVE OVERVIEW", bg=PANEL, fg=MUTED,
                 font=(FONT, 8, "bold")).pack(anchor="w", pady=(3, 14))

        self.visualizer = tk.Canvas(side, height=190, bg=PANEL, highlightthickness=0)
        self.visualizer.pack(fill="x", pady=(0, 12))
        self.visualizer.bind("<Configure>", self._draw_visualizer)
        self._draw_visualizer()

        tk.Label(side, text="JARVIS CORE", bg=PANEL, fg=CYAN,
                 font=(FONT, 8, "bold")).pack(pady=(0, 14))
        self._status_row(side, "Application", "READY", GREEN)
        backend_state = "GROQ CONFIGURED" if self.agent else "CONFIG NEEDED"
        backend_color = GREEN if self.agent else MUTED
        self._status_row(side, "AI backend", backend_state, backend_color)
        self._status_row(side, "Microphone", "DISABLED", MUTED)
        self.audio_status_label = self._status_row(side, "Audio output", "IDLE", MUTED)

        tk.Frame(side, bg=LINE, height=1).pack(fill="x", pady=20)
        tk.Label(side, text="SESSION ACTIVITY", bg=PANEL, fg=TEXT,
                 font=(FONT, 9, "bold")).pack(anchor="w", pady=(0, 12))
        tk.Label(side, text="◉   Desktop UI initialized", bg=PANEL, fg=MUTED,
                 font=(FONT, 9), anchor="w").pack(fill="x", pady=4)
        tk.Label(side, text="◉   Awaiting local input", bg=PANEL, fg=MUTED,
                 font=(FONT, 9), anchor="w").pack(fill="x", pady=4)

        version = tk.Frame(side, bg=PANEL_LIGHT, padx=11, pady=10)
        version.pack(side="bottom", fill="x")
        tk.Label(version, text="OPENJARVIS  ·  V1", bg=PANEL_LIGHT, fg=CYAN,
                 font=(FONT, 8, "bold")).pack(anchor="w")
        tk.Label(version, text="Interface preview", bg=PANEL_LIGHT, fg=MUTED,
                 font=(FONT, 8)).pack(anchor="w", pady=(3, 0))

    def _status_row(
        self, parent: tk.Widget, name: str, state: str, color: str
    ) -> tk.Label:
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", pady=5)
        tk.Label(row, text=name, bg=PANEL, fg=MUTED, font=(FONT, 9)).pack(side="left")
        state_label = tk.Label(row, text=state, bg=PANEL, fg=color, font=(FONT, 7, "bold"))
        state_label.pack(side="right")
        return state_label

    def _draw_visualizer(self, _event: tk.Event | None = None) -> None:
        """Draw the placeholder orb and concentric rings at the current canvas size."""
        canvas = self.visualizer
        canvas.delete("all")
        width = max(canvas.winfo_width(), 180)
        height = max(canvas.winfo_height(), 150)
        cx, cy = width / 2, height / 2
        for radius, color, line_width in ((70, "#12344f", 1), (57, "#174a6b", 1), (43, "#1e7294", 1)):
            canvas.create_oval(cx-radius, cy-radius, cx+radius, cy+radius,
                               outline=color, width=line_width)
        canvas.create_oval(cx-31, cy-31, cx+31, cy+31,
                           fill="#10334e", outline=CYAN, width=2)
        canvas.create_oval(cx-19, cy-19, cx+19, cy+19,
                           fill=BLUE, outline="#93f0ff", width=1)
        canvas.create_oval(cx-8, cy-8, cx+8, cy+8, fill="#baf7ff", outline="")
        for dx, dy in ((-67, -13), (55, -43), (43, 57), (-48, 48)):
            canvas.create_oval(cx+dx-2, cy+dy-2, cx+dx+2, cy+dy+2,
                               fill=CYAN, outline="")

    def _update_scroll_region(self, _event: tk.Event | None = None) -> None:
        self.chat_canvas.configure(scrollregion=self.chat_canvas.bbox("all"))
        self.chat_canvas.yview_moveto(1.0)

    def _resize_message_frame(self, event: tk.Event) -> None:
        self.chat_canvas.itemconfigure(self.message_window, width=event.width)

    def _scroll_chat(self, event: tk.Event) -> None:
        if self.chat_canvas.winfo_exists():
            self.chat_canvas.yview_scroll(int(-event.delta / 120), "units")

    def _add_message(
        self, speaker: str, text: str, timestamp: str | None = None
    ) -> tk.Label:
        """Append a left or right aligned chat bubble to the scrollable message list."""
        is_user = speaker == "user"
        row = tk.Frame(self.message_frame, bg=PANEL)
        row.pack(fill="x", padx=12, pady=(8, 4))
        bubble = tk.Frame(
            row,
            bg="#102c47" if is_user else PANEL_LIGHT,
            padx=13,
            pady=10,
            highlightbackground="#1e6b91" if is_user else LINE,
            highlightthickness=1,
        )
        bubble.pack(side="right" if is_user else "left", anchor="e" if is_user else "w")
        bubble.bind("<Configure>", lambda event: None)
        tk.Label(
            bubble,
            text="YOU" if is_user else "JARVIS",
            bg=bubble.cget("bg"),
            fg=CYAN if is_user else BLUE,
            font=(FONT, 8, "bold"),
        ).pack(anchor="w", pady=(0, 5))
        message_label = tk.Label(
            bubble,
            text=text,
            bg=bubble.cget("bg"),
            fg=TEXT,
            justify="left",
            anchor="w",
            wraplength=480,
            font=(FONT, 10),
        )
        message_label.pack(anchor="w")
        tk.Label(
            bubble,
            text=timestamp or datetime.now().strftime("%H:%M"),
            bg=bubble.cget("bg"),
            fg=MUTED,
            font=(FONT, 7),
        ).pack(anchor="e", pady=(6, 0))
        return message_label

    def _clear_placeholder(self, _event: tk.Event) -> None:
        if self.input_var.get() == "Type a message to Jarvis...":
            self.input_var.set("")
            self.input.configure(fg=TEXT)

    def _send_from_keyboard(self, _event: tk.Event) -> str:
        self._send_message()
        return "break"

    def _send_message(self) -> None:
        """Submit one message to the persistent Agent on a background thread."""
        if self.processing:
            return
        message = self.input_var.get().strip()
        if not message or message == "Type a message to Jarvis...":
            return
        self._add_message("user", message)
        self.input_var.set("")
        if self.agent is None:
            self._add_message("assistant", f"Unable to start the AI agent: {self.agent_error}")
            return

        self.streaming_response_text = ""
        self.streaming_response_label = None
        self.processing = True
        self.agent_request_done = False
        self.speech_request_done = False
        with self.tts_queue_lock:
            self.pending_speech_completions += 1
        self.send_button.configure(state=tk.DISABLED, text="WORKING...")
        self.new_chat_button.configure(state=tk.DISABLED)
        worker = threading.Thread(target=self._ask_agent, args=(message,), daemon=True)
        worker.start()

    def _ask_agent(self, message: str) -> None:
        """Stream text and queue complete sentences for the dedicated TTS worker."""
        speech_buffer = ""
        speaker_available = self.speaker is not None

        def on_text(delta: str) -> None:
            nonlocal speech_buffer
            self.result_queue.put(("delta", delta))
            if self.speaker is None or self.closing_event.is_set():
                return

            speech_buffer += delta
            sentences = re.split(r"(?<=[.!?])\s+", speech_buffer)
            speech_buffer = sentences.pop()
            for sentence in sentences:
                sentence = sentence.strip()
                if not sentence:
                    continue
                self._enqueue_tts_item(sentence)

        succeeded = False
        try:
            if self.agent is None:
                raise RuntimeError("The AI agent is not configured.")
            self.agent.ask_streaming(message, on_text)
            succeeded = True
        except Exception as exc:
            self.result_queue.put(("error", self._safe_error_text(exc)))
        if succeeded and speaker_available and speech_buffer.strip():
            self._enqueue_tts_item(speech_buffer.strip())
        elif succeeded and not speaker_available:
            detail = self.speaker_error or "The configured speaker is unavailable."
            self.result_queue.put(("tts_error", detail))
        self._enqueue_tts_item(_TTS_REQUEST_DONE)
        self.result_queue.put(("agent_done", ""))

    def _enqueue_tts_item(self, item: object) -> bool:
        """Queue speech while coordinating safely with application shutdown."""
        with self.tts_queue_lock:
            if self.closing_event.is_set() or self.tts_shutdown_enqueued:
                return False
            self.tts_queue.put_nowait(item)
            return True

    def _tts_prepare_worker(self) -> None:
        """Synthesize at most one sentence ahead and forward jobs in order."""
        while True:
            try:
                item = self.tts_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if item is _TTS_SHUTDOWN:
                self.prepared_tts_queue.put(_TTS_SHUTDOWN)
                return
            if item is _TTS_REQUEST_DONE:
                self.prepared_tts_queue.put(_TTS_REQUEST_DONE)
                continue
            if not isinstance(item, str) or not item.strip():
                continue

            acquired = False
            while not self.closing_event.is_set():
                if self.tts_lookahead.acquire(timeout=0.1):
                    acquired = True
                    break
            if not acquired or self.closing_event.is_set():
                continue

            job = _PreparedTTSJob(item)
            prepare = getattr(self.speaker, "prepare", None)
            play_prepared = getattr(self.speaker, "play_prepared", None)
            if callable(prepare) and callable(play_prepared):
                job.uses_prepared_audio = True
                try:
                    job.prepared = prepare(item)
                except Exception as exc:
                    job.error = exc

            with self.tts_queue_lock:
                shutting_down = self.closing_event.is_set()
                if not shutting_down:
                    self.prepared_tts_queue.put(job)
            if shutting_down:
                self._discard_tts_job(job)

    def _discard_tts_job(self, job: _PreparedTTSJob) -> None:
        """Release prepared audio without starting playback."""
        if not job.uses_prepared_audio or job.prepared is None:
            return
        discard = getattr(self.speaker, "discard_prepared", None)
        if callable(discard):
            try:
                discard(job.prepared)
            except Exception as exc:
                if not self.closing_event.is_set():
                    self.result_queue.put(("tts_error", self._safe_error_text(exc)))

    def _tts_worker(self) -> None:
        """Play prepared jobs sequentially and preserve request completion order."""
        speech_failed = False
        while True:
            item = self.prepared_tts_queue.get()
            if item is _TTS_SHUTDOWN:
                if self.closing_event.is_set():
                    with self.tts_queue_lock:
                        pending = self.pending_speech_completions
                        self.pending_speech_completions = 0
                    for _ in range(pending):
                        self.result_queue.put(("speech_done", ""))
                return
            if item is _TTS_REQUEST_DONE:
                with self.tts_queue_lock:
                    if self.pending_speech_completions:
                        self.pending_speech_completions -= 1
                    self.result_queue.put(("speech_done", ""))
                speech_failed = False
                continue
            if not isinstance(item, _PreparedTTSJob):
                continue

            # Taking the current job authorizes preparation of one next job
            # while this one is being played.
            self.tts_lookahead.release()
            if self.closing_event.is_set() or speech_failed:
                self._discard_tts_job(item)
                continue
            if item.error is not None:
                speech_failed = True
                self.result_queue.put(
                    ("tts_error", self._safe_error_text(item.error))
                )
                continue
            if self.speaker is None:
                continue

            self.result_queue.put(("speaking", ""))
            try:
                if item.uses_prepared_audio:
                    self.speaker.play_prepared(item.prepared, block=True)
                else:
                    self.speaker.speak(item.text, block=True)
            except Exception as exc:
                speech_failed = True
                if not self.closing_event.is_set():
                    self.result_queue.put(
                        ("tts_error", self._safe_error_text(exc))
                    )
            finally:
                self._discard_tts_job(item)

    def _finish_request_if_ready(self) -> None:
        """Re-enable chat only after both model streaming and queued speech finish."""
        if not (self.agent_request_done and self.speech_request_done):
            return
        self.audio_status_label.configure(text="IDLE", fg=MUTED)
        self.processing = False
        self.send_button.configure(state=tk.NORMAL, text="SEND  ➤")
        new_chat_button = getattr(self, "new_chat_button", None)
        if new_chat_button is not None:
            new_chat_button.configure(state=tk.NORMAL)
        self.input.focus_set()

    def _process_queue(self) -> None:
        """Apply worker results on Tk's main thread and continue polling the queue."""
        try:
            while True:
                kind, message = self.result_queue.get_nowait()
                if kind == "confirmation" and isinstance(message, _ConfirmationRequest):
                    self._show_confirmation_dialog(message)
                elif kind == "delta":
                    if self.streaming_response_label is None:
                        self.streaming_response_label = self._add_message("assistant", "")
                    self.streaming_response_text += str(message)
                    self.streaming_response_label.configure(text=self.streaming_response_text)
                elif kind == "error":
                    self._add_message("assistant", f"Request failed: {message}")
                elif kind == "speaking":
                    self.audio_status_label.configure(text="SPEAKING", fg=CYAN)
                elif kind == "tts_error":
                    self._add_message("assistant", f"Speech failed: {message}")
                elif kind == "agent_done":
                    self.agent_request_done = True
                    history_panel = getattr(self, "history_panel", None)
                    if history_panel is not None and history_panel.winfo_manager():
                        self._refresh_history_list()
                    self._finish_request_if_ready()
                elif kind == "speech_done":
                    self.speech_request_done = True
                    self._finish_request_if_ready()
        except queue.Empty:
            pass
        if not self.closing_event.is_set():
            try:
                self.root.after(100, self._process_queue)
            except tk.TclError:
                self._on_close()


def main() -> None:
    """Start the OpenJarvis desktop window."""
    root = tk.Tk()
    OpenJarvisGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
