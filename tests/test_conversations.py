"""SQLite conversation storage and Agent resume tests."""

from __future__ import annotations

import json

import pytest
from openjarvis import gui as gui_module
from openjarvis.agent.loop import Agent
from openjarvis.conversations import ConversationStore, ConversationSummary, StoredMessage
from openjarvis.llm.base import Completion, Message, ToolCall
from openjarvis.memory import MemoryStore
from openjarvis.tools.registry import default_registry


class ScriptedProvider:
    name = "fake"
    model = "fake-model"

    def __init__(self, *script):
        self.script = list(script)
        self.seen: list[list[Message]] = []

    def complete(self, messages, tools=None):
        self.seen.append(list(messages))
        return self.script.pop(0)

    def transcribe(self, audio, *, filename="speech.wav"):
        return ""


def _text(text: str) -> Completion:
    return Completion(message=Message.assistant(text), finish_reason="stop")


def _tool(name: str, args: dict, call_id: str = "call-1") -> Completion:
    return Completion(
        message=Message.assistant(
            None, [ToolCall(call_id, name, json.dumps(args))]
        ),
        finish_reason="tool_calls",
    )


def test_store_creates_and_persists_user_assistant_and_tool_messages(tmp_path):
    path = tmp_path / "conversations.sqlite3"
    store = ConversationStore(path)
    created = store.create()
    messages = [
        Message.user("Find my saved tea preference."),
        Message.assistant(None, [ToolCall("c1", "search_memories", '{"query":"tea"}')]),
        Message.tool("c1", "search_memories", '{"ok":true,"summary":"Found 1."}'),
        Message.assistant("You prefer tea."),
    ]
    first = store.append(created.id, 0, messages[0])
    assert store.append(created.id, 0, messages[0]) == first
    for sequence, message in enumerate(messages[1:], start=1):
        store.append(created.id, sequence, message)

    reopened = ConversationStore(path)
    summary = reopened.get(created.id)
    entries = reopened.messages(created.id)

    assert summary.id == created.id
    assert summary.message_count == 4
    assert summary.title == "Find my saved tea preference."
    assert entries[0].created_at == first.created_at
    assert [entry.message for entry in entries] == messages
    assert entries[1].message.tool_calls[0].arguments == '{"query":"tea"}'
    assert reopened.next_sequence(created.id) == 4


def test_store_detects_conflicting_duplicate_sequence(tmp_path):
    store = ConversationStore(tmp_path / "conversations.sqlite3")
    conversation = store.create()
    store.append(conversation.id, 0, Message.user("First."))

    with pytest.raises(ValueError, match="different message sequence"):
        store.append(conversation.id, 0, Message.user("Different."))
    assert len(store.messages(conversation.id)) == 1


def test_store_renames_and_deletes_conversations(tmp_path):
    store = ConversationStore(tmp_path / "conversations.sqlite3")
    conversation = store.create("Initial title")
    created_at = conversation.created_at
    store.append(conversation.id, 0, Message.user("Hello."))

    renamed = store.rename(conversation.id, "Project planning")
    assert renamed.title == "Project planning"
    assert renamed.created_at == created_at
    assert store.rename("missing", "No conversation") is None
    assert store.delete(conversation.id) is True
    assert store.get(conversation.id) is None
    assert store.delete(conversation.id) is False


def test_agent_starts_new_conversation_without_deleting_previous(settings, platform, tmp_path):
    provider = ScriptedProvider(_text("First answer."), _text("Second answer."))
    agent = Agent(settings=settings, provider=provider, registry=default_registry())
    agent.ctx.platform = platform
    agent.ctx.cwd = str(tmp_path)

    first_id = agent.conversation_id
    agent.ask("First question.")
    second_id = agent.start_new_conversation()
    assert second_id and second_id != first_id
    assert agent.history == []
    agent.ask("Second question.")

    conversations = agent.list_conversations()
    assert {item.id for item in conversations} == {first_id, second_id}
    assert next(item for item in conversations if item.id == first_id).title == "First question."
    assert next(item for item in conversations if item.id == second_id).title == "Second question."


def test_agent_loads_tool_history_and_continues_without_duplicate_messages(
    settings, platform, tmp_path
):
    MemoryStore(settings.data_dir / "memory.sqlite3").add("I prefer tea.")
    provider = ScriptedProvider(
        _tool("search_memories", {"query": "tea"}),
        _text("You prefer tea."),
        _text("Another conversation."),
        _text("Continuing: tea is your preference."),
    )
    agent = Agent(settings=settings, provider=provider, registry=default_registry())
    agent.ctx.platform = platform
    agent.ctx.cwd = str(tmp_path)

    original_id = agent.conversation_id
    agent.ask("Find my tea preference.")
    original_history = agent.history
    assert [message.role for message in original_history] == [
        "user", "assistant", "tool", "assistant"
    ]

    restarted_agent = Agent(settings=settings, provider=provider, registry=default_registry())
    restarted_agent.ctx.platform = platform
    restarted_agent.ctx.cwd = str(tmp_path)
    restarted_agent.ask("A separate conversation.")
    assert restarted_agent.load_conversation(original_id)
    assert restarted_agent.conversation_id == original_id
    assert restarted_agent.history == original_history
    assert restarted_agent.history[1].tool_calls[0].name == "search_memories"
    assert restarted_agent.history[2].role == "tool"

    restarted_agent.ask("Continue where we left off.")
    assert any(
        message.role == "tool" and message.name == "search_memories"
        for message in provider.seen[-1]
    )
    reopened = ConversationStore(settings.data_dir / "conversations.sqlite3")
    entries = reopened.messages(original_id)
    assert [entry.message for entry in entries] == restarted_agent.history
    assert len(entries) == len(original_history) + 2
    assert restarted_agent.conversation_id == original_id


def test_deleting_active_conversation_starts_a_new_one(settings, platform, tmp_path):
    agent = Agent(
        settings=settings,
        provider=ScriptedProvider(_text("Saved answer.")),
        registry=default_registry(),
    )
    agent.ctx.platform = platform
    agent.ctx.cwd = str(tmp_path)
    original_id = agent.conversation_id
    agent.ask("Saved question.")

    assert agent.delete_conversation(original_id)
    assert agent.conversation_id != original_id
    assert agent.history == []
    assert all(item.id != original_id for item in agent.list_conversations())


def test_terminal_tool_response_is_saved_with_its_tool_result(settings, platform, tmp_path):
    stored_memory = MemoryStore(settings.data_dir / "memory.sqlite3").add("I prefer tea.")

    class Decliner:
        def confirm(self, title, detail):
            return False

    agent = Agent(
        settings=settings,
        provider=ScriptedProvider(
            _tool("delete_memory", {"memory_id": stored_memory.id}),
        ),
        registry=default_registry(),
        confirmer=Decliner(),
    )
    agent.ctx.platform = platform
    agent.ctx.cwd = str(tmp_path)
    conversation_id = agent.conversation_id

    assert agent.ask("Forget that saved memory.") == "Okay, I've left that alone."
    assert [message.role for message in agent.history] == [
        "user", "assistant", "tool", "assistant"
    ]
    entries = ConversationStore(settings.data_dir / "conversations.sqlite3").messages(
        conversation_id
    )
    assert [entry.message for entry in entries] == agent.history


def test_streaming_messages_are_persisted(settings, platform, tmp_path):
    provider = ScriptedProvider(_text("Streamed answer."))
    agent = Agent(settings=settings, provider=provider, registry=default_registry())
    agent.ctx.platform = platform
    agent.ctx.cwd = str(tmp_path)
    conversation_id = agent.conversation_id
    emitted = []

    agent.ask_streaming("Streaming question.", emitted.append)

    entries = ConversationStore(settings.data_dir / "conversations.sqlite3").messages(
        conversation_id
    )
    assert [entry.message.role for entry in entries] == ["user", "assistant"]
    assert entries[1].message.content == "Streamed answer."


def test_loading_keeps_full_agent_history_and_bounds_provider_context(settings, platform, tmp_path):
    settings.llm.history_turns = 1
    store = ConversationStore(settings.data_dir / "conversations.sqlite3")
    conversation = store.create()
    messages = [
        Message.user("Question one."), Message.assistant("Answer one."),
        Message.user("Question two."), Message.assistant("Answer two."),
        Message.user("Question three."), Message.assistant("Answer three."),
    ]
    for sequence, message in enumerate(messages):
        store.append(conversation.id, sequence, message)

    provider = ScriptedProvider(_text("Next answer."))
    agent = Agent(settings=settings, provider=provider, registry=default_registry())
    agent.ctx.platform = platform
    agent.ctx.cwd = str(tmp_path)
    assert agent.load_conversation(conversation.id)
    assert agent.history == messages

    agent.ask("Question four.")

    submitted = [message for message in provider.seen[0] if message.role != "system"]
    assert [message.content for message in submitted] == [
        "Question three.", "Answer three.", "Question four."
    ]


def test_gui_history_open_restores_and_renders_messages_without_a_tk_window():
    class FakeAgent:
        conversation_id = "saved-id"

        def __init__(self):
            self.loaded = None

        def load_conversation(self, conversation_id):
            self.loaded = conversation_id
            return True

        def conversation_messages(self, _conversation_id):
            return [
                StoredMessage(0, Message.user("Old question."), "2026-12-17 10:00:00"),
                StoredMessage(1, Message.assistant("Old answer."), "2026-12-17 10:01:00"),
            ]

    gui = gui_module.OpenJarvisGUI.__new__(gui_module.OpenJarvisGUI)
    gui.processing = False
    gui.agent = FakeAgent()
    rendered = []
    gui._clear_chat_messages = lambda: rendered.clear()
    gui._add_message = lambda *args: rendered.append(args)
    gui._select_nav = lambda label: rendered.append(("navigation", label))
    gui_module.OpenJarvisGUI._open_conversation(gui, "saved-id")

    assert gui.agent.loaded == "saved-id"
    assert [row[1] for row in rendered[:2]] == ["Old question.", "Old answer."]
    assert rendered[-1] == ("navigation", "Chat")


def test_gui_refuses_to_switch_conversation_while_agent_is_running(monkeypatch):
    class FakeAgent:
        loaded = False

        def load_conversation(self, _conversation_id):
            self.loaded = True
            return True

    messages = []
    monkeypatch.setattr(
        gui_module.messagebox,
        "showinfo",
        lambda *args, **kwargs: messages.append(args),
    )
    gui = gui_module.OpenJarvisGUI.__new__(gui_module.OpenJarvisGUI)
    gui.processing = True
    gui.agent = FakeAgent()

    gui_module.OpenJarvisGUI._open_conversation(gui, "saved-id")

    assert gui.agent.loaded is False
    assert messages


def test_gui_delete_requires_confirmation(monkeypatch):
    class FakeAgent:
        conversation_id = "another-id"

        def __init__(self):
            self.deleted = []

        def delete_conversation(self, conversation_id):
            self.deleted.append(conversation_id)
            return True

    agent = FakeAgent()
    refreshed = []
    gui = gui_module.OpenJarvisGUI.__new__(gui_module.OpenJarvisGUI)
    gui.processing = False
    gui.agent = agent
    gui.root = object()
    gui._refresh_history_list = lambda: refreshed.append(True)
    monkeypatch.setattr(gui_module.messagebox, "askyesno", lambda *args, **kwargs: False)

    gui_module.OpenJarvisGUI._delete_conversation(gui, "saved-id")
    assert agent.deleted == []

    monkeypatch.setattr(gui_module.messagebox, "askyesno", lambda *args, **kwargs: True)
    gui_module.OpenJarvisGUI._delete_conversation(gui, "saved-id")
    assert agent.deleted == ["saved-id"]
    assert refreshed == [True]


def test_gui_rename_uses_user_supplied_title_and_refreshes(monkeypatch):
    class FakeAgent:
        def __init__(self):
            self.renamed = []

        def list_conversations(self):
            return [ConversationSummary("saved-id", "Before", "c", "u", 2)]

        def rename_conversation(self, conversation_id, title):
            self.renamed.append((conversation_id, title))
            return True

    agent = FakeAgent()
    refreshed = []
    gui = gui_module.OpenJarvisGUI.__new__(gui_module.OpenJarvisGUI)
    gui.processing = False
    gui.agent = agent
    gui.root = object()
    gui._refresh_history_list = lambda: refreshed.append(True)
    monkeypatch.setattr(gui_module.simpledialog, "askstring", lambda *args, **kwargs: "After")

    gui_module.OpenJarvisGUI._rename_conversation(gui, "saved-id")

    assert agent.renamed == [("saved-id", "After")]
    assert refreshed == [True]


def test_gui_new_chat_starts_and_displays_a_separate_conversation():
    class FakeAgent:
        def __init__(self):
            self.started = 0

        def start_new_conversation(self):
            self.started += 1

    agent = FakeAgent()
    actions = []
    gui = gui_module.OpenJarvisGUI.__new__(gui_module.OpenJarvisGUI)
    gui.processing = False
    gui.agent = agent
    gui.history_list_frame = None
    gui._clear_chat_messages = lambda: actions.append("clear")
    gui._select_nav = lambda label: actions.append(label)
    gui._add_message = lambda *args: actions.append(args)

    gui_module.OpenJarvisGUI._new_conversation(gui)

    assert agent.started == 1
    assert actions[0:2] == ["clear", "Chat"]
    assert "Systems online. Send a message to start a conversation with OpenJarvis." in actions[-1]
