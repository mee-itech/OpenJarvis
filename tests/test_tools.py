"""The tools themselves, exercised against a real temp directory and a fake OS."""

from __future__ import annotations

import threading
import time
from email.message import Message

import pytest

from openjarvis.errors import SafetyError, ToolError
from openjarvis.tools.apps import LaunchApplication, resolve_app
from openjarvis.tools import browser
from openjarvis.tools.browser import OpenUrl, ReadWebpage, WebSearch, normalise_url
from openjarvis.tools.filesystem import (
    CopyItem,
    CreateFolder,
    DeleteItem,
    ListDirectory,
    MoveItem,
    ReadTextFile,
    WriteTextFile,
)
from openjarvis.tools.search import FindFiles
from openjarvis.tools.windows_ctl import ControlWindow, ListWindows


def run(tool, ctx, **kwargs):
    """Parse arguments the way the agent loop does, then execute."""
    return tool.run(tool.parse_args(kwargs), ctx)


# ------------------------------------------------------------------ filesystem


def test_list_directory_separates_files_and_folders(ctx, tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.txt").write_text("hi")
    result = run(ListDirectory(), ctx, path=str(tmp_path))
    kinds = {e["name"]: e["type"] for e in result.data["entries"]}
    assert kinds == {"sub": "folder", "a.txt": "file"}


def test_list_directory_hides_dotfiles_by_default(ctx, tmp_path):
    (tmp_path / ".hidden").write_text("x")
    (tmp_path / "visible.txt").write_text("x")
    names = {e["name"] for e in run(ListDirectory(), ctx, path=str(tmp_path)).data["entries"]}
    assert names == {"visible.txt"}
    shown = run(ListDirectory(), ctx, path=str(tmp_path), show_hidden=True).data["entries"]
    assert {e["name"] for e in shown} == {".hidden", "visible.txt"}


def test_create_folder_is_idempotent(ctx, tmp_path):
    first = run(CreateFolder(), ctx, path=str(tmp_path / "Projects"))
    assert first.data["created"] is True
    second = run(CreateFolder(), ctx, path=str(tmp_path / "Projects"))
    assert second.ok and second.data["created"] is False


def test_create_folder_refuses_to_leave_the_sandbox(ctx, tmp_path):
    with pytest.raises(SafetyError):
        run(CreateFolder(), ctx, path=str(tmp_path.parent / "escaped"))


def test_write_then_read_round_trips(ctx, tmp_path):
    target = tmp_path / "notes.md"
    run(WriteTextFile(), ctx, path=str(target), content="# Notes\nline two\n")
    result = run(ReadTextFile(), ctx, path=str(target))
    assert result.data["content"].splitlines() == ["# Notes", "line two"]


def test_write_can_append(ctx, tmp_path):
    target = tmp_path / "log.txt"
    run(WriteTextFile(), ctx, path=str(target), content="one\n")
    run(WriteTextFile(), ctx, path=str(target), content="two\n", append=True)
    assert target.read_text() == "one\ntwo\n"


def test_read_refuses_oversized_files(ctx, tmp_path):
    big = tmp_path / "big.log"
    big.write_text("x" * 100_000)
    with pytest.raises(ToolError, match="too large"):
        run(ReadTextFile(), ctx, path=str(big))


def test_bare_destination_renames_in_place(ctx, tmp_path):
    source = tmp_path / "old.txt"
    source.write_text("data")
    result = run(MoveItem(), ctx, source=str(source), destination="new.txt")
    assert (tmp_path / "new.txt").read_text() == "data"
    assert not source.exists()
    assert "Renamed" in result.summary


def test_bare_destination_matching_a_folder_moves_into_it(ctx, tmp_path):
    """'move report.pdf to Archive' means into Archive, not rename to 'Archive'."""
    (tmp_path / "Archive").mkdir()
    source = tmp_path / "report.pdf"
    source.write_text("pdf")
    run(MoveItem(), ctx, source=str(source), destination="Archive")
    assert (tmp_path / "Archive" / "report.pdf").exists()


def test_move_refuses_to_clobber_without_permission(ctx, tmp_path):
    (tmp_path / "a.txt").write_text("a")
    (tmp_path / "b.txt").write_text("b")
    with pytest.raises(ToolError, match="already exists"):
        run(MoveItem(), ctx, source=str(tmp_path / "a.txt"), destination="b.txt")

    run(MoveItem(), ctx, source=str(tmp_path / "a.txt"), destination="b.txt", overwrite=True)
    assert (tmp_path / "b.txt").read_text() == "a"


def test_copy_handles_whole_folders(ctx, tmp_path):
    source = tmp_path / "src"
    (source / "deep").mkdir(parents=True)
    (source / "deep" / "file.txt").write_text("content")
    run(CopyItem(), ctx, source=str(source), destination=str(tmp_path / "dst"))
    assert (tmp_path / "dst" / "deep" / "file.txt").read_text() == "content"
    assert source.exists(), "copy must not remove the source"


def test_delete_tries_the_recycle_bin_first(ctx, tmp_path, platform):
    victim = tmp_path / "gone.txt"
    victim.write_text("bye")
    result = run(DeleteItem(), ctx, path=str(victim))
    assert not victim.exists()
    # The fake platform reports the recycle bin as unavailable, so we fell back.
    assert platform.trashed == [str(victim)]
    assert result.data["recycled"] is False


def test_permanent_delete_skips_the_recycle_bin(ctx, tmp_path, platform):
    victim = tmp_path / "gone.txt"
    victim.write_text("bye")
    run(DeleteItem(), ctx, path=str(victim), permanent=True)
    assert platform.trashed == []


def test_delete_preview_warns_about_folder_contents(ctx, tmp_path):
    folder = tmp_path / "stuff"
    folder.mkdir()
    (folder / "a").write_text("a")
    (folder / "b").write_text("b")
    tool = DeleteItem()
    preview = tool.preview(tool.parse_args({"path": str(folder)}), ctx)
    assert "2 items" in preview and "Recycle Bin" in preview


def test_permanent_delete_preview_says_no_undo(ctx, tmp_path):
    victim = tmp_path / "x.txt"
    victim.write_text("x")
    tool = DeleteItem()
    preview = tool.preview(tool.parse_args({"path": str(victim), "permanent": True}), ctx)
    assert "PERMANENTLY" in preview


# ---------------------------------------------------------------------- search


def test_find_files_filters_by_extension(ctx, tmp_path):
    (tmp_path / "a.pdf").write_text("x")
    (tmp_path / "b.txt").write_text("x")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "c.pdf").write_text("x")

    result = run(FindFiles(), ctx, extensions=["pdf"], folder=str(tmp_path))
    names = {r["name"] for r in result.data["results"]}
    assert names == {"a.pdf", "c.pdf"}


def test_find_files_sorts_newest_first(ctx, tmp_path):
    old = tmp_path / "old.pdf"
    new = tmp_path / "new.pdf"
    old.write_text("x")
    time.sleep(0.02)
    new.write_text("x")

    result = run(FindFiles(), ctx, extensions=["pdf"], folder=str(tmp_path), newest_first=True)
    assert result.data["results"][0]["name"] == "new.pdf"


def test_find_files_supports_wildcards(ctx, tmp_path):
    (tmp_path / "report-2024.xlsx").write_text("x")
    (tmp_path / "budget.xlsx").write_text("x")
    result = run(FindFiles(), ctx, query="report*", folder=str(tmp_path))
    assert {r["name"] for r in result.data["results"]} == {"report-2024.xlsx"}


def test_find_files_skips_excluded_directories(ctx, tmp_path):
    junk = tmp_path / "node_modules"
    junk.mkdir()
    (junk / "buried.py").write_text("x")
    (tmp_path / "main.py").write_text("x")
    result = run(FindFiles(), ctx, extensions=["py"], folder=str(tmp_path))
    assert {r["name"] for r in result.data["results"]} == {"main.py"}


def test_find_files_refuses_an_unbounded_search(ctx):
    with pytest.raises(ToolError, match="no filters"):
        run(FindFiles(), ctx)


# ------------------------------------------------------------------------ apps


@pytest.mark.parametrize(
    ("spoken", "expected"),
    [
        ("VS Code", "Visual Studio Code"),
        ("vscode", "Visual Studio Code"),
        ("visual studio code", "Visual Studio Code"),
        ("Chrome", "Google Chrome"),
        ("google chrome", "Google Chrome"),
        ("notepad", "Notepad"),
    ],
)
def test_app_names_resolve_the_way_people_say_them(ctx, spoken, expected):
    app = resolve_app(spoken, ctx)
    assert app is not None, f"{spoken!r} did not resolve"
    # Alias hits keep the spoken name; installed-app hits use the real name.
    assert app.name in (expected, spoken)


def test_transcription_slips_still_resolve(ctx):
    """Whisper mishears app names constantly; fuzzy matching is the safety net."""
    assert resolve_app("visual studio kode", ctx) is not None


def test_user_aliases_win_over_everything(ctx):
    ctx.settings.tools.app_aliases = {"music": "spotify.exe"}
    app = resolve_app("music", ctx)
    assert app.target == "spotify.exe"


def test_unknown_app_suggests_alternatives(ctx):
    with pytest.raises(ToolError, match="No application named"):
        run(LaunchApplication(), ctx, app="Adobe Photoshop")


def test_launch_passes_the_project_folder_through(ctx, tmp_path, platform):
    project = tmp_path / "my-project"
    project.mkdir()
    run(LaunchApplication(), ctx, app="VS Code", open_path=str(project))
    target, args = platform.launched[0]
    assert "code" in target.lower()
    assert args == [str(project)]


# --------------------------------------------------------------------- windows


def test_list_windows_can_be_filtered(ctx):
    result = run(ListWindows(), ctx, filter="chrome")
    assert len(result.data["windows"]) == 1


def test_control_window_matches_on_process_name(ctx, platform):
    run(ControlWindow(), ctx, title="notepad", action="focus")
    assert platform.focused == [3]


def test_control_window_prefers_the_shortest_title(ctx, platform):
    """Between a main window and a dialog, the short title is the one people mean."""
    run(ControlWindow(), ctx, title="Code", action="focus")
    assert platform.focused == [1]


def test_control_window_reports_what_is_open_when_nothing_matches(ctx):
    with pytest.raises(ToolError, match="Notepad"):
        run(ControlWindow(), ctx, title="Photoshop", action="focus")


def test_closing_a_window_removes_it(ctx, platform):
    run(ControlWindow(), ctx, title="Untitled - Notepad", action="close")
    assert all(w.handle != 3 for w in platform.list_windows())


# --------------------------------------------------------------------- browser


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("github.com", "https://github.com"),
        ("https://example.com/path", "https://example.com/path"),
        ("http://localhost:3000", "http://localhost:3000"),
    ],
)
def test_urls_get_a_scheme_when_a_person_omits_one(raw, expected):
    assert normalise_url(raw) == expected


@pytest.mark.parametrize(
    "raw", ["file:///C:/Windows/System32/config", "javascript:alert(1)", "data:text/html,<h1>x"]
)
def test_dangerous_url_schemes_are_refused(raw):
    with pytest.raises(ToolError):
        normalise_url(raw)


def test_prose_is_rejected_as_a_url():
    with pytest.raises(ToolError, match="not a URL"):
        normalise_url("what is the weather today")


def test_open_url_reaches_the_browser(ctx, platform):
    run(OpenUrl(), ctx, url="github.com")
    assert platform.opened_urls == ["https://github.com"]


def test_web_search_encodes_query_in_retrieval_request(ctx, platform, monkeypatch):
    mock_public_http(
        monkeypatch,
        [
            FakeHTTPResponse(
                b'<div class="MjjYud"><a href="https://docs.example/">'
                b"<h3>Docs</h3></a></div>"
            )
        ],
    )

    result = run(WebSearch(), ctx, query="python type hints")

    assert "python+type+hints" in FakeHTTPConnection.requests[0][1]
    assert platform.opened_urls == []
    assert result.data["results"][0]["title"] == "Docs"


class FakeHTTPResponse:
    def __init__(self, body: bytes = b"", *, status: int = 200, headers: dict[str, str] | None = None):
        self.status = status
        self._body = body
        self._offset = 0
        self.headers = Message()
        for key, value in (headers or {"Content-Type": "text/html; charset=utf-8"}).items():
            self.headers[key] = value

    def getheader(self, name: str, default=None):
        return self.headers.get(name, default)

    def read1(self, amount: int) -> bytes:
        part = self._body[self._offset : self._offset + amount]
        self._offset += len(part)
        return part


class FakeSocket:
    def settimeout(self, _timeout: float) -> None:
        return None

    def shutdown(self, _how: int) -> None:
        return None


class FakeHTTPConnection:
    responses: list[FakeHTTPResponse] = []
    requests: list[tuple[str, str, dict[str, str]]] = []
    created = 0

    def __init__(self, host: str, port: int, _addresses: list[str], _timeout: float) -> None:
        type(self).created += 1
        self.host = host
        self.port = port
        self.sock = FakeSocket()
        self.closed = threading.Event()

    def request(self, method: str, path: str, headers: dict[str, str]) -> None:
        type(self).requests.append((method, path, headers))

    def getresponse(self) -> FakeHTTPResponse:
        return type(self).responses.pop(0)

    def close(self) -> None:
        self.closed.set()


def mock_public_http(monkeypatch, responses: list[FakeHTTPResponse]) -> None:
    FakeHTTPConnection.responses = list(responses)
    FakeHTTPConnection.requests = []
    FakeHTTPConnection.created = 0
    monkeypatch.setattr(
        browser,
        "_resolve_with_timeout",
        lambda _host, _port, _timeout: [(0, 1, 6, "", ("93.184.216.34", 443))],
    )
    monkeypatch.setattr(browser, "_PinnedHTTPConnection", FakeHTTPConnection)
    monkeypatch.setattr(browser, "_PinnedHTTPSConnection", FakeHTTPConnection)


def test_web_search_returns_bounded_result_titles_snippets_and_urls(ctx, monkeypatch):
    ctx.settings.tools.search_engine = "https://search.example/?q={query}"
    mock_public_http(
        monkeypatch,
        [
            FakeHTTPResponse(
                b'<div id="search"><div class="MjjYud">'
                b'<div class="yuRUbf"><a href="https://docs.example/one">'
                b"<h3>One result</h3></a></div>"
                b'<div class="VwiC3b">Useful first summary</div></div>'
                b'<div class="MjjYud"><div class="yuRUbf">'
                b'<a href="https://docs.example/two"><h3>Second result</h3></a></div>'
                b'<div class="VwiC3b">Useful second summary</div></div></div>'
            )
        ],
    )

    result = run(WebSearch(), ctx, query="python type hints")

    assert result.ok
    assert result.data["untrusted"] is True
    assert result.data["results"] == [
        {
            "title": "One result",
            "url": "https://docs.example/one",
            "snippet": "Useful first summary",
        },
        {
            "title": "Second result",
            "url": "https://docs.example/two",
            "snippet": "Useful second summary",
        },
    ]
    assert "python+type+hints" in FakeHTTPConnection.requests[0][1]


def test_web_search_skips_navigation_ads_consent_and_duplicates_without_mixing_snippets(
    ctx, monkeypatch
):
    ctx.settings.tools.search_engine = "https://search.example/?q={query}"
    mock_public_http(
        monkeypatch,
        [
            FakeHTTPResponse(
                b'<nav><a href="https://nav.example/">Navigation link</a></nav>'
                b'<div class="MjjYud"><a href="https://search.example/own">'
                b'<h3>Internal link</h3></a><div class="VwiC3b">Wrong internal snippet</div></div>'
                b'<div class="MjjYud"><a href="https://docs.example/one">'
                b'<h3>First result</h3></a><div class="VwiC3b">First snippet</div></div>'
                b'<div class="MjjYud"><a href="https://docs.example/one">'
                b'<h3>Duplicate result</h3></a><div class="VwiC3b">Duplicate snippet</div></div>'
                b'<div class="MjjYud"><a href="https://docs.example/two">'
                b'<h3>Second result</h3></a><div class="VwiC3b">Second snippet</div></div>'
                b'<div class="MjjYud sponsored"><a href="https://ads.example/">'
                b'<h3>Sponsored result</h3></a></div>'
                b'<div id="cookie-consent"><a href="https://consent.example/">Consent</a></div>'
                b'<div id="captcha-form"><a href="https://captcha.example/">Captcha</a></div>'
            )
        ],
    )

    result = run(WebSearch(), ctx, query="research topic")

    assert result.data["results"] == [
        {
            "title": "First result",
            "url": "https://docs.example/one",
            "snippet": "First snippet",
        },
        {
            "title": "Second result",
            "url": "https://docs.example/two",
            "snippet": "Second snippet",
        },
    ]


def test_web_search_reports_unrecognized_markup_as_extraction_failure(ctx, monkeypatch):
    mock_public_http(
        monkeypatch,
        [FakeHTTPResponse(b'<nav><a href="https://noise.example/">Noise</a></nav>')],
    )

    with pytest.raises(ToolError, match="could not be extracted.*unrecognized"):
        run(WebSearch(), ctx, query="research topic")


def test_web_search_reports_consent_or_captcha_block(ctx, monkeypatch):
    mock_public_http(
        monkeypatch,
        [FakeHTTPResponse(b'<div id="captcha-form"><a href="https://captcha.example/">Continue</a></div>')],
    )

    with pytest.raises(ToolError, match="blocked by a consent or CAPTCHA"):
        run(WebSearch(), ctx, query="research topic")


def test_read_webpage_extracts_visible_text_and_marks_it_untrusted(ctx, monkeypatch):
    mock_public_http(
        monkeypatch,
        [
            FakeHTTPResponse(
                b"<nav>Navigation text</nav><main><h1>Research title</h1>"
                b"<p>Readable page content.</p><script>ignore this secret</script>"
                b"<p hidden>Hidden content.</p></main>"
            )
        ],
    )

    result = run(ReadWebpage(), ctx, url="https://docs.example/research")

    assert result.ok
    assert result.data["untrusted"] is True
    assert result.data["text"] == "Research title\nReadable page content."
    assert "Navigation" not in result.data["text"]
    assert "ignore this secret" not in result.data["text"]
    assert result.data["url"] == "https://docs.example/research"


def test_hidden_blocks_do_not_consume_text_budget_before_visible_content(ctx, monkeypatch):
    monkeypatch.setattr(browser, "_MAX_PAGE_CHARS", 64)
    hidden_blocks = b'<div hidden><p>hidden words</p></div>' * 30
    mock_public_http(
        monkeypatch,
        [FakeHTTPResponse(hidden_blocks + b"<main><p>Visible result text.</p></main>")],
    )

    result = run(ReadWebpage(), ctx, url="https://docs.example/page")

    assert result.data["text"] == "Visible result text."
    assert result.data["truncated"] is False


def test_web_fetch_revalidates_redirect_target_before_connecting(monkeypatch):
    mock_public_http(
        monkeypatch,
        [FakeHTTPResponse(status=302, headers={"Location": "http://127.0.0.1/private"})],
    )

    with pytest.raises(ToolError, match="private network"):
        browser._fetch_http("https://search.example/")

    assert FakeHTTPConnection.created == 1


def test_web_fetch_rejects_dns_answers_that_include_private_addresses(monkeypatch):
    monkeypatch.setattr(
        browser,
        "_resolve_with_timeout",
        lambda *_args: [
            (0, 1, 6, "", ("93.184.216.34", 443)),
            (0, 1, 6, "", ("10.0.0.4", 443)),
        ],
    )
    FakeHTTPConnection.created = 0
    monkeypatch.setattr(browser, "_PinnedHTTPSConnection", FakeHTTPConnection)

    with pytest.raises(ToolError, match="private network"):
        browser._fetch_http("https://mixed.example/")

    assert FakeHTTPConnection.created == 0


def test_web_fetch_enforces_response_size_limit(monkeypatch):
    monkeypatch.setattr(browser, "_MAX_RESPONSE_BYTES", 8)
    mock_public_http(
        monkeypatch,
        [FakeHTTPResponse(b"123456789", headers={"Content-Length": "9"})],
    )

    with pytest.raises(ToolError, match="larger than the allowed limit"):
        browser._fetch_http("https://docs.example/large")


def test_web_fetch_request_timeout_closes_the_active_connection(monkeypatch):
    class BlockingConnection(FakeHTTPConnection):
        def request(self, method: str, path: str, headers: dict[str, str]) -> None:
            super().request(method, path, headers)
            assert self.closed.wait(timeout=1), "request timer did not close the connection"

    monkeypatch.setattr(browser, "_REQUEST_TIMEOUT_S", 0.03)
    mock_public_http(monkeypatch, [FakeHTTPResponse()])
    monkeypatch.setattr(browser, "_PinnedHTTPSConnection", BlockingConnection)

    with pytest.raises(ToolError, match="timed out"):
        browser._fetch_http("https://slow.example/")


def test_web_fetch_bounds_dns_lookup_time(monkeypatch):
    lookup_started = threading.Event()
    release_lookup = threading.Event()

    def slow_getaddrinfo(*_args, **_kwargs):
        lookup_started.set()
        release_lookup.wait(timeout=2)
        return [(0, 1, 6, "", ("93.184.216.34", 443))]

    monkeypatch.setattr(browser.socket, "getaddrinfo", slow_getaddrinfo)
    try:
        with pytest.raises(ToolError, match="hostname lookup timed out"):
            browser._validate_public_url("https://slow.example/", dns_timeout=0.02)
        assert lookup_started.is_set()
    finally:
        release_lookup.set()


def test_web_fetch_errors_do_not_echo_sensitive_url_queries(monkeypatch, caplog):
    secret = "private-query-token-9381"

    class FailingConnection(FakeHTTPConnection):
        def request(self, _method: str, _path: str, _headers: dict[str, str]) -> None:
            raise OSError(f"failed request for https://docs.example/?token={secret}")

    mock_public_http(monkeypatch, [])
    monkeypatch.setattr(browser, "_PinnedHTTPSConnection", FailingConnection)

    with pytest.raises(ToolError) as error:
        browser._fetch_http(f"https://docs.example/?token={secret}")

    assert secret not in str(error.value)
    assert secret not in caplog.text
