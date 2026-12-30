import json
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

import cv2
import httpx
import numpy as np
import pytest
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).parents[1]
APP_PATH = ROOT / "src" / "rule_proof" / "ui" / "app.py"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class FakeAgentOS:
    def __init__(self) -> None:
        self.mode = "success"
        self.delay = 0.0
        self.review_calls: list[str] = []
        self.chat_calls: list[str] = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                form = parse_qs(self.rfile.read(length).decode())
                message = str(form.get("message", [""])[0])
                if self.path.endswith("/workflows/clip-review/runs"):
                    parent.review_calls.append(message)
                    if parent.mode == "error":
                        self._send(500, {"detail": "model failed"})
                        return
                    if parent.delay:
                        time.sleep(parent.delay)
                    self._send(
                        200,
                        {
                            "content": {
                                "verdict": {
                                    "verdict": "Penalty",
                                    "reason": (
                                        "Penalty: Forcible contact [2026 NFL Rulebook p. 33]."
                                    ),
                                },
                                "frames": [
                                    {
                                        "timestamp": 0.0,
                                        "data_url": "data:image/jpeg;base64,abc",
                                    }
                                ],
                            }
                        },
                    )
                    return
                if self.path.endswith("/agents/rule-expert/runs"):
                    parent.chat_calls.append(message)
                    if parent.mode == "error":
                        self._send(500, {"detail": "model failed"})
                        return
                    if parent.delay:
                        time.sleep(parent.delay)
                    self._send(200, {"content": "A catch requires control [rules.pdf p. 7]."})
                    return
                self._send(404, {"detail": "not found"})

            def log_message(self, *args: object) -> None:
                pass

            def _send(self, status: int, payload: dict[str, object]) -> None:
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        return Handler

    def reset(self, *, mode: str = "success", delay: float = 0.0) -> None:
        self.mode = mode
        self.delay = delay
        self.review_calls.clear()
        self.chat_calls.clear()


@pytest.fixture(scope="session")
def fake_agentos() -> FakeAgentOS:
    fake = FakeAgentOS()
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


@pytest.fixture(scope="session")
def app_url(fake_agentos: FakeAgentOS) -> str:
    port = _free_port()
    env = os.environ.copy()
    env["AGENTOS_PORT"] = str(fake_agentos.port)
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(APP_PATH),
            "--server.headless=true",
            "--server.address=127.0.0.1",
            f"--server.port={port}",
            "--server.fileWatcherType=none",
            "--server.runOnSave=false",
        ],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            if httpx.get(f"http://127.0.0.1:{port}/_stcore/health", timeout=1).text == "ok":
                break
        except httpx.HTTPError:
            time.sleep(0.1)
    else:
        process.terminate()
        raise RuntimeError("Streamlit did not start")
    yield f"http://127.0.0.1:{port}"
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()


@pytest.fixture(scope="session")
def browser() -> object:
    with sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch(headless=True)
        except Exception as exc:
            pytest.skip(f"Playwright browser unavailable: {exc}")
        yield browser
        browser.close()


@pytest.fixture
def page(browser: object, app_url: str, fake_agentos: FakeAgentOS) -> Page:
    fake_agentos.reset()
    context = browser.new_context()  # type: ignore[attr-defined]
    page = context.new_page()
    page.set_default_timeout(15000)
    page.goto(app_url)
    page.get_by_role("button", name="Evaluate a clip").wait_for()
    yield page
    context.close()


def _write_video(path: Path, *, seconds: int) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 36))
    frame = np.zeros((36, 64, 3), dtype=np.uint8)
    for _ in range(seconds * 30):
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture(scope="session")
def sample_clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _write_video(tmp_path_factory.mktemp("clip") / "clip4.mp4", seconds=30)


@pytest.fixture(scope="session")
def short_clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _write_video(tmp_path_factory.mktemp("short-clip") / "short.mp4", seconds=10)


def _button(page: Page, name: str) -> object:
    return page.get_by_role("button", name=name)


def _open_question_step(page: Page, clip_path: Path) -> None:
    _button(page, "Evaluate a clip").click()
    page.locator('input[type="file"]').set_input_files(str(clip_path))
    page.wait_for_function(
        """() => [...document.querySelectorAll("button")]
        .some((button) => button.textContent?.includes("Continue") && !button.disabled)"""
    )
    _button(page, "Continue").click()
    page.get_by_text("Pick a question about the clip.").wait_for()


def test_landing_page_and_title(page: Page) -> None:
    assert page.title() == "Rule Proof"
    assert _button(page, "Evaluate a clip").is_visible()
    assert _button(page, "Ask the rulebook").is_visible()
    assert page.get_by_role("heading", name="Evaluate your clips").is_visible()


def test_review_shows_loading_then_result_without_stale_question(
    page: Page,
    sample_clip: Path,
    fake_agentos: FakeAgentOS,
) -> None:
    fake_agentos.reset(delay=1.5)
    _open_question_step(page, sample_clip)
    page.get_by_text("Was it a catch?", exact=True).click()
    _button(page, "Review clip").click()

    page.get_by_text("Reviewing the clip").wait_for()
    page.wait_for_function(
        """() => {
            const elapsed = document.querySelector(".rp-loading__elapsed");
            return elapsed && elapsed.textContent !== "0s elapsed";
        }"""
    )
    page.get_by_text("Was it a catch?", exact=True).wait_for(state="detached", timeout=5000)
    assert page.get_by_text("Retrieval stays local. Not affiliated with the NFL.").is_visible()

    page.get_by_text("Edit question").wait_for()
    assert _button(page, "Edit question").is_visible()
    assert _button(page, "New review").is_visible()
    assert page.get_by_text("Penalty", exact=True).is_visible()
    assert fake_agentos.review_calls


def test_review_error_restores_question_buttons(
    page: Page,
    sample_clip: Path,
    fake_agentos: FakeAgentOS,
) -> None:
    fake_agentos.reset(mode="error")
    _open_question_step(page, sample_clip)
    _button(page, "Review clip").click()

    page.get_by_text("Review failed").wait_for()
    assert page.get_by_text("Pick a question about the clip.").is_visible()
    assert page.get_by_role("button", name="Back", exact=True).is_visible()
    assert _button(page, "Review clip").is_visible()
    assert page.get_by_text("Was it a catch?", exact=True).is_visible()


def test_short_clip_skips_slider_and_reviews_whole_clip(
    page: Page,
    short_clip: Path,
    fake_agentos: FakeAgentOS,
) -> None:
    _button(page, "Evaluate a clip").click()
    page.locator('input[type="file"]').set_input_files(str(short_clip))
    page.get_by_text("whole clip is reviewed").wait_for()
    assert page.locator(".stSlider").count() == 0
    assert page.get_by_text("0.0s – 10.0s · 10.0s of 10s").is_visible()

    _button(page, "Continue").click()
    page.get_by_text("Pick a question about the clip.").wait_for()
    assert page.get_by_text("0.0s – 10.0s · 10.0s of 10s").is_visible()

    _button(page, "Review clip").click()
    page.get_by_text("Edit question").wait_for()
    assert fake_agentos.review_calls


def test_long_clip_slider_starts_at_first_15_seconds(
    page: Page,
    sample_clip: Path,
) -> None:
    _button(page, "Evaluate a clip").click()
    page.locator('input[type="file"]').set_input_files(str(sample_clip))
    page.get_by_text("0.0s – 15.0s · 15.0s of 30s").wait_for()
    page.locator('[data-testid="stSlider"]').wait_for()
    assert page.locator('[data-testid="stSlider"] input[type="range"]').count() == 2


def test_review_success_edit_question_back_and_new_review(
    page: Page,
    sample_clip: Path,
    fake_agentos: FakeAgentOS,
) -> None:
    _open_question_step(page, sample_clip)
    _button(page, "Review clip").click()
    page.get_by_text("Edit question").wait_for()

    _button(page, "Edit question").click()
    page.get_by_text("Pick a question about the clip.").wait_for()
    assert page.get_by_role("button", name="Back", exact=True).is_visible()
    assert _button(page, "Review clip").is_visible()

    page.get_by_role("button", name="Back", exact=True).click()
    _button(page, "Continue").wait_for()
    assert _button(page, "Continue").is_visible()

    _button(page, "Continue").click()
    page.get_by_text("Pick a question about the clip.").wait_for()
    _button(page, "Review clip").click()
    page.get_by_text("Edit question").wait_for()
    _button(page, "New review").click()
    page.get_by_test_id("stFileUploaderDropzone").wait_for()
    assert _button(page, "Continue").is_disabled()


def test_review_back_to_modes_during_loading_resets_cleanly(
    page: Page,
    sample_clip: Path,
    fake_agentos: FakeAgentOS,
) -> None:
    fake_agentos.reset(delay=1.5)
    _open_question_step(page, sample_clip)
    _button(page, "Review clip").click()
    page.get_by_text("Reviewing the clip").wait_for()

    _button(page, "Back to modes").click()
    page.get_by_role("button", name="Evaluate a clip").wait_for()
    _button(page, "Evaluate a clip").click()
    page.get_by_test_id("stFileUploaderDropzone").wait_for()
    assert _button(page, "Continue").is_disabled()


def test_chat_keeps_footer_visible_and_can_retry(
    page: Page,
    fake_agentos: FakeAgentOS,
) -> None:
    fake_agentos.reset(delay=1.5)
    _button(page, "Ask the rulebook").click()
    page.get_by_placeholder("Ask about an NFL rule…").fill("What makes a catch complete?")
    page.get_by_placeholder("Ask about an NFL rule…").press("Enter")

    page.get_by_text("Searching the rulebook…").wait_for()
    assert page.get_by_text("Retrieval stays local. Not affiliated with the NFL.").is_visible()
    page.get_by_text("A catch requires control").wait_for()
    assert page.get_by_text("Sources").is_visible()

    _button(page, "Back to modes").click()
    _button(page, "Ask the rulebook").click()
    page.get_by_text("A catch requires control").wait_for()


def test_chat_error_stays_on_chat_and_retries(
    page: Page,
    fake_agentos: FakeAgentOS,
) -> None:
    fake_agentos.reset(mode="error")
    _button(page, "Ask the rulebook").click()
    page.get_by_placeholder("Ask about an NFL rule…").fill("What makes a catch complete?")
    page.get_by_placeholder("Ask about an NFL rule…").press("Enter")

    page.get_by_text("Rule expert failed").wait_for()
    assert _button(page, "Retry").is_visible()
    assert page.get_by_text("What makes a catch complete?").is_visible()

    fake_agentos.mode = "success"
    _button(page, "Retry").click()
    page.get_by_text("A catch requires control").wait_for()


def test_new_chat_clears_conversation_and_landing_preserves_chat(
    page: Page,
    fake_agentos: FakeAgentOS,
) -> None:
    _button(page, "Ask the rulebook").click()
    page.get_by_placeholder("Ask about an NFL rule…").fill("What makes a catch complete?")
    page.get_by_placeholder("Ask about an NFL rule…").press("Enter")
    page.get_by_text("A catch requires control").wait_for()

    _button(page, "New chat").click()
    page.get_by_role("heading", name="Ask the rulebook").wait_for()
    page.get_by_text("A catch requires control").wait_for(state="detached", timeout=5000)

    page.get_by_placeholder("Ask about an NFL rule…").fill("What is a catch?")
    page.get_by_placeholder("Ask about an NFL rule…").press("Enter")
    page.get_by_text("A catch requires control").wait_for()
    _button(page, "Back to modes").click()
    _button(page, "Ask the rulebook").click()
    page.get_by_text("A catch requires control").wait_for()

    _button(page, "Back to modes").click()
    _button(page, "Evaluate a clip").click()
    page.get_by_test_id("stFileUploaderDropzone").wait_for()
    assert _button(page, "Continue").is_disabled()
