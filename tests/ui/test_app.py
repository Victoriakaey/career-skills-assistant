"""UI tests with Streamlit's headless AppTest and a fake model (no Ollama needed)."""
import pytest
from streamlit.testing.v1 import AppTest

from assistant import llm
from assistant.config import ROOT

APP = ROOT / "app.py"


def failing_model(monkeypatch, error: Exception) -> list:
    calls = []

    def boom(messages, tools):
        calls.append(1)
        raise error

    monkeypatch.setattr(llm, "chat", boom)
    return calls


@pytest.fixture
def broken_model(monkeypatch):
    return failing_model(monkeypatch, ConnectionError("model server unreachable"))


@pytest.fixture
def buggy_code(monkeypatch):
    return failing_model(monkeypatch, TypeError("our own bug"))


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("STATE_DIR", str(tmp_path / "state"))
    return AppTest.from_file(str(APP), default_timeout=30).run()


def test_model_error_does_not_lock_the_page(broken_model, app):  # patch before the app starts
    app.chat_input[0].set_value("What should I learn?").run()

    assert not app.chat_input[0].disabled             # input usable again
    assert app.session_state["pending"] is None        # nothing queued to retry
    messages = [m.markdown[0].value for m in app.chat_message]
    assert messages[0] == "What should I learn?"
    assert "could not reach the model" in messages[1].lower()

    app.run()                                          # e.g. the user clicks something
    assert len(broken_model) == 1                      # the failed request is not sent again


def test_a_bug_in_our_code_is_not_blamed_on_the_model(buggy_code, app):
    app.chat_input[0].set_value("What should I learn?").run()

    assert not app.chat_input[0].disabled
    reply = [m.markdown[0].value for m in app.chat_message][1]
    assert "could not reach the model" not in reply.lower()
    assert "TypeError" in reply
    assert "nothing was changed" not in reply.lower()   # not verified, so not claimed
