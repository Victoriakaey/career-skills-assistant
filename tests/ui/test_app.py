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


def test_recommendation_card_lists_the_exact_profile_the_ai_read(monkeypatch, tmp_path):
    from tests.fakes import GOOD, SEARCHES, FakeModel, calls
    monkeypatch.setattr(llm, "chat", FakeModel(SEARCHES, calls(("submit_recommendations", GOOD))))
    monkeypatch.setenv("STATE_DIR", str(tmp_path / "state"))
    app = AppTest.from_file(str(APP), default_timeout=30).run()

    app.chat_input[0].set_value("What should I learn?").run()

    card = " ".join(m.value for m in app.markdown)
    assert "Based on your profile" in card
    for expected in ("Data Analyst", "SQL", "Excel", "Tableau", "Data Storytelling",
                     "C01 SQL Fundamentals", "Data engineering"):
        assert expected in card, expected


def test_sidebar_shows_the_signed_in_profile_and_follows_the_switch(app):
    def profile_block() -> str:  # only the profile list, not the enrollments section below it
        return next(m.value for m in app.sidebar.markdown if m.value.startswith("- **Current role:**"))

    assert any(m.value == "**Your profile**" for m in app.sidebar.markdown)
    for expected in ("Data Analyst", "SQL", "Tableau", "C01 SQL Fundamentals", "Data engineering"):
        assert expected in profile_block(), expected
    assert "Enrolled courses" not in profile_block()   # listed under "Your enrollments" instead

    app.sidebar.selectbox[0].set_value("E002").run()
    assert "Software Engineer" in profile_block()
    assert "Data Analyst" not in profile_block()


def test_every_control_is_locked_while_the_model_is_thinking(monkeypatch, tmp_path):
    """A click during the 20-40 s wait makes Streamlit drop the running script, and the question and
    its answer with it. The fake model freezes the second request mid-answer so we can look at the page."""
    import streamlit as st
    from tests.fakes import GOOD, SEARCHES, FakeModel, calls
    model = FakeModel(SEARCHES, calls(("submit_recommendations", GOOD)))
    monkeypatch.setattr(llm, "chat", lambda m, t: model(m, t) if model.responses else st.stop())
    monkeypatch.setenv("STATE_DIR", str(tmp_path / "state"))
    app = AppTest.from_file(str(APP), default_timeout=30).run()

    def controls():
        return [*app.chat_input, *app.selectbox, *app.toggle, *app.button, *app.checkbox, *app.get("feedback")]

    app.chat_input[0].set_value("What should I learn?").run()
    assert len(app.checkbox) == 2 and not any(c.disabled for c in app.checkbox)   # usable when idle
    kinds_when_idle = {type(c).__name__ for c in controls()}

    app.chat_input[0].set_value("Tell me more").run()
    assert {type(c).__name__ for c in controls()} == kinds_when_idle   # all drawn before the model runs
    still_open = [c for c in controls() if not getattr(c, "disabled", None) and not c.proto.disabled]
    assert still_open == []
