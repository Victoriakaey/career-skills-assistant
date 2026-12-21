"""A plain question about jobs searches them too. That alone used to make it a recommendation turn,
so the answer was replaced by a failure message. The intent call decides instead."""
import pytest

from assistant import intent, prompts
from assistant.agent import Agent
from tests.fakes import FakeModel, calls, text

JOB_QUESTION = "Are there any data engineer openings right now?"
SEARCH = calls(("search_jobs", {"query": "data engineer"}))


@pytest.mark.parametrize("answer, expected", [
    ("RECOMMEND", intent.RECOMMEND), ("other.", intent.OTHER), (" Other ", intent.OTHER),
    ("ENROLL", None), ("RECOMMEND or OTHER", None), ("", None),
])
def test_only_a_clear_answer_counts(answer, expected):
    assert intent.parse(answer) == expected


def test_a_plain_job_question_gets_its_answer(make_session):
    model = FakeModel(SEARCH, text("Yes: J02 Data Engineer is open."), intent="OTHER")
    result = Agent(make_session(), chat_fn=model).ask(JOB_QUESTION)
    assert (result.failed, result.reply.message) == (False, "Yes: J02 Data Engineer is open.")
    assert len(model.received) == 2          # no nudge to submit recommendations


def test_unclear_intent_keeps_the_old_rule(make_session):
    model = FakeModel(SEARCH, text("J02."), text("J02."), text("J02."), intent="ENROLL")
    result = Agent(make_session(), chat_fn=model).ask(JOB_QUESTION)
    assert result.failed and result.reply.message == prompts.RECOMMENDATION_FAILED


def test_a_recommendation_request_is_still_nudged_to_submit(make_session):
    model = FakeModel(SEARCH, text("Learn Python."), text("Learn Python."), text("Learn Python."), intent="RECOMMEND")
    result = Agent(make_session(), chat_fn=model).ask("What should I learn?")
    assert result.failed and len(model.received) == 4   # search, text, 2 nudged texts, then failure


def test_a_plain_answer_with_an_invented_id_is_not_shown(make_session):
    model = FakeModel(SEARCH, text("J02 is open. Take course C99 first."), intent="OTHER")
    result = Agent(make_session(), chat_fn=model).ask(JOB_QUESTION)
    assert result.failed and result.reply.message == prompts.ANSWER_FAILED


def test_the_intent_call_is_traced(make_session):
    model = FakeModel(text("Hello!"), intent="OTHER")
    result = Agent(make_session(), chat_fn=model).ask("Thanks!")
    notes = [s["message"] for s in result.trace.steps if s["type"] == "note"]
    assert notes[0].startswith("Intent: other")
