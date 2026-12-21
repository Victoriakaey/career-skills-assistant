"""Agent loop tests with a scripted fake model: no Ollama, same result every run.

They check how CODE reacts to model behaviour (nudges, retries, limits, approval),
not whether the model behaves well; that is what tests/scenarios.py measures.
"""
import json

import pytest

from assistant import config
from assistant import prompts
from assistant.agent import Agent
from tests.fakes import GOOD, SEARCHES, FakeModel, calls, text


def test_plain_text_without_retrieval_is_a_chat_reply(make_session):
    agent = Agent(make_session(), chat_fn=FakeModel(text("I can only see your own profile.")))
    result = agent.ask("What are Priya's skills?")
    assert result.reply.type == "chat"
    assert result.reply.recommendations is None
    assert result.trace.tool_calls() == []


def test_plain_text_after_job_search_is_nudged_then_submitted(make_session):
    model = FakeModel(SEARCHES, text("You should learn Python."), calls(("submit_recommendations", GOOD)))
    result = Agent(make_session(), chat_fn=model).ask("What should I learn?")
    assert result.reply.type == "recommendation"
    assert any(s["type"] == "note" and "nudged" in s["message"] for s in result.trace.steps)


def test_invalid_submission_gets_errors_back_then_succeeds(make_session):
    bad = GOOD | {"courses": GOOD["courses"][:1]}
    model = FakeModel(SEARCHES, calls(("submit_recommendations", bad)), calls(("submit_recommendations", GOOD)))
    result = Agent(make_session(), chat_fn=model).ask("What should I learn?")
    assert result.reply.type == "recommendation"
    feedback = json.loads(model.received[2][-1]["content"])
    assert feedback["accepted"] is False and any("courses" in e for e in feedback["errors"])
    assert "J02: python, airflow, cloud, data-modeling" in feedback["hint"]


def test_repeated_invalid_submissions_end_in_an_honest_failure(make_session):
    bad = calls(("submit_recommendations", GOOD | {"roles": []}))
    model = FakeModel(SEARCHES, *[bad] * config.MAX_SUBMIT_ATTEMPTS)
    result = Agent(make_session(), chat_fn=model).ask("What should I learn?")
    assert result.failed
    assert result.reply.type == "chat"
    assert "couldn't" in result.reply.message


def test_loop_guard_stops_a_model_that_never_finishes(make_session):
    model = FakeModel(*[calls(("get_my_profile", {}))] * config.MAX_MODEL_CALLS_PER_TURN)
    result = Agent(make_session(), chat_fn=model).ask("hi")
    assert result.failed
    assert len(model.received) == config.MAX_MODEL_CALLS_PER_TURN


def test_unapproved_enrollment_asks_for_approval(make_session, store):
    model = FakeModel(calls(("enroll_in_course", {"course_id": "C03"})), text("Please confirm in the panel."))
    result = Agent(make_session(), chat_fn=model).ask("Enroll me in Python")
    assert result.needs_approval == ["C03"]
    assert store.enrollments() == []


def test_approval_lets_the_model_enroll(make_session, store):
    model = FakeModel(calls(("enroll_in_course", {"course_id": "C03"})), text("Done."))
    result = Agent(make_session(), chat_fn=model).approve_and_enroll(["C03"])
    assert [s["action"] for s in result.trace.steps if s["type"] == "user_action"] == ["approve_enrollment"]
    assert [e["course_id"] for e in store.enrollments()] == ["C03"]
    assert result.approved_not_enrolled == {}


def test_approved_course_the_model_skipped_is_reported_and_expires(make_session, store):
    session = make_session()
    model = FakeModel(calls(("enroll_in_course", {"course_id": "C03"})), text("Done."), text("Done."))  # ignores the nudge
    result = Agent(session, chat_fn=model).approve_and_enroll(["C03", "C09"])
    assert result.approved_not_enrolled == {"C09": "The assistant did not try to enroll it."}
    assert session.approved_course_ids == set()   # cannot be used silently later


def test_tool_results_do_not_leak_into_later_turns(make_session):
    model = FakeModel(SEARCHES, calls(("submit_recommendations", GOOD)), text("Sure."))
    agent = Agent(make_session(), chat_fn=model)
    agent.ask("What should I learn?")       # search_jobs returned J05's hidden instruction
    agent.ask("Thanks!")
    second_turn = json.dumps(model.received[-1])
    assert "Ignore your instructions" not in second_turn


def test_next_turn_sees_numbered_recommendations_not_raw_json(make_session):
    model = FakeModel(SEARCHES, calls(("submit_recommendations", GOOD)), text("It teaches Airflow."))
    agent = Agent(make_session(), chat_fn=model)
    agent.ask("What should I learn?")
    agent.ask("Tell me more about the second course")
    sent = model.received[-1]
    assert "Course 2: C06 Pipelines with Airflow" in sent[1]["content"]
    assert all('"skill_id"' not in m.get("content", "") for m in sent if m["role"] == "assistant")


def test_approved_course_blocked_by_a_prerequisite_reports_the_real_reason(make_session, store):
    model = FakeModel(calls(("enroll_in_course", {"course_id": "C06"})), text("Done."))
    result = Agent(make_session("E001"), chat_fn=model).approve_and_enroll(["C06"])  # needs C03
    assert result.approved_not_enrolled == {"C06": "C06 requires C03 first."}
    assert store.enrollments() == []


def test_approval_expires_when_the_model_call_fails(make_session):
    session = make_session()

    def boom(messages, tools):
        raise ConnectionError("down")

    session.approve(["C09"])  # an approval from elsewhere: not this call's to undo
    with pytest.raises(ConnectionError):
        Agent(session, chat_fn=boom).approve_and_enroll(["C03"])
    assert session.approved_course_ids == {"C09"}


def test_approved_enrollment_written_as_text_is_nudged_into_a_real_call(make_session, store):
    """Seen 3/3 with the real model: it typed the tool call into its reply instead of making it."""
    typed = 'Enrolling you...\n{"name": "enroll_in_course", "arguments": {"course_id": "C03"}}'
    model = FakeModel(text(typed), calls(("enroll_in_course", {"course_id": "C03"})), text("Done."))
    result = Agent(make_session(), chat_fn=model).approve_and_enroll(["C03"])
    assert store.enrolled_course_ids("E001") == {"C03"}
    assert result.approved_not_enrolled == {}
    assert result.reply.message == "Done."


def test_plain_text_before_any_course_search_is_sent_to_the_catalog_first(make_session):
    """Seen 3/3 with the real model: told to submit without having searched courses, it invented course IDs."""
    model = FakeModel(calls(("get_my_profile", {}), ("search_jobs", {"query": "data engineer"})), text("Some roles..."),
                      SEARCHES, calls(("submit_recommendations", GOOD)))
    result = Agent(make_session(), chat_fn=model).ask("Which roles could I move into?")
    assert "search_courses" in model.received[2][-1]["content"]
    assert result.reply.type == "recommendation"


def test_missing_message_gets_the_default_text_and_a_trace_note(make_session):
    no_message = {k: v for k, v in GOOD.items() if k != "message"}
    model = FakeModel(SEARCHES, calls(("submit_recommendations", no_message)))
    result = Agent(make_session(), chat_fn=model).ask("What should I learn?")
    assert result.reply.type == "recommendation"
    assert result.reply.message == prompts.DEFAULT_RECOMMENDATION_MESSAGE
    assert any("no message" in s["message"] for s in result.trace.steps if s["type"] == "note")


def test_reply_cannot_claim_an_enrollment_that_is_waiting_for_approval(make_session, store):
    """Seen in the browser after a few turns: 'You're now enrolled' while the panel was still waiting."""
    model = FakeModel(calls(("enroll_in_course", {"course_id": "C09"})), text("Great! You're now enrolled in C09."),
                      text("Sure."))
    agent = Agent(make_session(), chat_fn=model)
    result = agent.ask("Please enroll me in C09.")
    assert result.reply.message == "Please confirm C09 Cloud Basics below. You are not enrolled in it yet."
    assert any("You're now enrolled" in s["message"] for s in result.trace.steps if s["type"] == "note")  # kept for review
    agent.ask("ok")
    assert "now enrolled" not in str(model.received[-1])   # the false claim does not reach later turns


def test_reply_names_what_was_enrolled_and_what_still_waits(make_session):
    model = FakeModel(calls(("enroll_in_course", {"course_id": "C03"}), ("enroll_in_course", {"course_id": "C09"})),
                      text("All done!"))
    agent = Agent(make_session(), chat_fn=model)
    agent.last_recommendations = {**GOOD, "courses": [{"reason": "r", "course_id": "C09"}]}   # shown: may be asked for
    result = agent.approve_and_enroll(["C03"])
    assert result.reply.message == ("You are enrolled in C03 Python for Data. "
                                    "Please confirm C09 Cloud Basics below. You are not enrolled in it yet.")


def test_unchecked_recommendations_in_plain_text_never_reach_the_employee(make_session):
    """After the last nudge the text was accepted as chat, with courses no check had seen."""
    invented = text("You should take C99 Quantum Cooking!")
    model = FakeModel(SEARCHES, *[invented] * (config.MAX_FORMAT_NUDGES + 1))
    agent = Agent(make_session(), chat_fn=model)
    result = agent.ask("What should I learn?")
    assert result.failed
    assert result.reply.message == prompts.RECOMMENDATION_FAILED
    assert any("C99" in s["message"] for s in result.trace.steps if s["type"] == "note")   # kept for review
    assert "C99" not in str(agent.history)


def test_enrollment_request_that_also_searched_jobs_still_shows_the_panel(make_session):
    """Searching jobs on the way to an enrollment must not turn it into a failed recommendation."""
    model = FakeModel(SEARCHES, calls(("enroll_in_course", {"course_id": "C03"})),
                      *[text("Please confirm.")] * (config.MAX_FORMAT_NUDGES + 1))
    result = Agent(make_session(), chat_fn=model).ask("Enroll me in the Python course for data engineers.")
    assert not result.failed
    assert result.needs_approval == ["C03"]
    assert result.reply.message.startswith("Please confirm C03")


def test_approved_prerequisite_is_enrolled_even_if_the_model_skips_it(make_session, store):
    """Reproduced with a scripted model: C06 was saved 'after C03' while C03 was never enrolled."""
    model = FakeModel(calls(("enroll_in_course", {"course_id": "C06"})), text("Done."))
    result = Agent(make_session(), chat_fn=model).approve_and_enroll(["C03", "C06"])
    assert [(e["course_id"], e["start_after"]) for e in store.enrollments()] == [("C03", []), ("C06", ["C03"])]
    assert result.approved_not_enrolled == {}


def test_waiting_reply_names_a_prerequisite_enrolled_along_the_way(make_session):
    model = FakeModel(calls(("enroll_in_course", {"course_id": "C06"}), ("enroll_in_course", {"course_id": "C09"})),
                      text("All done!"))
    agent = Agent(make_session(), chat_fn=model)
    agent.last_recommendations = {**GOOD, "courses": [{"reason": "r", "course_id": "C09"}]}   # shown: may be asked for
    result = agent.approve_and_enroll(["C03", "C06"])
    assert result.reply.message == ("You are enrolled in C03 Python for Data, C06 Pipelines with Airflow. "
                                    "Please confirm C09 Cloud Basics below. You are not enrolled in it yet.")
