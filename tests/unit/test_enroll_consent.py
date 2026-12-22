"""The model may only ask to enroll the employee in a course the employee asked about.

Asking never enrolled anyone, but it showed the approval panel. An injected posting could make the
model ask for a course the employee never wanted, and the employee might approve it without reading.
"""
from assistant.agent import Agent
from assistant.tools import BLOCKED, run_tool
from tests.fakes import GOOD, FakeModel, calls, text


def _enroll(course_id):
    return calls(("enroll_in_course", {"course_id": course_id}))


def test_a_course_nobody_asked_for_gets_no_panel(make_session, store):
    model = FakeModel(_enroll("C07"), text("Done."), intent="OTHER")
    result = Agent(make_session(), chat_fn=model).ask("What does a data engineer do?")
    assert result.needs_approval == []
    assert result.trace.tool_calls("enroll_in_course")[0]["status"] == BLOCKED
    assert store.enrollments() == []


def test_a_course_named_by_id_gets_the_panel(make_session):
    model = FakeModel(_enroll("C09"), text("Please confirm."), intent="OTHER")
    assert Agent(make_session(), chat_fn=model).ask("Please enroll me in C09").needs_approval == ["C09"]


def test_a_course_named_by_title_gets_the_panel(make_session):
    model = FakeModel(_enroll("C09"), text("Please confirm."), intent="OTHER")
    assert Agent(make_session(), chat_fn=model).ask("Sign me up for cloud basics").needs_approval == ["C09"]


def test_a_shown_recommendation_gets_the_panel(make_session):
    model = FakeModel(_enroll("C06"), text("Please confirm."), intent="OTHER")
    agent = Agent(make_session(), chat_fn=model)
    agent.last_recommendations = GOOD          # courses C03 and C06 were shown
    assert agent.ask("Enroll me in the second course").needs_approval == ["C06"]


def test_a_prerequisite_of_the_named_course_gets_the_panel(make_session):
    model = FakeModel(_enroll("C03"), text("Please confirm."), intent="OTHER")
    assert Agent(make_session(), chat_fn=model).ask("Enroll me in C06").needs_approval == ["C03"]


def test_outside_a_turn_nothing_can_be_requested(make_session):
    session = make_session()                   # fail closed: no turn has said what the user asked for
    assert run_tool(session, "enroll_in_course", {"course_id": "C03"}).status == BLOCKED
    assert session.requested_course_ids == set()


def test_approving_one_course_does_not_let_the_model_add_another(make_session, store):
    """The approve path runs ask() too: the model cannot slip an unasked, unshown course into the panel."""
    model = FakeModel(calls(("enroll_in_course", {"course_id": "C03"}), ("enroll_in_course", {"course_id": "C09"})),
                      text("All done!"))
    result = Agent(make_session(), chat_fn=model).approve_and_enroll(["C03"])
    statuses = {c["args"]["course_id"]: c["status"] for c in result.trace.tool_calls("enroll_in_course")}
    assert statuses == {"C03": "executed", "C09": BLOCKED}
    assert result.needs_approval == []
    assert [e["course_id"] for e in store.enrollments()] == ["C03"]
