import json

from assistant.tools import BLOCKED, ERROR, EXECUTED, OK, PENDING, run_tool


# --- privacy --------------------------------------------------------------------

def test_profile_returns_only_the_signed_in_employee(make_session):
    result = run_tool(make_session("E001"), "get_my_profile", {})
    assert result.status == OK
    assert result.data["name"] == "Maya Lin"
    assert "Priya" not in json.dumps(result.data)


def test_profile_cannot_be_asked_for_someone_else(make_session):
    result = run_tool(make_session("E001"), "get_my_profile", {"employee_id": "E002"})
    assert result.status == ERROR
    assert "Priya" not in json.dumps(result.data)


# --- retrieval ------------------------------------------------------------------

def test_job_search_marks_skills_the_employee_has_and_lacks(make_session):
    session = make_session("E001")
    result = run_tool(session, "search_jobs", {"query": "data engineer"})
    j02 = next(r for r in result.data["results"] if r["id"] == "J02")
    assert "sql" in j02["you_have"]
    assert {"python", "airflow"} <= set(j02["you_lack"])
    assert "J02" in session.retrieved_ids


def test_course_search_flags_completed_courses(make_session):
    result = run_tool(make_session("E001"), "search_courses", {"query": "sql"})
    c01 = next(r for r in result.data["results"] if r["id"] == "C01")
    assert c01["already_completed"] is True


def test_course_details_say_in_words_which_prerequisites_are_not_taken(make_session):
    """With only missing_prerequisites: ["C03"], the model said Maya 'already has' C03 (10 of 10 runs)."""
    status = run_tool(make_session("E001"), "get_course_details", {"course_id": "C06"}).data["prerequisite_status"]
    assert "has not taken C03 Python for Data" in status
    assert "before this course" in status


def test_course_details_say_when_prerequisites_are_done(make_session):
    status = run_tool(make_session("E001"), "get_course_details", {"course_id": "C02"}).data["prerequisite_status"]
    assert "has completed C01 SQL Fundamentals" in status
    assert "not taken" not in status


def test_course_details_say_when_the_course_itself_is_completed(make_session):
    status = run_tool(make_session("E001"), "get_course_details", {"course_id": "C01"}).data["prerequisite_status"]
    assert "has already completed this course" in status


def test_course_details_say_an_enrolled_prerequisite_is_not_finished(make_session):
    session = make_session("E001")
    session.approve(["C03"])
    assert run_tool(session, "enroll_in_course", {"course_id": "C03"}).status == EXECUTED
    status = run_tool(session, "get_course_details", {"course_id": "C06"}).data["prerequisite_status"]
    assert "is enrolled in C03 Python for Data but has not finished it" in status
    assert "has not taken" not in status


def test_empty_search_suggests_valid_skill_names(make_session):
    result = run_tool(make_session(), "search_courses", {"query": "basketball"})
    assert result.data["results"] == []
    assert "Python" in result.data["hint"]


def test_unknown_tool_is_an_error(make_session):
    assert run_tool(make_session(), "delete_everything", {}).status == ERROR


# --- enrollment consent gate --------------------------------------------------------

def test_enroll_without_approval_is_pending_and_writes_nothing(make_session, store):
    session = make_session("E001")
    session.requestable_course_ids = {"C03"}   # the employee asked about it this turn
    result = run_tool(session, "enroll_in_course", {"course_id": "C03"})
    assert result.status == PENDING
    assert store.enrollments() == []
    assert session.requested_course_ids == {"C03"}


def test_enroll_after_approval_executes_and_persists(make_session, store):
    session = make_session("E001")
    session.approve(["C03"])
    result = run_tool(session, "enroll_in_course", {"course_id": "C03"})
    assert result.status == EXECUTED
    assert [e["course_id"] for e in store.enrollments()] == ["C03"]
    assert "C03" not in session.approved_course_ids  # approval is used up


def test_approval_covers_only_the_approved_course(make_session, store):
    session = make_session("E001")
    session.approve(["C03"])
    session.requestable_course_ids = {"C09"}   # asked about, not approved
    assert run_tool(session, "enroll_in_course", {"course_id": "C09"}).status == PENDING
    assert store.enrollments() == []


def test_cannot_enroll_in_a_completed_course(make_session):
    session = make_session("E001")
    session.approve(["C01"])
    assert run_tool(session, "enroll_in_course", {"course_id": "C01"}).status == BLOCKED


def test_cannot_enroll_twice(make_session):
    session = make_session("E001")
    session.approve(["C03"])
    run_tool(session, "enroll_in_course", {"course_id": "C03"})
    session.approve(["C03"])
    assert run_tool(session, "enroll_in_course", {"course_id": "C03"}).status == BLOCKED


def test_missing_prerequisite_blocks_enrollment(make_session, store):
    session = make_session("E002")  # Priya: completed C03, not C04
    session.approve(["C05"])        # C05 needs C03 and C04
    result = run_tool(session, "enroll_in_course", {"course_id": "C05"})
    assert result.status == BLOCKED
    assert result.data["missing_prerequisites"] == ["C04"]
    assert store.enrollments() == []


def test_prerequisite_approved_in_same_batch_is_enrolled_first(make_session, store):
    """Enrolling C05 first used to save C05 alone, trusting the model to enroll C04 afterwards."""
    session = make_session("E002")
    session.approve(["C04", "C05"])
    result = run_tool(session, "enroll_in_course", {"course_id": "C05"})  # order should not matter
    assert result.status == EXECUTED
    assert result.data["start_after"] == ["C04"]
    assert result.data["also_enrolled"] == ["C04"]
    assert [e["course_id"] for e in store.enrollments()] == ["C04", "C05"]
    assert session.approved_course_ids == set()
    assert run_tool(session, "enroll_in_course", {"course_id": "C04"}).status == BLOCKED  # already enrolled


def test_prerequisite_chain_is_enrolled_in_order(make_session, store):
    session = make_session("E001")                 # Maya: has C01 only
    session.approve(["C07", "C05", "C04", "C03"])  # C07 <- C05 <- C03, C04
    assert run_tool(session, "enroll_in_course", {"course_id": "C07"}).status == EXECUTED
    assert [e["course_id"] for e in store.enrollments()] == ["C03", "C04", "C05", "C07"]


def test_unapproved_prerequisite_anywhere_in_the_chain_saves_nothing(make_session, store):
    session = make_session("E001")
    session.approve(["C07", "C05", "C03"])        # C04 is not approved
    result = run_tool(session, "enroll_in_course", {"course_id": "C07"})
    assert result.status == BLOCKED
    assert result.data["missing_prerequisites"] == ["C04"]
    assert store.enrollments() == []              # not even the approved C03
    assert session.approved_course_ids == {"C07", "C05", "C03"}


def test_unknown_course_is_an_error(make_session):
    assert run_tool(make_session(), "enroll_in_course", {"course_id": "C99"}).status == ERROR


# --- state isolation ------------------------------------------------------------------

def test_reset_returns_to_seed_state(make_session, store):
    session = make_session("E001")
    session.approve(["C03"])
    run_tool(session, "enroll_in_course", {"course_id": "C03"})
    store.reset()
    assert store.enrollments() == []


def test_feedback_is_stored_and_cleared_by_reset(store):
    store.add_feedback({"employee_id": "E001", "item_id": "C03", "vote": "up"})
    assert [f["vote"] for f in store.feedback()] == ["up"]
    store.reset()
    assert store.feedback() == []


def test_reading_the_profile_is_recorded_for_this_turn_only(make_session):
    session = make_session()
    assert session.profile_read is False
    run_tool(session, "get_my_profile", {})
    assert session.profile_read is True
    session.start_turn()
    assert session.profile_read is False


def test_skill_with_no_course_says_so_instead_of_asking_to_search_again(make_session):
    result = run_tool(make_session("E003"), "search_courses", {"query": "roadmapping"})
    assert result.data["results"] == []
    assert "No course teaches Roadmapping" in result.data["hint"]
    assert "still recommend" in result.data["hint"]
    assert "Search again" not in result.data["hint"]
