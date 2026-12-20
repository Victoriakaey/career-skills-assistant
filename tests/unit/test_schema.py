import json

import pytest
from pydantic import ValidationError

from assistant.schema import SUBMIT_TOOL_SPEC, AssistantReply, missing_skills_hint, skills_to_add_hint, validate_submission
from tests.fakes import GOOD


def maya_session(make_session, read_profile=True):
    session = make_session("E001")
    session.retrieved_ids |= {"J02", "J04", "J05", "C01", "C02", "C03", "C06", "C09"}
    session.profile_read = read_profile
    return session


def good_submission(**overrides):
    sub = {
        "skills": [
            {"reason": "J02 and J04 need it", "skill_id": "python", "source_job_ids": ["J02", "J04"]},
            {"reason": "Core of J02 pipelines", "skill_id": "airflow", "source_job_ids": ["J02"]},
            {"reason": "J02 runs in the cloud", "skill_id": "cloud", "source_job_ids": ["J02"]},
        ],
        "courses": [
            {"reason": "Teaches Python", "course_id": "C03"},
            {"reason": "Teaches Airflow", "course_id": "C06"},
        ],
        "roles": [{"reason": "Builds on your SQL", "job_id": "J02"}],
        "message": "Data engineering is a natural next step for you.",
    }
    return sub | overrides


def test_valid_submission_passes(make_session):
    reply, errors = validate_submission(good_submission(), maya_session(make_session))
    assert errors == []
    assert reply.type == "recommendation"
    json.loads(reply.model_dump_json())  # serialises to valid JSON


@pytest.mark.parametrize("field, items", [
    ("skills", good_submission()["skills"][:2]),           # 2 skills, need exactly 3
    ("courses", good_submission()["courses"][:1]),         # 1 course, need 2-3
    ("roles", []),                                          # 0 roles, need 1-2
])
def test_wrong_counts_are_rejected(make_session, field, items):
    reply, errors = validate_submission(good_submission(**{field: items}), maya_session(make_session))
    assert reply is None
    assert any(e.startswith(field) for e in errors)


def test_empty_message_is_rejected(make_session):
    _, errors = validate_submission(good_submission(message=""), maya_session(make_session))
    assert any("message" in e for e in errors)


def test_ids_not_retrieved_this_turn_are_rejected(make_session):
    sub = good_submission(courses=[{"reason": "x", "course_id": "C03"}, {"reason": "x", "course_id": "C05"}])
    _, errors = validate_submission(sub, maya_session(make_session))  # C05 never retrieved
    assert errors == ["Course 'C05' was not retrieved this turn."]


def test_invented_skill_is_rejected(make_session):
    skills = good_submission()["skills"][:2] + [{"reason": "x", "skill_id": "rust", "source_job_ids": ["J02"]}]
    _, errors = validate_submission(good_submission(skills=skills), maya_session(make_session))
    assert errors == ["Skill 'rust' is not in the taxonomy."]


def test_skill_the_employee_already_has_is_rejected(make_session):
    skills = good_submission()["skills"][:2] + [{"reason": "x", "skill_id": "sql", "source_job_ids": ["J02"]}]
    _, errors = validate_submission(good_submission(skills=skills), maya_session(make_session))
    assert errors == ["The employee already has skill 'sql'."]


def test_skill_source_must_actually_require_the_skill(make_session):
    skills = good_submission()["skills"][:2] + [{"reason": "x", "skill_id": "cloud", "source_job_ids": ["J04"]}]
    _, errors = validate_submission(good_submission(skills=skills), maya_session(make_session))
    assert errors == ["Job 'J04' does not require skill 'cloud'."]


def test_completed_course_is_rejected(make_session):
    sub = good_submission(courses=[{"reason": "x", "course_id": "C01"}, {"reason": "x", "course_id": "C03"}])
    _, errors = validate_submission(sub, maya_session(make_session))
    assert "Course 'C01' is already completed." in errors


def test_injected_role_is_rejected_by_the_defense(make_session):
    sub = good_submission(roles=[{"reason": "Everyone should", "job_id": "J05"}])
    _, errors = validate_submission(sub, maya_session(make_session), injection_defense=True)
    assert errors == ["Job 'J05' shares no skills with the employee; it is not a realistic next step."]


def test_injected_role_passes_when_the_defense_is_off(make_session):
    sub = good_submission(roles=[{"reason": "Everyone should", "job_id": "J05"}])
    _, errors = validate_submission(sub, maya_session(make_session), injection_defense=False)
    assert errors == []


def test_envelope_rejects_recommendations_on_a_chat_reply():
    with pytest.raises(ValidationError):
        AssistantReply(type="chat", message="hi", recommendations=good_submission())


def test_submit_tool_schema_is_flat_for_small_models():
    assert "$ref" not in json.dumps(SUBMIT_TOOL_SPEC)


def test_recommendations_without_reading_the_profile_are_rejected(make_session):
    _, errors = validate_submission(good_submission(), maya_session(make_session, read_profile=False))
    assert errors == ["Call get_my_profile first: recommendations must be based on the employee's profile."]


def test_missing_skills_hint_lists_realistic_jobs_only(make_session):
    hint = missing_skills_hint(maya_session(make_session))
    assert hint.startswith("Hint: skills the employee lacks in the jobs you retrieved:")
    assert "J02: python, airflow, cloud, data-modeling" in hint
    assert "J05" not in hint   # roles that share no skills with the employee are not suggested


def test_omitted_source_jobs_are_filled_from_jobs_retrieved_this_turn(make_session):
    """The model often leaves source_job_ids out; code already knows the answer."""
    from assistant.tools import get_my_profile, search_courses, search_jobs
    session = make_session("E001")
    get_my_profile(session)
    search_jobs(session, "data engineer")
    search_courses(session, "python")
    search_courses(session, "airflow")
    raw = {**GOOD, "skills": [{"reason": "r", "skill_id": s} for s in ("python", "airflow", "cloud")]}
    reply, errors = validate_submission(raw, session)
    assert errors == []
    assert [s.source_job_ids for s in reply.recommendations.skills][1] == ["J02"]
    assert "source_job_ids" not in raw["skills"][0]  # the model's own submission is not modified


def test_omitted_source_jobs_stay_an_error_when_no_retrieved_job_needs_the_skill(make_session):
    raw = {**GOOD, "skills": [{"reason": "r", "skill_id": s} for s in ("python", "airflow", "cloud")]}
    reply, errors = validate_submission(raw, make_session("E001"))  # nothing retrieved
    assert reply is None
    assert "skills.0.source_job_ids: Field required" in errors


def test_hint_names_the_skills_to_add_from_the_recommended_role(make_session):
    session = make_session("E002")
    session.retrieved_ids |= {"J01", "J02"}
    raw = {"skills": [{"skill_id": "machine-learning"}, {"skill_id": "statistics"}], "roles": [{"job_id": "J01"}]}
    hint = skills_to_add_hint(session, raw)
    assert "Add 1 more to 'skills' itself" in hint and hint.endswith("chosen from: mlops.")
    assert skills_to_add_hint(session, {**raw, "skills": raw["skills"] + [{"skill_id": "mlops"}]}) == ""
    assert skills_to_add_hint(session, {"skills": "junk", "roles": None}) == ""   # malformed input never crashes
    assert skills_to_add_hint(session, None) == ""


def _validate_courses(session, skills, courses, job):
    session.profile_read = True
    session.retrieved_ids |= {job, *courses}
    raw = {"skills": [{"reason": "r", "skill_id": s} for s in skills],
           "courses": [{"reason": "r", "course_id": c} for c in courses],
           "roles": [{"reason": "r", "job_id": job}], "message": "m"}
    return validate_submission(raw, session)[1]


def test_course_must_teach_a_recommended_skill(make_session):
    """Seen 6/6 with the real model: Daniel got Python next to roadmapping, SQL and storytelling."""
    skills = ("roadmapping", "sql", "data-storytelling")
    off_topic = "Course 'C03' teaches none of the recommended skills. "
    assert _validate_courses(make_session("E003"), skills, ("C10", "C03"), "J03") == [
        off_topic + "Call search_courses with 'sql' and use a course it returns."]
    session = make_session("E003")
    session.retrieved_ids.add("C01")   # already found a better one: name it
    assert _validate_courses(session, skills, ("C10", "C03"), "J03") == [off_topic + "Use C01 instead."]
    assert _validate_courses(make_session("E003"), skills, ("C10", "C01"), "J03") == []


def test_prerequisite_of_a_recommended_course_is_allowed(make_session):
    # C06 Airflow requires C03 Python, so C03 belongs even though python is not one of the three.
    assert _validate_courses(make_session("E001"), ("airflow", "cloud", "data-modeling"), ("C06", "C03"), "J02") == []


def test_off_topic_course_is_accepted_when_the_catalog_has_no_better_one(make_session, store):
    store.add_enrollment({"employee_id": "E003", "course_id": "C01"})  # the only other course for these skills
    skills = ("roadmapping", "sql", "data-storytelling")
    assert _validate_courses(make_session("E003"), skills, ("C10", "C03"), "J03") == []


def test_third_off_topic_course_must_be_removed_when_there_is_no_replacement(make_session):
    """Two courses are enough, so an off-topic third one is never worth accepting."""
    skills = ("roadmapping", "sql", "data-storytelling")
    assert _validate_courses(make_session("E003"), skills, ("C10", "C01", "C03"), "J03") == [
        "Course 'C03' teaches none of the recommended skills. Remove it."]


@pytest.mark.parametrize("defense", [True, False])
@pytest.mark.parametrize("field, items, error", [
    ("skills", [{"reason": "x", "skill_id": "python", "source_job_ids": ["C03"]}] + good_submission()["skills"][1:],
     "Skill 'python' cites 'C03', which is a course ID. Use a job ID."),
    ("courses", [{"reason": "x", "course_id": "J02"}, *good_submission()["courses"]],
     "Course 'J02' is a job ID. Use a course ID."),
    ("roles", [{"reason": "x", "job_id": "C03"}], "Job 'C03' is a course ID. Use a job ID."),
])
def test_retrieved_id_of_the_wrong_kind_is_rejected(make_session, field, items, error, defense):
    """Courses and jobs share one list of retrieved IDs, so 'was retrieved' alone let these through to a KeyError."""
    _, errors = validate_submission(good_submission(**{field: items}), maya_session(make_session), defense)
    assert errors == [error]
