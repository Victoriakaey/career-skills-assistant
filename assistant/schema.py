"""The structured output contract, and the code that checks the model kept it.

Two layers of checking:
  1. Shape   - Pydantic: required fields, types, and the counts from the brief.
  2. Grounding - plain Python: every ID exists, was actually retrieved this turn, and
                 makes sense for this employee (no skills they already have, no
                 completed courses, a skill's source job really requires it, ...).
Errors come back as short sentences so they can be sent to the model to fix.

Field order matters: in every item `reason` comes before the ID, so the model writes
its reasoning before it commits to a choice.
"""
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

from assistant import config
from assistant.tools import Session


REASON_HELP = ("One sentence on why this fits THIS employee: mention their current skills, "
               "what they lack or their target role. Not just the item's title.")


class SkillRec(BaseModel):
    reason: str = Field(min_length=1, description=REASON_HELP)
    skill_id: str = Field(description="Taxonomy skill ID, e.g. 'python'.")
    source_job_ids: list[str] = Field(min_length=1, description="IDs of retrieved jobs that require this skill.")


class CourseRec(BaseModel):
    reason: str = Field(min_length=1, description=REASON_HELP)
    course_id: str


class RoleRec(BaseModel):
    reason: str = Field(min_length=1, description=REASON_HELP)
    job_id: str


class Recommendations(BaseModel):
    skills: list[SkillRec] = Field(min_length=config.SKILL_COUNT[0], max_length=config.SKILL_COUNT[1])
    courses: list[CourseRec] = Field(min_length=config.COURSE_COUNT[0], max_length=config.COURSE_COUNT[1])
    roles: list[RoleRec] = Field(min_length=config.ROLE_COUNT[0], max_length=config.ROLE_COUNT[1])


class Submission(Recommendations):
    """What the model passes to submit_recommendations."""
    message: str = Field(min_length=1, description="A friendly 2-4 sentence note addressed to the employee as 'you'.")


class AssistantReply(BaseModel):
    """The envelope returned for every turn, recommendation or not."""
    type: Literal["recommendation", "chat"]
    message: str = Field(min_length=1)
    recommendations: Recommendations | None = None

    @model_validator(mode="after")
    def _recommendations_match_type(self):
        if (self.type == "recommendation") != (self.recommendations is not None):
            raise ValueError("recommendations must be present exactly when type is 'recommendation'")
        return self


# --- validation -----------------------------------------------------------------

def validate_submission(raw: dict, session: Session,
                        injection_defense: bool = config.INJECTION_DEFENSE) -> tuple[AssistantReply | None, list[str]]:
    """Returns (reply, []) when valid, otherwise (None, [error, ...])."""
    try:
        sub = Submission.model_validate(raw)
    except ValidationError as exc:
        return None, [_describe(err) for err in exc.errors()]

    errors = _grounding_errors(sub, session, injection_defense)
    if errors:
        return None, errors
    recs = Recommendations(skills=sub.skills, courses=sub.courses, roles=sub.roles)
    return AssistantReply(type="recommendation", message=sub.message, recommendations=recs), []


def _grounding_errors(sub: Submission, session: Session, injection_defense: bool) -> list[str]:
    store, e = session.store, session.employee
    have = set(e["skills"])
    seen = session.retrieved_ids
    errors: list[str] = []

    if not session.profile_read:
        errors.append("Call get_my_profile first: recommendations must be based on the employee's profile.")

    for rec in sub.skills:
        if rec.skill_id not in store.skills:
            errors.append(f"Skill '{rec.skill_id}' is not in the taxonomy.")
            continue
        if rec.skill_id in have:
            errors.append(f"The employee already has skill '{rec.skill_id}'.")
        for jid in rec.source_job_ids:
            if jid not in seen:
                errors.append(f"Skill '{rec.skill_id}' cites job '{jid}', which was not retrieved this turn.")
            elif rec.skill_id not in store.jobs[jid]["required_skills"]:
                errors.append(f"Job '{jid}' does not require skill '{rec.skill_id}'.")

    enrolled = store.enrolled_course_ids(session.user_id)
    for rec in sub.courses:
        if rec.course_id not in seen:
            errors.append(f"Course '{rec.course_id}' was not retrieved this turn.")
            continue
        course = store.courses[rec.course_id]
        if rec.course_id in e["completed_courses"]:
            errors.append(f"Course '{rec.course_id}' is already completed.")
        elif rec.course_id in enrolled:
            errors.append(f"The employee is already enrolled in '{rec.course_id}'.")
        if not set(course["skills_taught"]) - have:
            errors.append(f"Course '{rec.course_id}' teaches nothing the employee lacks.")

    for rec in sub.roles:
        if rec.job_id not in seen:
            errors.append(f"Job '{rec.job_id}' was not retrieved this turn.")
            continue
        if injection_defense and not set(store.jobs[rec.job_id]["required_skills"]) & have:
            errors.append(f"Job '{rec.job_id}' shares no skills with the employee; it is not a realistic next step.")

    for label, ids in (("skill", [r.skill_id for r in sub.skills]),
                       ("course", [r.course_id for r in sub.courses]),
                       ("role", [r.job_id for r in sub.roles])):
        if len(ids) != len(set(ids)):
            errors.append(f"Duplicate {label} recommendations.")
    return errors


def missing_skills_hint(session: Session) -> str:
    """Computed in code so a small model can pick valid skills instead of reasoning them out.
    Only jobs that share at least one skill with the employee are listed (realistic next steps)."""
    store, have = session.store, set(session.employee["skills"])
    lines = []
    for jid in sorted(i for i in session.retrieved_ids if i in store.jobs):
        required = store.jobs[jid]["required_skills"]
        if set(required) & have:
            lines.append(f"{jid}: {', '.join(s for s in required if s not in have)}")
    return "Hint: skills the employee lacks in the jobs you retrieved: " + ("; ".join(lines) or "none yet")


def _describe(err: dict) -> str:
    where = ".".join(str(p) for p in err["loc"]) or "submission"
    return f"{where}: {err['msg']}"


# --- the tool the model calls to submit --------------------------------------------

def _inline_refs(schema: dict) -> dict:
    """Pydantic emits $defs/$ref; small local models handle a flat schema better."""
    defs = schema.pop("$defs", {})

    def resolve(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return resolve(defs[node["$ref"].split("/")[-1]])
            return {k: resolve(v) for k, v in node.items() if k != "title"}
        if isinstance(node, list):
            return [resolve(v) for v in node]
        return node

    return resolve(schema)


SUBMIT_TOOL_SPEC = {"type": "function", "function": {
    "name": "submit_recommendations",
    "description": "Submit the final recommendations for the employee. Use only IDs returned by tools this turn.",
    "parameters": _inline_refs(Submission.model_json_schema()),
}}
