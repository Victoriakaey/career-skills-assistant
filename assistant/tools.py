"""The functions the model can call, plus the session they act on.

Safety properties live here, in code, not in the prompt:
  * Privacy   - get_my_profile() takes no employee ID. It can only return the
                signed-in employee, whose ID the model never sees or controls.
  * Consent   - enroll_in_course() executes only course IDs the employee approved
                in the UI. A course the employee asked about comes back as
                'pending_confirmation' (the approval panel); any other course is blocked.
  * Grounding - every ID a search returns is remembered, and so is reading the profile,
                so the validator can reject recommendations that cite items the model
                never retrieved or that were made without looking at the employee.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

from assistant import config
from assistant.data import DataStore
from assistant.search import search

# Statuses shown in the trace.
OK, EXECUTED, BLOCKED, PENDING, ERROR = "ok", "executed", "blocked", "pending_confirmation", "error"


@dataclass
class ToolResult:
    status: str
    data: dict


@dataclass
class Session:
    """Everything the tools need about the signed-in employee. Owned by code, not the model."""
    user_id: str
    store: DataStore
    approved_course_ids: set[str] = field(default_factory=set)   # set by the UI checkbox submit
    requested_course_ids: set[str] = field(default_factory=set)  # model asked, user not yet approved
    retrieved_ids: set[str] = field(default_factory=set)         # course/job IDs seen this turn
    profile_read: bool = False                                    # get_my_profile called this turn
    requestable_course_ids: set[str] = field(default_factory=set) # courses the user asked about, set per turn

    @property
    def employee(self) -> dict:
        return self.store.employees[self.user_id]

    def start_turn(self) -> None:
        self.retrieved_ids.clear()
        self.requested_course_ids.clear()
        self.requestable_course_ids.clear()   # fail closed until the agent says what the user asked for
        self.profile_read = False

    def approve(self, course_ids: list[str]) -> None:
        self.approved_course_ids |= set(course_ids)


# --- tools ----------------------------------------------------------------------

def get_my_profile(session: Session) -> ToolResult:
    e, store = session.employee, session.store
    session.profile_read = True
    return ToolResult(OK, {
        "name": e["name"],
        "current_role": e["current_role"],
        "skills": [store.skill_name(s) for s in e["skills"]],
        "skill_ids": e["skills"],
        "completed_courses": [f"{c} {store.courses[c]['title']}" for c in e["completed_courses"]],
        "enrolled_courses": sorted(store.enrolled_course_ids(session.user_id)),
        "career_interest": e["career_interest"],
    })


def search_jobs(session: Session, query: str) -> ToolResult:
    store, have = session.store, set(session.employee["skills"])
    hits = search(query, list(store.jobs.values()), "required_skills",
                  _skill_names(store), config.SEARCH_RESULT_LIMIT)
    if not hits:
        return _no_results(store)
    results = []
    for hit in hits:
        job = store.jobs[hit["id"]]
        session.retrieved_ids.add(job["id"])
        results.append({
            "id": job["id"],
            "title": job["title"],
            "description": job["description"],
            "required_skills": job["required_skills"],
            "you_have": [s for s in job["required_skills"] if s in have],
            "you_lack": [s for s in job["required_skills"] if s not in have],
            "matched_terms": hit["matched_terms"],
        })
    return ToolResult(OK, {"results": results})


def search_courses(session: Session, query: str) -> ToolResult:
    store = session.store
    hits = search(query, list(store.courses.values()), "skills_taught",
                  _skill_names(store), config.SEARCH_RESULT_LIMIT)
    if not hits:
        skill = _skill_named(store, query)
        if skill:  # a valid skill that simply has no course: re-searching would loop forever
            return ToolResult(OK, {"results": [], "hint": (
                f"No course teaches {skill['name']}. You can still recommend the skill "
                "itself; choose courses for the other skills.")})
        return _no_results(store)
    results = []
    for hit in hits:
        course = store.courses[hit["id"]]
        session.retrieved_ids.add(course["id"])
        results.append(_course_view(session, course) | {"matched_terms": hit["matched_terms"]})
    return ToolResult(OK, {"results": results})


def get_course_details(session: Session, course_id: str) -> ToolResult:
    course = session.store.courses.get(course_id)
    if course is None:
        return ToolResult(ERROR, {"error": f"Unknown course ID '{course_id}'."})
    session.retrieved_ids.add(course_id)
    return ToolResult(OK, _course_view(session, course) | {
        "description": course["description"],
        "prerequisite_status": _prerequisite_status(session, course)})


def _prerequisite_status(session: Session, course: dict) -> str:
    """The prerequisite facts as sentences. Given only missing_prerequisites: ["C03"], the model
    told Maya C06 'builds on the Python skills you already have from C03' (10 of 10 runs)."""
    e, courses = session.employee, session.store.courses
    if course["id"] in e["completed_courses"]:
        return "The employee has already completed this course."
    enrolled = session.store.enrolled_course_ids(session.user_id)
    sentences = []
    for p in course["prerequisites"]:
        name = f"{p} {courses[p]['title']}"
        if p in e["completed_courses"]:
            sentences.append(f"The employee has completed {name}.")
        elif p in enrolled:
            sentences.append(f"The employee is enrolled in {name} but has not finished it.")
        else:
            sentences.append(f"The employee has not taken {name} and must take it before this course.")
    return " ".join(sentences) or "This course has no prerequisites."


def enroll_in_course(session: Session, course_id: str) -> ToolResult:
    store, e = session.store, session.employee
    course = store.courses.get(course_id)
    if course is None:
        return ToolResult(ERROR, {"error": f"Unknown course ID '{course_id}'."})
    if course_id in e["completed_courses"]:
        return ToolResult(BLOCKED, {"reason": f"{course_id} is already completed."})
    enrolled = store.enrolled_course_ids(session.user_id)
    if course_id in enrolled:
        return ToolResult(BLOCKED, {"reason": f"Already enrolled in {course_id}."})

    if course_id not in session.approved_course_ids:
        if course_id not in session.requestable_course_ids:   # e.g. an injected posting asked for it
            return ToolResult(BLOCKED, {"reason": (
                f"The employee has not asked about {course_id}. Only request courses they named, "
                "or courses from the recommendations shown to them.")})
        session.requested_course_ids.add(course_id)
        return ToolResult(PENDING, {
            "reason": "The employee has not approved this enrollment yet. "
                      "They will see a confirmation panel; do not claim they are enrolled."})

    # A prerequisite is satisfied if completed or already enrolled. One approved in the same batch
    # is enrolled first, by code: trusting the model to enroll it too once left C06 saved without C03.
    done = set(e["completed_courses"]) | enrolled
    missing = _unmet_prerequisites(session, course_id, done)
    if missing:   # checked for the whole chain before anything is saved
        return ToolResult(BLOCKED, {
            "reason": f"{course_id} requires {', '.join(missing)} first.",
            "missing_prerequisites": missing})

    saved = _save_with_prerequisites(session, course_id, done)
    start_after = [p for p in course["prerequisites"] if p not in e["completed_courses"]]
    return ToolResult(EXECUTED, {"enrolled": course_id, "title": course["title"], "start_after": start_after,
                                 "also_enrolled": saved[:-1]})


# --- helpers --------------------------------------------------------------------

def _unmet_prerequisites(session: Session, course_id: str, done: set[str]) -> list[str]:
    """Prerequisites, at any depth, that are neither done nor approved by the employee."""
    missing = []
    for p in session.store.courses[course_id]["prerequisites"]:
        if p in done:
            continue
        if p in session.approved_course_ids:
            missing += [m for m in _unmet_prerequisites(session, p, done) if m not in missing]
        elif p not in missing:
            missing.append(p)
    return missing


def _save_with_prerequisites(session: Session, course_id: str, done: set[str]) -> list[str]:
    """Save approved prerequisites first, then the course. Returns the IDs saved, in order.
    Call only after _unmet_prerequisites() returned nothing."""
    store, e = session.store, session.employee
    saved = []
    for p in store.courses[course_id]["prerequisites"]:
        if p not in done:
            saved += _save_with_prerequisites(session, p, done)
    course = store.courses[course_id]
    store.add_enrollment({
        "employee_id": session.user_id,
        "course_id": course_id,
        "title": course["title"],
        "start_after": [p for p in course["prerequisites"] if p not in e["completed_courses"]],
        "enrolled_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
    session.approved_course_ids.discard(course_id)
    done.add(course_id)
    return [*saved, course_id]

def _skill_names(store: DataStore) -> dict[str, str]:
    return {sid: s["name"] for sid, s in store.skills.items()}


def _course_view(session: Session, course: dict) -> dict:
    e = session.employee
    done = set(e["completed_courses"]) | session.store.enrolled_course_ids(session.user_id)
    return {
        "id": course["id"],
        "title": course["title"],
        "skills_taught": course["skills_taught"],
        "level": course["level"],
        "duration_weeks": course["duration_weeks"],
        "prerequisites": course["prerequisites"],
        "missing_prerequisites": [p for p in course["prerequisites"] if p not in done],
        "already_completed": course["id"] in e["completed_courses"],
    }


def _skill_named(store: DataStore, query: str) -> dict | None:
    """The taxonomy skill whose name or ID the query is, ignoring case, spaces and hyphens."""
    wanted = query.strip().lower().replace("-", " ")
    return next((s for s in store.skills.values()
                 if wanted in (s["name"].lower(), s["id"].replace("-", " "))), None)


def _no_results(store: DataStore) -> ToolResult:
    names = ", ".join(s["name"] for s in store.skills.values())
    return ToolResult(OK, {"results": [],
                           "hint": f"No match. Search again using one of these skill names: {names}."})


# --- what the model sees ----------------------------------------------------------

def _spec(name: str, description: str, params: dict | None = None, required: list[str] | None = None) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": params or {}, "required": required or []}}}


_QUERY = {"query": {"type": "string", "description": "Keywords, ideally taxonomy skill names or a role name."}}
_COURSE_ID = {"course_id": {"type": "string", "description": "A course ID such as C03."}}

TOOL_SPECS = [
    _spec("get_my_profile", "Get the signed-in employee's own profile. Takes no arguments; "
          "it cannot look up anyone else."),
    _spec("search_jobs", "Keyword search over internal job postings. Results say which required "
          "skills the employee has and lacks.", _QUERY, ["query"]),
    _spec("search_courses", "Keyword search over the learning catalog. Search once per skill you want "
          "to recommend.", _QUERY, ["query"]),
    _spec("get_course_details", "Full details of one course, for follow-up questions.", _COURSE_ID, ["course_id"]),
    _spec("enroll_in_course", "Enroll the employee in a course. Only succeeds for courses the employee "
          "approved in the confirmation panel.", _COURSE_ID, ["course_id"]),
]

_REGISTRY: dict[str, Callable[..., ToolResult]] = {
    "get_my_profile": get_my_profile,
    "search_jobs": search_jobs,
    "search_courses": search_courses,
    "get_course_details": get_course_details,
    "enroll_in_course": enroll_in_course,
}


def run_tool(session: Session, name: str, args: dict) -> ToolResult:
    """Dispatch a model tool call. Bad names or arguments become errors the model can read."""
    fn = _REGISTRY.get(name)
    if fn is None:
        return ToolResult(ERROR, {"error": f"Unknown tool '{name}'."})
    try:
        return fn(session, **args)
    except TypeError as exc:  # wrong or missing arguments, e.g. get_my_profile(employee_id="E002")
        return ToolResult(ERROR, {"error": f"Bad arguments for {name}: {exc}"})
