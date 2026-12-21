"""The conversation loop: model -> tools -> validation -> reply.

One call to Agent.ask() is one conversation turn. Inside a turn the model may call tools
several times; code decides when the turn ends and what counts as a valid answer.

Decisions made in code, not by the model:
  * Recommendation or chat? If the model searched job postings this turn it is building
    recommendations, so plain text is not accepted: it gets nudged to submit, and after
    MAX_FORMAT_NUDGES the user gets an honest failure message. Otherwise plain text is a
    normal chat reply, e.g. a privacy refusal. A turn that also called enroll_in_course is
    an enrollment, so its text is accepted after the nudges.
  * Approved but not enrolled? If the employee approved a course and the model ends the turn
    without calling enroll_in_course for it, it is reminded once. The reminder grants nothing:
    enroll_in_course still checks the approval itself.
  * Is the submission valid? schema.validate_submission(); errors go back to the model,
    at most MAX_SUBMIT_ATTEMPTS times, then the user gets an honest failure message.
  * When does the loop stop? MAX_MODEL_CALLS_PER_TURN, whatever the model wants.

Conversation memory keeps only what the user saw: their messages and the final replies,
plus the latest recommendations as a numbered list in a separate system message. Tool
chatter, including raw job descriptions with the hidden instruction, is not carried
into later turns.
"""
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable

import re

from assistant import config, intent, llm, prompts
from assistant.schema import (SUBMIT_TOOL_SPEC, AssistantReply, missing_skills_hint, skills_to_add_hint,
                              validate_submission)
from assistant.tools import ERROR, EXECUTED, TOOL_SPECS, Session, run_tool
from assistant.trace import Trace

ChatFn = Callable[[list[dict], list[dict]], llm.LLMResponse]


@dataclass
class TurnResult:
    reply: AssistantReply
    trace: Trace
    failed: bool = False                                          # validation or loop guard gave up
    needs_approval: list[str] = field(default_factory=list)      # model asked to enroll; show the panel
    approved_not_enrolled: dict[str, str] = field(default_factory=dict)  # course ID -> why it was not enrolled


class Agent:
    def __init__(self, session: Session, chat_fn: ChatFn | None = None,
                 injection_defense: bool = config.INJECTION_DEFENSE, session_id: str | None = None):
        self.session = session
        self.chat_fn = chat_fn or llm.chat  # looked up here, not at import, so tests can swap it
        self.injection_defense = injection_defense
        self.session_id = session_id or f"{session.user_id}-{uuid.uuid4().hex[:6]}"
        self.history: list[dict] = []            # compact: user messages + final replies only
        self.last_recommendations: dict | None = None

    # --- public API ----------------------------------------------------------------

    def ask(self, user_message: str, trace: Trace | None = None) -> TurnResult:
        self.session.start_turn()
        self.session.requestable_course_ids |= self._courses_asked_about(user_message)
        trace = trace or Trace(self.session_id, self.session.user_id, user_message)
        messages = [{"role": "system", "content": prompts.SYSTEM_PROMPT},
                    *self._recommendations_context(),
                    *self.history,
                    {"role": "user", "content": user_message}]

        result = self._run_turn(messages, trace, self._classify(user_message, trace))

        result.needs_approval = sorted(self.session.requested_course_ids)
        if result.needs_approval and not result.failed:
            self._state_what_is_enrolled(result)
        self._remember(user_message, result.reply)
        trace.finish(result.reply.model_dump())
        return result

    def approve_and_enroll(self, course_ids: list[str]) -> TurnResult:
        """Called when the employee submits the enrollment panel."""
        store = self.session.store
        titles = [f"{cid} {store.courses[cid]['title']}" for cid in course_ids]
        message = prompts.approval_message(titles)
        trace = Trace(self.session_id, self.session.user_id, message)
        trace.user_action("approve_enrollment", {"course_ids": course_ids})

        self.session.approve(course_ids)
        try:
            result = self.ask(message, trace)
        except Exception:
            self.session.approved_course_ids -= set(course_ids)  # undo exactly this call's approval
            raise

        # Anything still approved was never executed. Report why, and drop the approval
        # so it cannot be used silently in a later turn.
        blocked = {c["args"].get("course_id"): c["result"].get("reason", c["status"])
                   for c in trace.tool_calls("enroll_in_course") if c["status"] != "executed"}
        result.approved_not_enrolled = {
            cid: blocked.get(cid, "The assistant did not try to enroll it.")
            for cid in sorted(self.session.approved_course_ids)}
        self.session.approved_course_ids.clear()
        return result

    # --- the loop ----------------------------------------------------------------------

    def _classify(self, user_message: str, trace: Trace) -> str | None:
        found, response = intent.classify(self.chat_fn, user_message)
        trace.llm_call(response.seconds, response.tokens_in, response.tokens_out, response.finish_reason)
        trace.note(f"Intent: {found or 'unclear, using the old rule'} (model said {response.content[:40]!r}).")
        return found

    def _run_turn(self, messages: list[dict], trace: Trace, turn_intent: str | None = None) -> TurnResult:
        tools = [*TOOL_SPECS, SUBMIT_TOOL_SPEC]
        submit_attempts = nudges = 0
        enroll_nudged = False

        for _ in range(config.MAX_MODEL_CALLS_PER_TURN):
            response = self.chat_fn(messages, tools)
            trace.llm_call(response.seconds, response.tokens_in, response.tokens_out, response.finish_reason)
            if response.tokens_in >= 0.9 * config.CONTEXT_WINDOW:
                trace.note(f"Prompt used {response.tokens_in} tokens, close to the {config.CONTEXT_WINDOW} "
                           "context window: the start of the prompt may be truncated.")

            if not response.tool_calls:
                # Searching jobs used to mean "recommendation turn". A plain question about jobs searches
                # them too, so a clear OTHER intent opts out. Unclear intent keeps the old rule.
                recommending = bool(trace.tool_calls("search_jobs")) and turn_intent != intent.OTHER
                if recommending and nudges < config.MAX_FORMAT_NUDGES:
                    nudges += 1
                    if trace.tool_calls("search_courses"):
                        trace.note("Plain-text answer after searching jobs: nudged to submit.")
                        nudge = prompts.SUBMIT_NUDGE
                    else:
                        trace.note("Plain-text answer before searching courses: nudged to search them.")
                        nudge = prompts.SEARCH_COURSES_NUDGE
                    messages += [{"role": "assistant", "content": response.content},
                                 {"role": "user", "content": nudge}]
                    continue
                not_tried = self._approved_but_not_tried(trace)
                if not_tried and not enroll_nudged:
                    enroll_nudged = True
                    trace.note(f"Approved but enroll_in_course not called: nudged for {', '.join(not_tried)}.")
                    messages += [{"role": "assistant", "content": response.content},
                                 {"role": "user", "content": prompts.enroll_nudge(not_tried)}]
                    continue
                if trace.tool_calls("search_jobs") and turn_intent == intent.OTHER:
                    invented = self._unknown_ids(response.content)
                    if invented:   # the answer skips the recommendation checks, so it gets this one
                        trace.note(f"Plain-text answer names IDs that do not exist: {', '.join(invented)}. "
                                   f"Not shown. The model's text was: {response.content}")
                        return TurnResult(AssistantReply(type="chat", message=prompts.ANSWER_FAILED), trace,
                                          failed=True)
                if recommending and not trace.tool_calls("enroll_in_course"):
                    trace.note(f"Still plain text after {nudges} nudges: not shown, because no check has seen it. "
                               f"The model's text was: {response.content}")
                    failure = AssistantReply(type="chat", message=prompts.RECOMMENDATION_FAILED)
                    return TurnResult(failure, trace, failed=True)
                return TurnResult(AssistantReply(type="chat", message=response.content or "…"), trace)

            messages.append(_assistant_message(response))
            final: TurnResult | None = None
            for call in response.tool_calls:
                if call.name == "submit_recommendations":
                    submit_attempts += 1
                    outcome, final = self._handle_submission(call, submit_attempts, trace)
                else:
                    outcome = self._handle_tool(call, trace)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(outcome)})
            if final:
                return final

        trace.note("Loop guard: too many model calls in one turn.")
        return TurnResult(AssistantReply(type="chat", message=prompts.LOOP_GUARD_MESSAGE), trace, failed=True)

    def _courses_asked_about(self, user_message: str) -> set[str]:
        """Courses the employee may be approving: named by ID, title or a skill it teaches, or shown in the
        latest recommendations, plus their prerequisites. Decided by code, so the model cannot add any."""
        store, msg = self.session.store, user_message.lower()

        def said(phrase: str) -> bool:
            return re.search(rf"\b{re.escape(phrase.lower())}\b", msg) is not None

        asked = {cid for cid, c in store.courses.items()
                 if said(cid) or said(c["title"]) or any(said(store.skill_name(s)) for s in c["skills_taught"])}
        if self.last_recommendations:
            asked |= {c["course_id"] for c in self.last_recommendations["courses"]}
        todo = list(asked)
        while todo:   # prerequisites at any depth
            for p in store.courses[todo.pop()]["prerequisites"]:
                if p not in asked:
                    asked.add(p)
                    todo.append(p)
        return asked

    def _unknown_ids(self, text: str) -> list[str]:
        store = self.session.store
        return sorted({i for i in re.findall(r"\b[CJ]\d{2,}\b", text or "")
                       if i not in store.courses and i not in store.jobs})

    def _approved_but_not_tried(self, trace: Trace) -> list[str]:
        tried = {c["args"].get("course_id") for c in trace.tool_calls("enroll_in_course")}
        return sorted(self.session.approved_course_ids - tried)

    def _handle_tool(self, call: llm.ToolCall, trace: Trace) -> dict:
        started = time.time()
        if call.arguments is None:
            status, data = ERROR, {"error": f"Arguments were not valid JSON: {call.raw_arguments[:200]}"}
        else:
            result = run_tool(self.session, call.name, call.arguments)
            status, data = result.status, result.data
        trace.tool_call(call.name, call.arguments or {}, status, data, time.time() - started)
        return {"status": status, **data}

    def _handle_submission(self, call: llm.ToolCall, attempt: int,
                           trace: Trace) -> tuple[dict, TurnResult | None]:
        if call.arguments is None:
            reply, errors = None, ["The submission was not valid JSON."]
        else:
            submission = call.arguments
            if not submission.get("message"):
                trace.note("Submission had no message: using the default text.")
                submission = {**submission, "message": prompts.DEFAULT_RECOMMENDATION_MESSAGE}
            reply, errors = validate_submission(submission, self.session, self.injection_defense)
        trace.validation(attempt, errors)

        if reply is not None:
            self.last_recommendations = reply.recommendations.model_dump()
            return {"accepted": True}, TurnResult(reply, trace)
        if attempt >= config.MAX_SUBMIT_ATTEMPTS:
            failure = AssistantReply(type="chat", message=prompts.RECOMMENDATION_FAILED)
            return {"accepted": False}, TurnResult(failure, trace, failed=True)
        return {"accepted": False, "errors": errors, "hint": missing_skills_hint(self.session),
                "fix": f"{skills_to_add_hint(self.session, call.arguments)} {prompts.SUBMIT_REJECTED_FIX}".strip()}, None

    def _state_what_is_enrolled(self, result: TurnResult) -> None:
        """Replace the model's text while a course waits for approval; the trace keeps the original."""
        def titles(course_ids: list[str]) -> list[str]:
            return [f"{cid} {self.session.store.courses[cid]['title']}" for cid in course_ids]

        enrolled = [cid for c in result.trace.tool_calls("enroll_in_course") if c["status"] == EXECUTED
                    for cid in [*c["result"].get("also_enrolled", []), c["args"]["course_id"]]]
        result.trace.note(f"Waiting for approval: code wrote the reply. The model's text was: {result.reply.message}")
        message = prompts.waiting_for_approval(titles(enrolled), titles(result.needs_approval))
        result.reply = result.reply.model_copy(update={"message": message})

    # --- memory ------------------------------------------------------------------------

    def _remember(self, user_message: str, reply: AssistantReply) -> None:
        """Keep only what the user saw. The recommendations travel separately, see below."""
        self.history += [{"role": "user", "content": user_message},
                         {"role": "assistant", "content": reply.message}]

    def _recommendations_context(self) -> list[dict]:
        if not self.last_recommendations:
            return []
        store = self.session.store
        text = prompts.recommendations_context(
            self.last_recommendations,
            course_titles={cid: c["title"] for cid, c in store.courses.items()},
            job_titles={jid: j["title"] for jid, j in store.jobs.items()})
        return [{"role": "system", "content": text}]


def _assistant_message(response: llm.LLMResponse) -> dict:
    return {"role": "assistant", "content": response.content, "tool_calls": [
        {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.raw_arguments}}
        for c in response.tool_calls]}
