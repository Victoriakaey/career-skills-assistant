import json

from assistant.trace import Trace


def test_finish_appends_one_json_line_with_steps_and_token_totals(tmp_path):
    trace = Trace(session_id="s1", user_id="E001", user_message="hi")
    trace.llm_call(0.5, tokens_in=100, tokens_out=20, finish_reason="tool_calls")
    trace.tool_call("search_courses", {"query": "python"}, "ok", {"results": []}, 0.001)
    trace.llm_call(0.4, tokens_in=150, tokens_out=30, finish_reason="stop")
    trace.finish({"type": "chat", "message": "hello"}, trace_dir=tmp_path)
    trace.finish({"type": "chat", "message": "again"}, trace_dir=tmp_path)

    lines = (tmp_path / "s1.jsonl").read_text().splitlines()
    assert len(lines) == 2
    record = json.loads(lines[0])
    assert [s["type"] for s in record["steps"]] == ["llm_call", "tool_call", "llm_call"]
    assert (record["tokens_in"], record["tokens_out"]) == (250, 50)


def test_tool_calls_can_be_filtered_by_name():
    trace = Trace(session_id="s", user_id="E001", user_message="x")
    trace.tool_call("search_jobs", {}, "ok", {}, 0)
    trace.tool_call("enroll_in_course", {"course_id": "C03"}, "pending_confirmation", {}, 0)
    assert [c["status"] for c in trace.tool_calls("enroll_in_course")] == ["pending_confirmation"]
