"""Terminal chat, for debugging and for running without the UI.

  python -m assistant.cli --user E001
  python -m assistant.cli --user E001 --ask "What skills should I develop next?"

Commands inside the chat:  /approve C03 C06   (same as ticking boxes + submit in the UI)
                           /quit
"""
import argparse
import json

from assistant.agent import Agent, TurnResult
from assistant.data import DataStore
from assistant.tools import Session


def print_turn(result: TurnResult) -> None:
    t = result.trace
    print(f"\n--- trace {t.turn_id}: {t.total_seconds:.1f}s, tokens in/out {t.tokens[0]}/{t.tokens[1]}")
    for step in t.steps:
        if step["type"] == "tool_call":
            print(f"  tool  {step['name']}({json.dumps(step['args'])}) -> {step['status']}")
        elif step["type"] == "validation":
            print(f"  check attempt {step['attempt']}: {'PASS' if step['passed'] else step['errors']}")
        elif step["type"] in ("note", "user_action"):
            print(f"  {step['type']}  {step.get('message') or step.get('detail')}")
    print(f"--- reply ({result.reply.type}{', FAILED' if result.failed else ''})\n")
    print(result.reply.message)
    if result.reply.recommendations:
        print(json.dumps(result.reply.recommendations.model_dump(), indent=2))
    if result.needs_approval:
        print(f"\n[needs approval] /approve {' '.join(result.needs_approval)}")
    if result.approved_not_enrolled:
        for cid, reason in result.approved_not_enrolled.items():
            print(f"\n[warning] not enrolled in {cid}: {reason}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", default="E001", help="signed-in employee ID (simulated login)")
    parser.add_argument("--ask", help="ask one question and exit")
    args = parser.parse_args()

    store = DataStore()
    agent = Agent(Session(user_id=args.user, store=store))
    print(f"Signed in as {store.employees[args.user]['name']} ({args.user}).")

    if args.ask:
        print_turn(agent.ask(args.ask))
        return
    while True:
        text = input("\nyou> ").strip()
        if text in ("/quit", "/exit"):
            break
        if text.startswith("/approve"):
            print_turn(agent.approve_and_enroll(text.split()[1:]))
        elif text:
            print_turn(agent.ask(text))


if __name__ == "__main__":
    main()
