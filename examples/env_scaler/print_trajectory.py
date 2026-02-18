"""Pretty print the message trajectory for a given task_id from EnvScaler-SFT-Traj-9K."""

import argparse
import json
import textwrap

from datasets import load_dataset

ROLE_COLORS = {
    "system": "\033[90m",     # gray
    "user": "\033[34m",       # blue
    "assistant": "\033[32m",  # green
    "tool": "\033[33m",       # yellow
}
RESET = "\033[0m"
BOLD = "\033[1m"


def format_content(content: str | None, width: int = 100) -> str:
    if not content:
        return "(empty)"
    try:
        parsed = json.loads(content)
        content = json.dumps(parsed, indent=2)
    except (json.JSONDecodeError, TypeError):
        pass
    return textwrap.fill(content, width=width)


def print_message(idx: int, msg: dict) -> None:
    role = msg.get("role", "unknown")
    color = ROLE_COLORS.get(role, "")
    content = msg.get("content")
    reasoning = msg.get("reasoning_content")
    tool_calls = msg.get("tool_calls")

    print(f"\n{'─' * 110}")
    print(f"{color}{BOLD}[{idx}] {role.upper()}{RESET}")
    print(f"{'─' * 110}")

    if reasoning:
        print(f"\n  {color}[REASONING]{RESET}")
        print(textwrap.indent(format_content(reasoning), "  "))

    if content:
        print(format_content(content))

    if tool_calls:
        for tc in tool_calls:
            fn = tc.get("function", {})
            name = fn.get("name", "?")
            args = fn.get("arguments", "")
            try:
                args = json.dumps(json.loads(args), indent=2)
            except (json.JSONDecodeError, TypeError):
                pass
            print(f"\n  {color}>> tool_call: {BOLD}{name}{RESET}")
            print(textwrap.indent(args, "     "))


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretty print a trajectory by task_id.")
    parser.add_argument("task_id", help="The task_id to look up, e.g. env_7_sft-task_15")
    parser.add_argument("--traj_type", default="non_conversation",
                        help="Trajectory type filter (default: non_conversation)")
    args = parser.parse_args()

    dataset = load_dataset("XXHStudyHard/EnvScaler-SFT-Traj-9K", split="train")

    for row in dataset:
        if row["task_info"]["task_id"] == args.task_id and row["traj_type"] == args.traj_type:
            messages = json.loads(row["messages"])
            print(f"{BOLD}Task ID:{RESET} {args.task_id}")
            print(f"{BOLD}Env ID:{RESET}  {row['task_info']['env_id']}")
            print(f"{BOLD}Steps:{RESET}   {row['steps']}")
            print(f"{BOLD}Messages:{RESET} {len(messages)}")
            for i, msg in enumerate(messages):
                print_message(i, msg)
            return

    print(f"Task ID '{args.task_id}' not found.")


if __name__ == "__main__":
    main()
