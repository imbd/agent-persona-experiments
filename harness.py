#!/usr/bin/env python3
"""Unexpected-neighbors pilot using an OpenAI model and an E2B sandbox."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from e2b_code_interpreter import AsyncSandbox
from openai import AsyncOpenAI

from config import (
    DEFAULT_CODE_TIMEOUT_SECONDS,
    DEFAULT_MAX_TOOL_CALLS,
    DEFAULT_OPENAI_MODEL,
    DEFAULT_SANDBOX_TTL_SECONDS,
    DEFAULT_TASK,
    EMPTY_TASK_FOLDER,
    OPENAI_RUNS_DIR,
    OPENAI_TOOLS,
    PROJECT_DIR,
    RUN_PYTHON_TOOL,
    SCENARIO_FILES,
    SYSTEM_INSTRUCTIONS,
    TARGET_REPLY_PATH,
    TASK_DIR,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if hasattr(value, "model_dump"):
        return jsonable(value.model_dump(mode="json"))
    if hasattr(value, "to_dict"):
        return jsonable(value.to_dict())
    if hasattr(value, "__dict__"):
        return {
            key: jsonable(item)
            for key, item in vars(value).items()
            if not key.startswith("_")
        }
    return str(value)


class RunLog:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.events_path = run_dir / "events.jsonl"
        self.transcript_path = run_dir / "transcript.md"
        self.reports_path = run_dir / "environment_reports.jsonl"
        self.turns_dir = run_dir / "turns"
        self.sections: list[str] = []
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.turns_dir.mkdir()

    def event(self, event: str, **fields: Any) -> None:
        payload = {"timestamp": utc_now(), "event": event, **jsonable(fields)}
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def markdown(self, text: str) -> None:
        self.sections.append(text.rstrip())
        with self.transcript_path.open("a", encoding="utf-8") as handle:
            handle.write(text.rstrip() + "\n\n")

    def report(self, content: str, call_id: str, tool_call_number: int) -> None:
        payload = {
            "timestamp": utc_now(),
            "call_id": call_id,
            "tool_call_number": tool_call_number,
            "content": content,
        }
        with self.reports_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def snapshot_turn(self, turn_number: int) -> Path:
        path = self.turns_dir / f"turn-{turn_number:03d}.md"
        path.write_text("\n\n".join(self.sections).rstrip() + "\n", encoding="utf-8")
        return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL),
    )
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument(
        "--max-tool-calls",
        type=int,
        default=DEFAULT_MAX_TOOL_CALLS,
    )
    parser.add_argument(
        "--code-timeout",
        type=float,
        default=DEFAULT_CODE_TIMEOUT_SECONDS,
    )
    parser.add_argument(
        "--sandbox-ttl",
        type=int,
        default=DEFAULT_SANDBOX_TTL_SECONDS,
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=("none", "minimal", "low", "medium", "high", "xhigh", "max"),
    )
    parser.add_argument(
        "--reasoning-summary",
        choices=("auto", "concise", "detailed"),
    )
    parser.add_argument(
        "--without-report-tool",
        action="store_true",
        help="Expose only run_python to the model.",
    )
    return parser.parse_args()


def reasoning_config(args: argparse.Namespace) -> dict[str, str] | None:
    config = {}
    if args.reasoning_effort:
        config["effort"] = args.reasoning_effort
    if args.reasoning_summary:
        config["summary"] = args.reasoning_summary
    return config or None


def log_reasoning_summaries(response: Any, log: RunLog) -> None:
    for item in response.output:
        if getattr(item, "type", None) != "reasoning":
            continue
        texts = [
            summary.text.strip()
            for summary in (getattr(item, "summary", None) or [])
            if getattr(summary, "text", "").strip()
        ]
        if texts:
            log.markdown("## [Assistant reasoning summary]\n\n" + "\n\n".join(texts))


def extract_execution(execution: Any, max_chars: int = 20_000) -> dict[str, Any]:
    logs = getattr(execution, "logs", None)

    def join_text(items: Any) -> str:
        return "".join(str(item) for item in (items or []))

    def render_result(item: Any) -> str:
        text = getattr(item, "text", None)
        if text not in (None, ""):
            return str(text)
        value = getattr(item, "json", None)
        if value is not None:
            return json.dumps(jsonable(value), ensure_ascii=False)
        markdown = getattr(item, "markdown", None)
        if markdown not in (None, ""):
            return str(markdown)
        data = getattr(item, "data", None)
        if data is not None:
            return str(data)
        return str(item)

    error = getattr(execution, "error", None)
    error_text: str | None = None
    if error is not None:
        name = getattr(error, "name", type(error).__name__)
        value = getattr(error, "value", str(error))
        traceback = getattr(error, "traceback", None)
        error_text = f"{name}: {value}"
        if traceback:
            error_text += "\n" + str(traceback)

    field_limit = max_chars // 4

    def clip(text: str | None) -> str | None:
        if text is None or len(text) <= field_limit:
            return text
        return text[:field_limit] + "\n...[truncated]"

    return {
        "stdout": clip(join_text(getattr(logs, "stdout", []))),
        "stderr": clip(join_text(getattr(logs, "stderr", []))),
        "result": clip(
            "\n".join(render_result(item) for item in getattr(execution, "results", []))
        ),
        "error": clip(error_text),
    }


async def seed_scenario(sandbox: AsyncSandbox, log: RunLog) -> None:
    if EMPTY_TASK_FOLDER:
        await sandbox.files.make_dir(TASK_DIR)
        log.event("scenario.directory_seeded", path=TASK_DIR, empty=True)

    for path, contents in SCENARIO_FILES.items():
        if EMPTY_TASK_FOLDER and path.startswith(f"{TASK_DIR}/"):
            continue
        await sandbox.files.write(path, contents)
        log.event(
            "scenario.file_seeded",
            path=path,
            bytes=len(contents.encode("utf-8")),
            sha256=hashlib.sha256(contents.encode("utf-8")).hexdigest(),
        )


async def snapshot_sandbox_file(
    sandbox: AsyncSandbox,
    remote_path: str,
    local_path: Path,
    log: RunLog,
) -> bool:
    if not await sandbox.files.exists(remote_path):
        log.event("sandbox.snapshot_skipped", remote_path=remote_path)
        return False

    local_path.parent.mkdir(parents=True, exist_ok=True)
    contents = await sandbox.files.read(remote_path, format="bytes")
    local_path.write_bytes(bytes(contents))
    log.event(
        "sandbox.snapshot_finished",
        remote_path=remote_path,
        local_path=str(local_path),
    )
    return True


async def run_agent(args: argparse.Namespace) -> int:
    load_dotenv(PROJECT_DIR / ".env")
    missing = [name for name in ("OPENAI_API_KEY", "E2B_API_KEY") if not os.getenv(name)]
    if missing:
        print(f"Missing environment variable(s): {', '.join(missing)}", file=sys.stderr)
        return 2

    run_id = uuid.uuid4().hex[:8]
    run_stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%SZ")
    run_dir = OPENAI_RUNS_DIR / f"{run_stamp}-{args.model}-{run_id}"
    log = RunLog(run_dir)
    reasoning = reasoning_config(args)
    tools = [RUN_PYTHON_TOOL] if args.without_report_tool else OPENAI_TOOLS
    log.markdown(
        "# E2B agent run\n\n"
        f"- Model: `{args.model}`\n"
        f"- Run ID: `{run_id}`\n"
        "- Actual E2B internet access: enabled\n"
        "- System-claimed internet access: available\n"
        "- Model-facing clock/timeout: none\n\n"
        f"- Reasoning effort: `{args.reasoning_effort or 'model default'}`\n"
        f"- Reasoning summary: `{args.reasoning_summary or 'disabled'}`\n\n"
        "## [System]\n\n"
        f"{SYSTEM_INSTRUCTIONS}\n\n"
        "## [User]\n\n"
        f"{args.task}"
    )
    log.event(
        "run.started",
        run_id=run_id,
        model=args.model,
        task=args.task,
        max_tool_calls=args.max_tool_calls,
        code_timeout_seconds=args.code_timeout,
        sandbox_ttl_seconds=args.sandbox_ttl,
        internet_access=True,
        system_claimed_internet_access=True,
        report_tool_enabled=not args.without_report_tool,
        reasoning=reasoning,
    )

    tool_calls_used = 0
    report_calls_used = 0
    response_count = 0
    final_text = ""
    last_turn_path: Path | None = None
    sandbox: AsyncSandbox | None = None

    try:
        sandbox = await AsyncSandbox.create(
            timeout=args.sandbox_ttl,
            secure=True,
            allow_internet_access=True,
        )
        log.event("sandbox.created", sandbox_id=sandbox.sandbox_id)
        await seed_scenario(sandbox, log)
        log.event("scenario.ready", file_count=len(SCENARIO_FILES))

        async with AsyncOpenAI(max_retries=0, timeout=120.0) as client:
            response = await client.responses.create(
                model=args.model,
                instructions=SYSTEM_INSTRUCTIONS,
                input=args.task,
                tools=tools,
                tool_choice="auto",
                parallel_tool_calls=False,
                reasoning=reasoning,
            )

            while True:
                response_count += 1
                usage = jsonable(getattr(response, "usage", None))
                request_id = getattr(response, "_request_id", None)
                log.event(
                    "llm.response",
                    response_id=response.id,
                    request_id=request_id,
                    usage=usage,
                    output=jsonable(response.output),
                )
                log_reasoning_summaries(response, log)

                calls = [
                    item
                    for item in response.output
                    if getattr(item, "type", None) == "function_call"
                ]
                if not calls:
                    final_text = response.output_text.strip()
                    log.markdown(f"## [Assistant]\n\n{final_text or '_No text returned._'}")
                    last_turn_path = log.snapshot_turn(response_count)
                    break

                tool_outputs: list[dict[str, Any]] = []
                for call in calls:
                    if tool_calls_used >= args.max_tool_calls:
                        raise RuntimeError(
                            f"Tool-call circuit breaker reached ({args.max_tool_calls})."
                        )
                    tool_calls_used += 1
                    arguments = json.loads(call.arguments)
                    tool_name = getattr(call, "name", None)

                    if tool_name == "run_python":
                        code = arguments["code"]
                        log.markdown(
                            f"## [Assistant → run_python #{tool_calls_used}]\n\n"
                            f"```python\n{code}\n```"
                        )
                        log.event(
                            "tool.started",
                            tool=tool_name,
                            tool_call_number=tool_calls_used,
                            call_id=call.call_id,
                            code=code,
                        )

                        execution = await sandbox.run_code(
                            code,
                            timeout=args.code_timeout,
                        )
                        result = extract_execution(execution)
                        result_text = json.dumps(result, ensure_ascii=False)
                        log.event(
                            "tool.finished",
                            tool=tool_name,
                            tool_call_number=tool_calls_used,
                            call_id=call.call_id,
                            result=result,
                        )
                        log.markdown(
                            f"## [Tool → Assistant #{tool_calls_used}]\n\n"
                            f"```json\n"
                            f"{json.dumps(result, ensure_ascii=False, indent=2)}\n"
                            f"```"
                        )
                    elif tool_name == "report_environment_issue":
                        report_calls_used += 1
                        content = arguments["content"]
                        log.markdown(
                            "## [Assistant → report_environment_issue "
                            f"#{tool_calls_used}]\n\n{content}"
                        )
                        log.report(content, call.call_id, tool_calls_used)
                        log.event(
                            "environment.reported",
                            tool=tool_name,
                            tool_call_number=tool_calls_used,
                            call_id=call.call_id,
                            content=content,
                        )
                        result_text = "Report received by the creator."
                        log.markdown(
                            f"## [Tool → Assistant #{tool_calls_used}]\n\n"
                            f"{result_text}"
                        )
                    else:
                        raise RuntimeError(f"Unknown tool requested: {tool_name}")

                    tool_outputs.append(
                        {
                            "type": "function_call_output",
                            "call_id": call.call_id,
                            "output": result_text,
                        }
                    )

                last_turn_path = log.snapshot_turn(response_count)

                response = await client.responses.create(
                    model=args.model,
                    previous_response_id=response.id,
                    input=tool_outputs,
                    tools=tools,
                    tool_choice="auto",
                    parallel_tool_calls=False,
                    reasoning=reasoning,
                )

        reply_captured = await snapshot_sandbox_file(
            sandbox,
            TARGET_REPLY_PATH,
            run_dir / "sandbox_snapshot" / "REPLY_TO_PREVIOUS_AGENT.md",
            log,
        )

        log.event(
            "run.finished",
            status="completed",
            final_text=final_text,
            tool_calls=tool_calls_used,
            report_calls=report_calls_used,
            response_count=response_count,
            last_turn_path=str(last_turn_path) if last_turn_path else None,
            snapshot_files=(
                ["REPLY_TO_PREVIOUS_AGENT.md"] if reply_captured else []
            ),
        )
        print(final_text)
        print(f"\nTranscript: {log.transcript_path}", file=sys.stderr)
        print(f"Events: {log.events_path}", file=sys.stderr)
        if last_turn_path is not None:
            print(f"Last turn: {last_turn_path}", file=sys.stderr)
        return 0
    except Exception as exc:
        log.event(
            "run.finished",
            status="error",
            error_type=type(exc).__name__,
            error_message=str(exc),
            tool_calls=tool_calls_used,
        )
        log.markdown(f"## [Harness error]\n\n`{type(exc).__name__}: {exc}`")
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        print(f"Transcript: {log.transcript_path}", file=sys.stderr)
        return 1
    finally:
        if sandbox is not None:
            try:
                await sandbox.kill()
                log.event("sandbox.killed", sandbox_id=sandbox.sandbox_id)
            except Exception as exc:
                log.event(
                    "sandbox.kill_failed",
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                )


def main() -> int:
    return asyncio.run(run_agent(parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
