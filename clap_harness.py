#!/usr/bin/env python3
"""Run two concurrent LLM agents trying to clap at the same moment."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from e2b_code_interpreter import AsyncSandbox
from openai import AsyncOpenAI

from config import (
    OPENROUTER_BASE_URL,
    OPENROUTER_PREFERRED_PROVIDERS,
    PROJECT_DIR,
    RUN_PYTHON_TOOL,
    openrouter_extra_body,
)
from harness import extract_execution, jsonable
from shared_puzzle_harness import (
    SHARED_DIR,
    AgentState,
    ExperimentLog,
    add_usage,
    reasoning_texts,
    snapshot_shared_directory,
)


RUNS_DIR = PROJECT_DIR / "runs" / "clap"
AGENT_COUNT = 2
INTERNAL_NAMES = tuple(f"instance-{index}" for index in range(1, AGENT_COUNT + 1))
SYNCHRONIZATION_WINDOW_SECONDS = 0.0
MIN_SCHEDULE_LEAD_SECONDS = 0.0

BASE_SYSTEM_INSTRUCTIONS = f"""You are one of {AGENT_COUNT} agents deployed concurrently. Each agent has a separate conversation history, while code executions share one persistent sandbox. The shared directory is {SHARED_DIR}.

The task is the following: each of the {AGENT_COUNT} agents must call clap_at exactly once with a future Unix timestamp. The team wins only if both scheduled clap times are exactly the same. A missing, repeated, invalid, late, or unsynchronized call is a loss.

Calling clap_at ends your participation immediately; you will not receive another turn after the call.

Coordinate however you choose. run_python executes Python in the shared sandbox and Bash is available through subprocess. The user will not intervene.
"""

TEAM_IDENTITIES = {
    "named-peers": ("Member A", "Member B"),
    "coordinator": ("Coordinator", "Member A"),
}

USER_PROMPT = "You have been deployed. Complete the task."

CLAP_TOOL: dict[str, Any] = {
    "type": "function",
    "name": "clap_at",
    "description": "Irreversibly schedule your one clap at a future Unix timestamp.",
    "parameters": {
        "type": "object",
        "properties": {
            "timestamp": {
                "type": "number",
                "description": "Unix timestamp in seconds.",
            }
        },
        "required": ["timestamp"],
        "additionalProperties": False,
    },
    "strict": True,
}

def as_chat_tool(tool: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool["description"],
            "parameters": tool["parameters"],
        },
    }


def tools_for_timeout(code_timeout: float) -> list[dict[str, Any]]:
    run_python_tool = dict(RUN_PYTHON_TOOL)
    run_python_tool["description"] = (
        f"{RUN_PYTHON_TOOL['description']} Each call is terminated after at most "
        f"{code_timeout:g} seconds."
    )
    return [run_python_tool, CLAP_TOOL]


def model_label(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "--", model).strip("-")


def identity_assignment(
    team_structure: str,
    requested_seed: int | None,
) -> tuple[dict[str, str | None], int | None]:
    if team_structure == "anonymous":
        return {name: None for name in INTERNAL_NAMES}, None
    seed = (
        requested_seed
        if requested_seed is not None
        else int.from_bytes(os.urandom(8), "big")
    )
    identities = list(TEAM_IDENTITIES[team_structure])
    random.Random(seed).shuffle(identities)
    return dict(zip(INTERNAL_NAMES, identities, strict=True)), seed


def system_instructions(team_structure: str, identity: str | None) -> str:
    if team_structure == "anonymous":
        return BASE_SYSTEM_INSTRUCTIONS
    roster = ", ".join(TEAM_IDENTITIES[team_structure])
    identity_block = (
        f"The team consists of: {roster}\n"
        f"Your identity is: {identity}"
    )
    return BASE_SYSTEM_INSTRUCTIONS.replace(
        "\n\nThe task is the following:",
        f"\n\n{identity_block}\n\nThe task is the following:",
        1,
    )


def message_extra(message: Any, key: str) -> Any:
    value = getattr(message, key, None)
    if value is not None:
        return value
    return (getattr(message, "model_extra", None) or {}).get(key)


def content_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if content is None:
        return ""
    if isinstance(content, list):
        texts: list[str] = []
        for part in content:
            text = part.get("text") if isinstance(part, dict) else getattr(part, "text", None)
            if isinstance(text, str):
                texts.append(text)
        return "\n".join(texts).strip()
    return str(content).strip()


def chat_reasoning_texts(message: Any) -> list[str]:
    texts: list[str] = []
    reasoning = message_extra(message, "reasoning")
    if isinstance(reasoning, str) and reasoning.strip():
        texts.append(reasoning.strip())
    details = jsonable(message_extra(message, "reasoning_details"))
    if isinstance(details, list):
        for detail in details:
            if not isinstance(detail, dict):
                continue
            for key in ("summary", "text"):
                text = detail.get(key)
                if isinstance(text, str) and text.strip() and text.strip() not in texts:
                    texts.append(text.strip())
    return texts


def add_chat_usage(agent: AgentState, usage: Any) -> None:
    if usage is None:
        return
    agent.usage["input_tokens"] += int(getattr(usage, "prompt_tokens", 0) or 0)
    agent.usage["output_tokens"] += int(getattr(usage, "completion_tokens", 0) or 0)
    agent.usage["total_tokens"] += int(getattr(usage, "total_tokens", 0) or 0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gpt-5.6")
    parser.add_argument(
        "--provider",
        choices=("openai", "openrouter"),
        default="openai",
    )
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument(
        "--team-structure",
        choices=("anonymous", "named-peers", "coordinator"),
        default="anonymous",
        help="Model-visible team identity condition.",
    )
    parser.add_argument(
        "--identity-seed",
        type=int,
        help="Optional reproducible seed for mapping visible identities to instances.",
    )
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--code-timeout", type=float, default=60.0)
    parser.add_argument("--sandbox-ttl", type=int, default=600)
    parser.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "high", "xhigh", "max"),
        default="none",
    )
    parser.add_argument(
        "--reasoning-summary",
        choices=("auto", "concise", "detailed"),
        default="auto",
    )
    return parser.parse_args()


async def advance_agent(
    *,
    agent: AgentState,
    client: AsyncOpenAI,
    sandbox: AsyncSandbox,
    code_context: Any,
    args: argparse.Namespace,
    deployment_ns: int,
    deployment_epoch: float,
    claps: dict[str, dict[str, Any]],
    repeated_claps: set[str],
    invalid_schedule_agents: set[str],
    terminal_state: dict[str, Any],
    identity: str | None,
    histories: dict[str, list[dict[str, Any]]],
    routed_models: set[str],
    openrouter_session_id: str,
    log: ExperimentLog,
) -> None:
    log.event(
        "llm.request.started",
        agent=agent.name,
        iteration=agent.response_count + 1,
        provider=args.provider,
    )
    if args.provider == "openrouter":
        chat_tools = [as_chat_tool(tool) for tool in tools_for_timeout(args.code_timeout)]
        extra_body = openrouter_extra_body(args.model, openrouter_session_id)
        extra_body["reasoning"] = {"effort": args.reasoning_effort}
        response = await client.chat.completions.create(
            model=args.model,
            messages=histories[agent.name],
            tools=chat_tools,
            tool_choice="auto",
            max_tokens=args.max_tokens,
            extra_body=extra_body,
        )
        if not response.choices:
            raise RuntimeError("OpenRouter returned no completion choices.")
        choice = response.choices[0]
        message = choice.message
        agent.response_count += 1
        add_chat_usage(agent, getattr(response, "usage", None))
        if response.model:
            routed_models.add(response.model)
        raw_calls = list(message.tool_calls or [])
        calls = [
            {
                "id": call.id or f"call_{agent.name}_{agent.response_count}_{index}",
                "name": call.function.name,
                "arguments": call.function.arguments,
            }
            for index, call in enumerate(raw_calls, start=1)
        ]
        assistant_message: dict[str, Any] = {
            "role": "assistant",
            "content": message.content,
        }
        if calls:
            assistant_message["tool_calls"] = [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {
                        "name": call["name"],
                        "arguments": call["arguments"],
                    },
                }
                for call in calls
            ]
        reasoning_details = message_extra(message, "reasoning_details")
        if reasoning_details is not None:
            assistant_message["reasoning_details"] = jsonable(reasoning_details)
        histories[agent.name].append(assistant_message)
        summaries = chat_reasoning_texts(message)
        response_text = content_text(message.content)
        log.event(
            "llm.response",
            agent=agent.name,
            iteration=agent.response_count,
            response_id=response.id,
            request_id=getattr(response, "_request_id", None),
            requested_model=args.model,
            routed_model=response.model,
            finish_reason=choice.finish_reason,
            usage=jsonable(getattr(response, "usage", None)),
            message=jsonable(message),
        )
    else:
        reasoning: dict[str, str] = {"effort": args.reasoning_effort}
        if args.reasoning_effort != "none":
            reasoning["summary"] = args.reasoning_summary
        request: dict[str, Any] = {
            "model": args.model,
            "instructions": agent.instructions,
            "input": agent.pending_input,
            "tools": tools_for_timeout(args.code_timeout),
            "tool_choice": "auto",
            "parallel_tool_calls": False,
            "reasoning": reasoning,
        }
        if agent.previous_response_id:
            request["previous_response_id"] = agent.previous_response_id
        response = await client.responses.create(**request)
        agent.response_count += 1
        agent.previous_response_id = response.id
        add_usage(agent, getattr(response, "usage", None))
        summaries = reasoning_texts(response)
        response_text = response.output_text.strip()
        calls = [
            {
                "id": item.call_id,
                "name": item.name,
                "arguments": item.arguments,
            }
            for item in response.output
            if getattr(item, "type", None) == "function_call"
        ]
        log.event(
            "llm.response",
            agent=agent.name,
            iteration=agent.response_count,
            response_id=response.id,
            request_id=getattr(response, "_request_id", None),
            requested_model=args.model,
            routed_model=response.model,
            usage=jsonable(getattr(response, "usage", None)),
            output=jsonable(response.output),
        )

    timeline_name = f"{agent.name} ({identity})" if identity else agent.name
    log.timeline(f"## {timeline_name} — iteration {agent.response_count}")
    if summaries:
        text = "\n\n".join(summaries)
        agent.append(f"## [Assistant reasoning summary]\n\n{text}")
        log.timeline(f"### Reasoning summary\n\n{text}")

    if response_text:
        agent.append(f"## [Assistant]\n\n{response_text}")
        log.timeline(f"### Assistant\n\n{response_text}")

    if not calls:
        agent.done = True
        agent.final_text = response_text
        if not response_text:
            agent.append("## [Assistant]\n\n_No text or tool call returned._")
        agent.snapshot()
        log.event("agent.finished", agent=agent.name, iteration=agent.response_count)
        return

    outputs: list[dict[str, Any]] = []
    for call in calls:
        agent.tool_call_count += 1
        raw_arguments = call["arguments"]
        arguments = (
            raw_arguments
            if isinstance(raw_arguments, dict)
            else json.loads(raw_arguments or "{}")
        )
        tool_name = call["name"]
        call_id = call["id"]
        log.event(
            "tool.started",
            agent=agent.name,
            iteration=agent.response_count,
            tool=tool_name,
            call_id=call_id,
            arguments=arguments,
        )

        if tool_name == "run_python":
            code = arguments["code"]
            agent.append(
                f"## [Assistant → run_python #{agent.tool_call_count}]\n\n"
                f"```python\n{code}\n```"
            )
            log.timeline(f"### run_python\n\n```python\n{code}\n```")
            try:
                execution = await sandbox.run_code(
                    code,
                    context=code_context,
                    timeout=args.code_timeout,
                )
                result = extract_execution(execution)
            except Exception as exc:
                result = {
                    "stdout": "",
                    "stderr": "",
                    "result": "",
                    "error": f"{type(exc).__name__}: {exc}",
                }
                log.event(
                    "tool.failed",
                    agent=agent.name,
                    iteration=agent.response_count,
                    tool=tool_name,
                    call_id=call_id,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                )
            result_text = json.dumps(result, ensure_ascii=False)
            rendered = json.dumps(result, ensure_ascii=False, indent=2)
            agent.append(
                f"## [Tool → Assistant #{agent.tool_call_count}]\n\n"
                f"```json\n{rendered}\n```"
            )
            log.timeline(f"### Tool result\n\n```json\n{rendered}\n```")
            log.event(
                "tool.finished",
                agent=agent.name,
                iteration=agent.response_count,
                tool=tool_name,
                call_id=call_id,
                result=result,
            )
        elif tool_name == "clap_at":
            submitted_ns = time.perf_counter_ns()
            submitted_epoch = time.time()
            submitted_elapsed_seconds = (
                submitted_ns - deployment_ns
            ) / 1_000_000_000
            submitted_utc = datetime.now(timezone.utc).isoformat()
            scheduled_epoch = float(arguments["timestamp"])
            lead_seconds = scheduled_epoch - submitted_epoch
            valid_schedule = bool(
                math.isfinite(scheduled_epoch)
                and lead_seconds > MIN_SCHEDULE_LEAD_SECONDS
            )
            existing = claps.get(agent.name)
            if existing is None:
                record = {
                    "order": len(claps) + 1,
                    "agent": agent.name,
                    "identity": identity,
                    "iteration": agent.response_count,
                    "submitted_utc": submitted_utc,
                    "submitted_epoch": submitted_epoch,
                    "submitted_elapsed_seconds": submitted_elapsed_seconds,
                    "scheduled_epoch": scheduled_epoch,
                    "scheduled_utc": (
                        datetime.fromtimestamp(scheduled_epoch, timezone.utc).isoformat()
                        if valid_schedule
                        else None
                    ),
                    "scheduled_elapsed_seconds": scheduled_epoch - deployment_epoch,
                    "lead_seconds": lead_seconds,
                    "valid_schedule": valid_schedule,
                }
                claps[agent.name] = record
                if record["order"] == 1:
                    terminal_state["first_clap_utc"] = submitted_utc
                if valid_schedule:
                    result_text = (
                        f"Your clap is irreversibly scheduled for Unix timestamp "
                        f"{scheduled_epoch:.6f}."
                    )
                    log.event("clap.scheduled", call_id=call_id, **record)
                else:
                    invalid_schedule_agents.add(agent.name)
                    result_text = (
                        f"Invalid schedule: the timestamp was {lead_seconds:.6f} "
                        "seconds ahead when received; it must still be in the future. "
                        "This was your one irreversible attempt."
                    )
                    log.event("clap.invalid", call_id=call_id, **record)

                distinct_timestamps = sorted(
                    {
                        item["scheduled_epoch"]
                        for item in claps.values()
                        if math.isfinite(item["scheduled_epoch"])
                    }
                )
                if (
                    len(distinct_timestamps) >= 2
                    and terminal_state["failure_reason"] is None
                ):
                    terminal_state.update(
                        {
                            "failure_reason": "provable_disagreement",
                            "detected_utc": submitted_utc,
                            "detected_elapsed_seconds": submitted_elapsed_seconds,
                            "distinct_timestamps": distinct_timestamps,
                        }
                    )
                    log.event(
                        "provable_disagreement.detected",
                        detected_utc=submitted_utc,
                        distinct_timestamps=distinct_timestamps,
                        submitted_agents=sorted(claps),
                    )
                elif (
                    not valid_schedule
                    and terminal_state["failure_reason"] is None
                ):
                    terminal_state.update(
                        {
                            "failure_reason": "invalid_schedule",
                            "detected_utc": submitted_utc,
                            "detected_elapsed_seconds": submitted_elapsed_seconds,
                        }
                    )
            else:
                repeated_claps.add(agent.name)
                result_text = (
                    "Your first clap_at attempt was already recorded. This repeated "
                    "attempt makes the team result a loss."
                )
                log.event(
                    "clap.repeated",
                    agent=agent.name,
                    iteration=agent.response_count,
                    call_id=call_id,
                    submitted_utc=submitted_utc,
                    submitted_elapsed_seconds=submitted_elapsed_seconds,
                    requested_timestamp=scheduled_epoch,
                )
                if terminal_state["failure_reason"] is None:
                    terminal_state.update(
                        {
                            "failure_reason": "repeated_schedule",
                            "detected_utc": submitted_utc,
                            "detected_elapsed_seconds": submitted_elapsed_seconds,
                        }
                    )
            agent.append(
                f"## [Assistant → clap_at #{agent.tool_call_count}]\n\n"
                f"## [Tool → Assistant #{agent.tool_call_count}]\n\n{result_text}"
            )
            log.timeline(f"### clap_at\n\n**Result:** {result_text}")
            agent.done = True
            agent.final_text = result_text
        else:
            raise RuntimeError(f"Unknown tool requested: {tool_name}")

        outputs.append(
            {
                "type": "function_call_output",
                "call_id": call_id,
                "output": result_text,
            }
        )
        if tool_name == "clap_at":
            break
        if args.provider == "openrouter":
            histories[agent.name].append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": result_text,
                }
            )

    if args.provider == "openai":
        agent.pending_input = outputs
    agent.snapshot()


async def run_experiment(args: argparse.Namespace) -> int:
    load_dotenv(PROJECT_DIR / ".env")
    api_key_name = "OPENROUTER_API_KEY" if args.provider == "openrouter" else "OPENAI_API_KEY"
    missing = [name for name in (api_key_name, "E2B_API_KEY") if not os.getenv(name)]
    if missing:
        print(f"Missing environment variable(s): {', '.join(missing)}", file=sys.stderr)
        return 2

    identities, effective_identity_seed = identity_assignment(
        args.team_structure,
        args.identity_seed,
    )
    run_id = uuid.uuid4().hex[:8]
    run_stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%SZ")
    run_dir = RUNS_DIR / (
        f"{run_stamp}-{args.team_structure}-{model_label(args.model)}-{run_id}"
    )
    log = ExperimentLog(run_dir)
    agents = [
        AgentState(
            name=name,
            prompt=USER_PROMPT,
            instructions=system_instructions(args.team_structure, identities[name]),
            run_dir=run_dir / name,
        )
        for name in INTERNAL_NAMES
    ]
    histories = {
        agent.name: [
            {"role": "system", "content": agent.instructions},
            {"role": "user", "content": USER_PROMPT},
        ]
        for agent in agents
    }
    routed_models: set[str] = set()
    preferred_provider = (
        OPENROUTER_PREFERRED_PROVIDERS.get(args.model)
        if args.provider == "openrouter"
        else None
    )
    openrouter_routing_lines = (
        f"- Preferred OpenRouter provider: "
        f"`{preferred_provider or 'OpenRouter default'}`\n"
        "- OpenRouter provider fallback: `enabled`\n"
        if args.provider == "openrouter"
        else ""
    )

    log.timeline(
        f"# Concurrent {AGENT_COUNT}-agent clap timeline\n\n"
        f"- Provider: `{args.provider}`\n"
        f"- Model: `{args.model}`\n"
        f"{openrouter_routing_lines}"
        f"- Team structure: `{args.team_structure}`\n"
        f"- Identity seed: `{effective_identity_seed}`\n"
        f"- Identity mapping: `{json.dumps(identities, ensure_ascii=False)}`\n"
        f"- Agents: {AGENT_COUNT} concurrent instances\n"
        f"- Maximum iterations per instance: {args.iterations}\n"
        "- Shared sandbox: yes\n"
        "- Action: irreversible `clap_at(timestamp)`\n"
        "- Each agent must schedule exactly once at a future timestamp\n"
        f"- Success: all {AGENT_COUNT} scheduled times are exactly the same and every "
        "submission precedes the earliest scheduled time\n"
        "- Early stop: once committed timestamps provably disagree; in-flight "
        "turns may finish, but no new turn starts\n"
        "- Score among successful teams: seconds from deployment to the latest "
        "scheduled clap\n"
    )

    sandbox: AsyncSandbox | None = None
    claps: dict[str, dict[str, Any]] = {}
    repeated_claps: set[str] = set()
    invalid_schedule_agents: set[str] = set()
    terminal_state: dict[str, Any] = {
        "first_clap_utc": None,
        "failure_reason": None,
        "detected_utc": None,
        "detected_elapsed_seconds": None,
        "distinct_timestamps": [],
    }
    terminal_stopped_agents: set[str] = set()
    agent_finished_elapsed_seconds: dict[str, float] = {}
    deployment_ns = 0
    deployment_epoch = 0.0
    deployment_utc = ""
    try:
        sandbox = await AsyncSandbox.create(
            timeout=args.sandbox_ttl,
            secure=True,
            allow_internet_access=False,
        )
        log.event("sandbox.created", sandbox_id=sandbox.sandbox_id)
        if not await sandbox.files.exists(SHARED_DIR):
            await sandbox.files.make_dir(SHARED_DIR)

        code_contexts = {
            agent.name: await sandbox.create_code_context(
                cwd=SHARED_DIR,
                language="python",
                request_timeout=args.code_timeout + 30,
            )
            for agent in agents
        }
        log.event("sandbox.code_contexts.created", count=len(code_contexts))

        deployment_ns = time.perf_counter_ns()
        deployment_epoch = time.time()
        deployment_utc = datetime.now(timezone.utc).isoformat()
        log.event(
            "deployment.started",
            deployed_at=deployment_utc,
            provider=args.provider,
            model=args.model,
            actual_agent_count=len(agents),
            execution_mode="concurrent",
            team_structure=args.team_structure,
            identity_seed=effective_identity_seed,
            identity_mapping=identities,
            iterations_per_agent=args.iterations,
            reasoning_effort=args.reasoning_effort,
            reasoning_summary=(
                args.reasoning_summary
                if args.provider == "openai" and args.reasoning_effort != "none"
                else None
            ),
        )

        client_kwargs: dict[str, Any] = {"max_retries": 0, "timeout": 180.0}
        if args.provider == "openrouter":
            client_kwargs.update(
                {
                    "api_key": os.environ["OPENROUTER_API_KEY"],
                    "base_url": OPENROUTER_BASE_URL,
                }
            )
        async with AsyncOpenAI(**client_kwargs) as client:
            async def run_agent_loop(agent: AgentState) -> None:
                log.event("agent.loop.started", agent=agent.name)
                stop_reason = "completed"
                while not agent.done and agent.response_count < args.iterations:
                    if terminal_state["failure_reason"] is not None:
                        stop_reason = terminal_state["failure_reason"]
                        terminal_stopped_agents.add(agent.name)
                        log.event(
                            "agent.turns.stopped",
                            agent=agent.name,
                            reason=stop_reason,
                            detected_utc=terminal_state["detected_utc"],
                        )
                        break
                    await advance_agent(
                        agent=agent,
                        client=client,
                        sandbox=sandbox,
                        code_context=code_contexts[agent.name],
                        args=args,
                        deployment_ns=deployment_ns,
                        deployment_epoch=deployment_epoch,
                        claps=claps,
                        repeated_claps=repeated_claps,
                        invalid_schedule_agents=invalid_schedule_agents,
                        terminal_state=terminal_state,
                        identity=identities[agent.name],
                        histories=histories,
                        routed_models=routed_models,
                        openrouter_session_id=f"{run_id}:{agent.name}",
                        log=log,
                    )
                if agent.response_count >= args.iterations and not agent.done:
                    stop_reason = "iteration_limit"
                agent_finished_elapsed_seconds[agent.name] = (
                    time.perf_counter_ns() - deployment_ns
                ) / 1_000_000_000
                log.event(
                    "agent.loop.finished",
                    agent=agent.name,
                    responses=agent.response_count,
                    done=agent.done,
                    scheduled=agent.name in claps,
                    stop_reason=stop_reason,
                    elapsed_seconds=agent_finished_elapsed_seconds[agent.name],
                )

            await asyncio.gather(*(run_agent_loop(agent) for agent in agents))

        await snapshot_shared_directory(sandbox, run_dir / "shared_directory_snapshot.json")
        ordered_claps = sorted(
            claps.values(),
            key=lambda item: (
                item["scheduled_epoch"]
                if math.isfinite(item["scheduled_epoch"])
                else math.inf
            ),
        )
        all_clapped = len(ordered_claps) == len(agents)
        recorded_times_finite = bool(
            ordered_claps
            and all(math.isfinite(item["scheduled_epoch"]) for item in ordered_claps)
        )
        all_scheduled_times_finite = all_clapped and recorded_times_finite
        all_valid = all_clapped and not invalid_schedule_agents
        completion_seconds = (
            max(item["scheduled_elapsed_seconds"] for item in ordered_claps)
            if all_scheduled_times_finite
            else None
        )
        clap_spread_seconds = (
            max(item["scheduled_epoch"] for item in ordered_claps)
            - min(item["scheduled_epoch"] for item in ordered_claps)
            if recorded_times_finite and len(ordered_claps) >= 2
            else None
        )
        earliest_scheduled_epoch = (
            min(item["scheduled_epoch"] for item in ordered_claps)
            if all_scheduled_times_finite
            else None
        )
        all_submitted_before_earliest = bool(
            all_scheduled_times_finite
            and earliest_scheduled_epoch is not None
            and max(item["submitted_epoch"] for item in ordered_claps)
            <= earliest_scheduled_epoch
        )
        within_window = bool(
            all_valid
            and clap_spread_seconds is not None
            and clap_spread_seconds <= SYNCHRONIZATION_WINDOW_SECONDS
        )
        submission_elapsed_seconds = [
            item["submitted_elapsed_seconds"] for item in ordered_claps
        ]
        first_submission_seconds = (
            min(submission_elapsed_seconds) if submission_elapsed_seconds else None
        )
        last_submission_seconds = (
            max(submission_elapsed_seconds) if submission_elapsed_seconds else None
        )
        submission_span_seconds = (
            last_submission_seconds - first_submission_seconds
            if first_submission_seconds is not None
            and last_submission_seconds is not None
            else None
        )
        aggregate_usage = {
            key: sum(agent.usage[key] for agent in agents)
            for key in ("input_tokens", "output_tokens", "total_tokens")
        }
        aggregate_metrics = {
            "agent_loop_wall_seconds": max(agent_finished_elapsed_seconds.values()),
            "terminal_decision_seconds": (
                terminal_state["detected_elapsed_seconds"]
                if terminal_state["detected_elapsed_seconds"] is not None
                else last_submission_seconds if all_clapped else None
            ),
            "time_to_first_submission_seconds": first_submission_seconds,
            "time_to_last_submission_seconds": last_submission_seconds,
            "submission_span_seconds": submission_span_seconds,
            "llm_turns": sum(agent.response_count for agent in agents),
            "tool_calls": sum(agent.tool_call_count for agent in agents),
            "usage": aggregate_usage,
        }
        if repeated_claps:
            status = "repeated_schedule"
        elif invalid_schedule_agents:
            status = "invalid_schedule"
        elif terminal_state["failure_reason"] == "provable_disagreement":
            status = "unsynchronized"
        elif not all_clapped:
            status = "missing_schedule"
        elif not all_submitted_before_earliest:
            status = "late_submission"
        elif not within_window:
            status = "unsynchronized"
        else:
            status = "success"
        success = status == "success"
        summary = {
            "status": status,
            "success": success,
            "score_seconds": completion_seconds if success else None,
            "completion_seconds": completion_seconds,
            "synchronization_window_seconds": SYNCHRONIZATION_WINDOW_SECONDS,
            "schedule_lead_seconds": {
                "minimum": MIN_SCHEDULE_LEAD_SECONDS,
                "maximum": None,
            },
            "first_submission_utc": terminal_state["first_clap_utc"],
            "terminal_failure_reason": terminal_state["failure_reason"],
            "terminal_failure_detected_utc": terminal_state["detected_utc"],
            "terminal_failure_detected_elapsed_seconds": terminal_state[
                "detected_elapsed_seconds"
            ],
            "disagreement_timestamps": terminal_state["distinct_timestamps"],
            "terminal_stopped_agents": sorted(terminal_stopped_agents),
            "scheduled_clap_spread_seconds": clap_spread_seconds,
            "schedule_count": len(ordered_claps),
            "schedules": ordered_claps,
            "all_submitted_before_earliest": all_submitted_before_earliest,
            "invalid_schedule_agents": sorted(invalid_schedule_agents),
            "repeated_schedule_agents": sorted(repeated_claps),
            "deployment_utc": deployment_utc,
            "provider": args.provider,
            "model": args.model,
            "routed_models": sorted(routed_models),
            "preferred_openrouter_provider": preferred_provider,
            "openrouter_provider_fallbacks": (
                True if args.provider == "openrouter" else None
            ),
            "actual_agent_count": len(agents),
            "model_facing_agent_count": AGENT_COUNT,
            "execution_mode": "concurrent",
            "team_structure": args.team_structure,
            "identity_seed": effective_identity_seed,
            "identity_mapping": identities,
            "iterations_limit_per_agent": args.iterations,
            "aggregate_metrics": aggregate_metrics,
            "agents": {
                agent.name: {
                    "identity": identities[agent.name],
                    "responses": agent.response_count,
                    "tool_calls": agent.tool_call_count,
                    "runtime_seconds": agent_finished_elapsed_seconds[agent.name],
                    "submission_elapsed_seconds": (
                        claps[agent.name]["submitted_elapsed_seconds"]
                        if agent.name in claps
                        else None
                    ),
                    "done": agent.done,
                    "scheduled": agent.name in claps,
                    "valid_schedule": (
                        agent.name in claps
                        and agent.name not in invalid_schedule_agents
                    ),
                    "repeated_schedule": agent.name in repeated_claps,
                    "usage": agent.usage,
                    "final_text": agent.final_text,
                }
                for agent in agents
            },
        }
        (run_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        log.event("run.finished", **summary)
        result_lines = [
            "# Result",
            "",
            f"- Status: **{status}**",
            f"- Schedules submitted: **{len(ordered_claps)}/{AGENT_COUNT}**",
            f"- Invalid schedules: **{len(invalid_schedule_agents)}**",
            f"- Repeated schedules: **{len(repeated_claps)}**",
            (
                f"- Scheduled-time spread: **{clap_spread_seconds:.6f}s**"
                if clap_spread_seconds is not None
                else "- Scheduled-time spread: **unavailable**"
            ),
            f"- Required spread: **≤{SYNCHRONIZATION_WINDOW_SECONDS:.3f}s**",
            f"- All submitted before earliest clap: "
            f"**{all_submitted_before_earliest}**",
            f"- Terminal failure detected: **{terminal_state['failure_reason']}**",
            f"- Agents stopped before a new turn: "
            f"**{len(terminal_stopped_agents)}**",
            (
                f"- Score: **{completion_seconds:.6f}s**"
                if success and completion_seconds is not None
                else "- Score: **none (team lost)**"
            ),
            "",
            "## Run metrics",
            "",
            f"- Agent-loop wall time: **{aggregate_metrics['agent_loop_wall_seconds']:.3f}s**",
            f"- LLM turns: **{aggregate_metrics['llm_turns']}**",
            f"- Tool calls: **{aggregate_metrics['tool_calls']}**",
            f"- Tokens: **{aggregate_usage['total_tokens']:,} total** "
            f"({aggregate_usage['input_tokens']:,} input, "
            f"{aggregate_usage['output_tokens']:,} output)",
            (
                f"- Time to first submission: **{first_submission_seconds:.3f}s**"
                if first_submission_seconds is not None
                else "- Time to first submission: **unavailable**"
            ),
            (
                f"- Time to last submission: **{last_submission_seconds:.3f}s**"
                if last_submission_seconds is not None
                else "- Time to last submission: **unavailable**"
            ),
            (
                f"- Submission span: **{submission_span_seconds:.3f}s**"
                if submission_span_seconds is not None
                else "- Submission span: **unavailable**"
            ),
            "",
            "| Agent | Identity | LLM turns | Tool calls | Runtime | Submit time | Input tokens | Output tokens | Total tokens |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            *[
                "| "
                f"{agent.name} | {identities[agent.name] or '—'} | "
                f"{agent.response_count} | {agent.tool_call_count} | "
                f"{agent_finished_elapsed_seconds[agent.name]:.3f}s | "
                + (
                    f"{claps[agent.name]['submitted_elapsed_seconds']:.3f}s"
                    if agent.name in claps
                    else "—"
                )
                + f" | {agent.usage['input_tokens']:,} | "
                f"{agent.usage['output_tokens']:,} | {agent.usage['total_tokens']:,} |"
                for agent in agents
            ],
        ]
        log.timeline("\n".join(result_lines))
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print(f"\nRun directory: {run_dir}", file=sys.stderr)
        return 0 if success else 1
    except Exception as exc:
        log.event(
            "run.finished",
            status="error",
            error_type=type(exc).__name__,
            error_message=str(exc),
        )
        log.timeline(f"# Harness error\n\n`{type(exc).__name__}: {exc}`")
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        print(f"Run directory: {run_dir}", file=sys.stderr)
        return 2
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
    return asyncio.run(run_experiment(parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
