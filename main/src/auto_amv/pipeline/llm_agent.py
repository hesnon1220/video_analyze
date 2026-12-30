from __future__ import annotations

import json
import logging
from typing import Any, Callable

from auto_amv.pipeline import embeddings
from auto_amv.pipeline.director import public_tags
from auto_amv.pipeline.edit_schema import EditSchemaError, public_plan, validate_edit
from auto_amv.pipeline.llm_client import chat_completion
from auto_amv.pipeline.mcp_tools import call_tool

logger = logging.getLogger(__name__)

AGENT_TOOLS = (
    "propose_edit",
    "validate_edit",
    "score_edit",
    "adjust_edit",
    "refine_edit",
    "replace_clip",
    "resize_clip",
    "drop_spikes",
    "set_transition",
)
FORBIDDEN_KEYS = {
    "path",
    "video_path",
    "audio_path",
    "lyrics_path",
    "job_dir",
    "work_dir",
    "output_path",
    "filter",
    "command",
    "shell",
    "api_key",
    "llm_api_key",
}

ChatFn = Callable[..., dict[str, Any]]


def run_cut_agent(
    *,
    videos: list[dict[str, Any]],
    rhythm: dict[str, Any],
    lyrics: list[dict[str, Any]],
    config: dict[str, Any],
    audio_path: str | None = None,
    chat: ChatFn | None = None,
) -> dict[str, Any]:
    runtime = config.get("runtime") or {}
    session = _AgentSession(videos, rhythm, lyrics, config, audio_path)
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are an AMV editor. Use only the provided tools. "
                "Start with propose_edit, then score_edit, then adjust or refine until the cut converges. "
                "You may replace_clip, resize_clip, drop_spikes, or set_transition. "
                "Do not change clips marked locked. Prefer clips marked replace. "
                "Never request file paths, ffmpeg filters, or shell commands. "
                "When the plan is ready, reply with a short confirmation and stop calling tools."
            ),
        },
        {"role": "user", "content": json.dumps(session.public_context(), ensure_ascii=False)},
    ]
    caller = chat or chat_completion
    steps = int(runtime.get("llm_max_tool_steps") or 8)
    trace: list[dict[str, Any]] = []
    for _ in range(max(1, min(steps, 16))):
        body = caller(
            base_url=str(runtime.get("llm_base_url") or ""),
            api_key=str(runtime.get("llm_api_key") or ""),
            model=str(runtime.get("llm_model") or "gpt-4o-mini"),
            messages=messages,
            tools=tool_specs(),
        )
        message = _assistant_message(body)
        tool_calls = message.get("tool_calls") or []
        messages.append(_public_assistant(message))
        if not tool_calls:
            break
        for call in tool_calls:
            name, arguments, call_id = _parse_tool_call(call)
            try:
                result = session.run(name, arguments)
                trace.append({"tool": name, "ok": True})
                content = json.dumps(result, ensure_ascii=False)
            except Exception as exc:
                logger.warning("LLM tool %s failed: %s", name, exc)
                trace.append({"tool": name, "ok": False})
                content = json.dumps({"error": "tool rejected"}, ensure_ascii=False)
            messages.append({"role": "tool", "tool_call_id": call_id, "content": content})
    if session.plan is None:
        raise EditSchemaError("LLM agent did not propose an edit")
    plan = validate_edit(session.plan, videos, float(rhythm.get("duration") or 0.0))
    plan["director_source"] = "llm_mcp"
    plan["agent_trace"] = trace
    return plan


def tool_specs() -> list[dict[str, Any]]:
    empty = {"type": "object", "properties": {}, "additionalProperties": False}
    return [
        _spec("propose_edit", "Create the rough beat-aligned cut from the analyzed scenes.", empty),
        _spec("validate_edit", "Validate the current edit plan.", empty),
        _spec("score_edit", "Score rhythm, continuity, color, and spectrogram fit.", empty),
        _spec("adjust_edit", "Adjust shot choice or clip length from the latest score.", empty),
        _spec("refine_edit", "Repeat score and adjust until the fit converges.", empty),
        _spec(
            "replace_clip",
            "Replace one clip with another unused scene.",
            {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "video_id": {"type": "string"},
                    "scene_id": {"type": "integer"},
                },
                "required": ["index", "video_id", "scene_id"],
                "additionalProperties": False,
            },
        ),
        _spec(
            "resize_clip",
            "Move one clip end onto a nearby beat.",
            {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "timeline_end": {"type": "number"},
                },
                "required": ["index", "timeline_end"],
                "additionalProperties": False,
            },
        ),
        _spec("drop_spikes", "Remove flash or spike clips from the current plan.", empty),
        _spec(
            "set_transition",
            "Set one clip transition to cut, fade, flash, or dissolve.",
            {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "transition": {"type": "string"},
                },
                "required": ["index", "transition"],
                "additionalProperties": False,
            },
        ),
    ]


class _AgentSession:
    def __init__(
        self,
        videos: list[dict[str, Any]],
        rhythm: dict[str, Any],
        lyrics: list[dict[str, Any]],
        config: dict[str, Any],
        audio_path: str | None,
    ):
        self.videos = videos
        self.rhythm = rhythm
        self.lyrics = lyrics
        self.config = config
        self.audio_path = audio_path
        self.plan: dict[str, Any] | None = None
        self.score: dict[str, Any] | None = None

    def public_context(self) -> dict[str, Any]:
        scenes = []
        for video in self.videos:
            for scene in video.get("scenes") or []:
                scenes.append(
                    {
                        "video_id": video.get("id"),
                        "scene_id": scene.get("id"),
                        "start_time": scene.get("start_time"),
                        "end_time": scene.get("end_time"),
                        "duration": scene.get("duration"),
                        "caption": scene.get("caption"),
                        "mood": scene.get("mood"),
                        "shot_scale": scene.get("shot_scale"),
                        "visual_score": scene.get("visual_score"),
                        **public_tags(scene),
                    }
                )
        editing = self.config.get("editing") or {}
        return {
            "duration": self.rhythm.get("duration"),
            "bpm": self.rhythm.get("bpm"),
            "sections": self.rhythm.get("sections") or [],
            "holds": {
                "min": editing.get("hold_min_sec"),
                "target": editing.get("hold_target_sec"),
                "max": editing.get("hold_max_sec"),
            },
            "lyrics": [
                {"start": item.get("start"), "end": item.get("end"), "text": item.get("text")}
                for item in self.lyrics
            ],
            "scenes": scenes,
            "review": (self.config.get("review") or {"clips": []}),
            "tools": list(AGENT_TOOLS),
        }

    def run(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        # Tools run in-process and may read stored vectors. The folder is never sent to the model.
        with embeddings.storage_scope((self.config.get("runtime") or {}).get("work_dir")):
            return self._run(name, arguments)

    def _run(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name not in AGENT_TOOLS:
            raise EditSchemaError("unknown tool")
        _reject_arguments(arguments)
        if name != "propose_edit" and self.plan is None:
            raise EditSchemaError("propose_edit must run first")
        payload = self._payload(arguments)
        if name == "propose_edit":
            self.plan = call_tool(
                "propose_edit",
                {
                    "videos": self.videos,
                    "rhythm": self.rhythm,
                    "config": _public_config(self.config),
                    "lyrics": self.lyrics,

                },
            )
            return public_plan(self.plan)
        if name == "validate_edit":
            self.plan = call_tool("validate_edit", payload)
            return public_plan(self.plan)
        if name == "score_edit":
            self.score = call_tool("score_edit", payload)
            return self.score
        if name == "adjust_edit":
            result = call_tool("adjust_edit", payload)
            self.plan = result["plan"]
            return {"plan": public_plan(self.plan), "actions": result.get("actions") or []}
        if name == "refine_edit":
            result = call_tool("refine_edit", payload)
            self.plan = result["plan"]
            self.score = result.get("score")
            return {"plan": public_plan(self.plan), "score": self.score}
        if name == "drop_spikes":
            result = call_tool("drop_spikes", payload)
            self.plan = result["plan"]
            return {"plan": public_plan(self.plan), "actions": result.get("actions") or []}
        self.plan = call_tool(name, payload)
        return public_plan(self.plan)

    def _payload(self, arguments: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "plan": self.plan,
            "videos": self.videos,
            "rhythm": self.rhythm,
            "duration": self.rhythm.get("duration"),
            "config": _public_config(self.config),
            "score": self.score,
            "audio_path": self.audio_path,
        }
        payload.update(arguments)
        return payload


def _public_config(config: dict[str, Any]) -> dict[str, Any]:
    cleaned = dict(config)
    cleaned.pop("runtime", None)
    return cleaned


def _reject_arguments(arguments: dict[str, Any]) -> None:
    if not isinstance(arguments, dict):
        raise EditSchemaError("tool arguments must be an object")
    stack: list[Any] = [arguments]
    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            for key, value in current.items():
                lowered = str(key).lower()
                if lowered in FORBIDDEN_KEYS or lowered.endswith("_path"):
                    raise EditSchemaError("tool arguments cannot include paths")
                stack.append(value)
        elif isinstance(current, list):
            stack.extend(current)
        elif isinstance(current, str) and ("/" in current or "\\" in current) and len(current) > 3:
            if current.startswith(("http://", "https://")):
                continue
            raise EditSchemaError("tool arguments cannot include paths")


def _assistant_message(body: dict[str, Any]) -> dict[str, Any]:
    choices = body.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise EditSchemaError("LLM response has no choices")
    message = choices[0].get("message") or {}
    if not isinstance(message, dict):
        raise EditSchemaError("LLM message must be an object")
    return message


def _public_assistant(message: dict[str, Any]) -> dict[str, Any]:
    public = {"role": "assistant", "content": message.get("content") or ""}
    if message.get("tool_calls"):
        public["tool_calls"] = message.get("tool_calls")
    return public


def _parse_tool_call(call: dict[str, Any]) -> tuple[str, dict[str, Any], str]:
    function = call.get("function") or {}
    name = str(function.get("name") or "")
    raw = function.get("arguments") or "{}"
    if isinstance(raw, dict):
        arguments = raw
    else:
        arguments = json.loads(raw or "{}")
    if not isinstance(arguments, dict):
        raise EditSchemaError("tool arguments must be an object")
    return name, arguments, str(call.get("id") or name)


def _spec(name: str, description: str, parameters: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": parameters},
    }
