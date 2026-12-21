
import json
import re


ALLOWED_TOOLS = {
    "get_latest_recording",
    "get_recording",
    "search_recordings",
    "summarize_recording",
    "analyze_recording",
    "translate_recording",
    "get_speaker_analytics",
    "generate_recording_pdf",
}


TOOL_ARGUMENTS = {
    "get_latest_recording": set(),
    "get_recording": {"recording_id"},
    "search_recordings": {"filename", "status", "limit"},
    "summarize_recording": {"recording_id"},
    "analyze_recording": {"recording_id"},
    "translate_recording": {"recording_id", "target_language"},
    "get_speaker_analytics": {"recording_id"},
    "generate_recording_pdf": {"recording_id"},
}


RECORDING_ID_PATTERN = re.compile(r"^[a-fA-F0-9]{32}$")


def validate_tool_arguments(tool_name, arguments, allow_invalid_recording_id=False):

    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a JSON object.")

    allowed_arguments = TOOL_ARGUMENTS[tool_name]

    unexpected = set(arguments) - allowed_arguments

    if unexpected:
        raise ValueError(
            f"Unexpected arguments: {', '.join(sorted(unexpected))}"
        )

    required_arguments = {
        "translate_recording": {"target_language"},
    }.get(tool_name, set())

    missing = required_arguments - set(arguments)

    if missing:
        raise ValueError(
            f"Missing required arguments: {', '.join(sorted(missing))}"
        )

    if "recording_id" in arguments:
        recording_id = arguments["recording_id"]

        if not isinstance(recording_id, str):
            raise ValueError("Recording ID must be text.")

        if (
            not RECORDING_ID_PATTERN.fullmatch(recording_id)
            and not allow_invalid_recording_id
        ):
            raise ValueError("Invalid recording ID format.")

    if "target_language" in arguments:
        language = arguments["target_language"]

        if not isinstance(language, str) or not language.strip():
            raise ValueError("Target language is required.")

        if len(language) > 50:
            raise ValueError("Target language is too long.")

        arguments["target_language"] = language.strip()

    if "filename" in arguments:
        filename = arguments["filename"]

        if not isinstance(filename, str) or len(filename) > 255:
            raise ValueError("Invalid filename filter.")

    if "status" in arguments:
        status = arguments["status"]

        if status not in {"completed", "processing", "failed", "uploaded"}:
            raise ValueError("Invalid recording status.")

    if "limit" in arguments:
        limit = arguments["limit"]

        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("Search limit must be an integer.")

        if not 1 <= limit <= 50:
            raise ValueError("Search limit must be between 1 and 50.")

    return arguments


def parse_agent_response(raw_response, allow_invalid_recording_id=False):

    if not isinstance(raw_response, str):
        raise ValueError("Agent response must be text.")

    if len(raw_response) > 20000:
        raise ValueError("Agent response is too long.")

    text = raw_response.strip()

    if text.startswith("```"):
        text = re.sub(
            r"^```(?:json)?\s*",
            "",
            text,
            flags=re.IGNORECASE
        )

        text = re.sub(r"\s*```$", "", text).strip()

    try:
        data = json.loads(text)

    except json.JSONDecodeError as error:
        raise ValueError("Agent returned invalid JSON.") from error

    if not isinstance(data, dict):
        raise ValueError("Agent response must be a JSON object.")

    action = data.get("action")

    if action not in {"tool_call", "final_answer", "clarification"}:
        raise ValueError("Invalid agent action.")

    if action == "tool_call":

        if set(data) - {"action", "tool", "arguments"}:
            raise ValueError("Unexpected fields in tool-call response.")

        tool_name = data.get("tool")

        if tool_name not in ALLOWED_TOOLS:
            raise ValueError("Agent requested an unauthorized tool.")

        arguments = data.get("arguments", {})

        arguments = validate_tool_arguments(
            tool_name,
            arguments, 
            allow_invalid_recording_id=allow_invalid_recording_id
        )

        return {
            "action": "tool_call",
            "tool": tool_name,
            "arguments": arguments
        }

    if action == "clarification":

        message = data.get("message", "")

        if not isinstance(message, str) or not message.strip():
            raise ValueError("Clarification message is missing.")

        return {
            "action": "clarification",
            "message": message.strip()
        }

    answer = data.get("answer", "")

    if not isinstance(answer, str):
        raise ValueError("Final answer must be text.")

    return {
        "action": "final_answer",
        "answer": answer.strip()
    }
