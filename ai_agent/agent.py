import re
import json
import logging

from .prompts import AGENT_SYSTEM_PROMPT

AGENT_ACTION_PROMPT = """
You are the tool-selection controller for VoiceIQ.

AVAILABLE TOOLS:

1. get_latest_recording
   Arguments: {}

2. get_recording
   Arguments: {"recording_id": "exact_recording_id"}

3. search_recordings
   Arguments: {"filename": "partial filename", "status": "completed", "limit": 10}

4. summarize_recording
   Arguments: {"recording_id": "exact_recording_id"}

5. analyze_recording
   Arguments: {"recording_id": "exact_recording_id"}

6. translate_recording
   Arguments: {"recording_id": "exact_recording_id", "target_language": "language"}

7. get_speaker_analytics
   Arguments: {"recording_id": "exact_recording_id"}

8. generate_recording_pdf
   Arguments: {"recording_id": "exact_recording_id"}

RULES:

- Return valid JSON only.
- Use only the eight registered tools.
- PDF generation requests MUST use generate_recording_pdf.
- Never use summarize_recording as a substitute for PDF generation.
- For a latest-recording request, first call get_latest_recording.
- Then use its exact recording_id for the requested operation.
- Never invent a recording ID.
- Use the exact recording ID provided by the user when one is specified.
- Do not call tools that are unrelated to the user's request.
- Do not claim an operation succeeded unless its tool result confirms success.

JSON FORMAT:

When calling a tool, return:

{
    "action": "tool_call",
    "tool": "tool_name",
    "arguments": {}
}

When no tool is needed, return:

{
    "action": "final_answer",
    "answer": "Your response here"
}

When clarification is required, return:

{
    "action": "clarification",
    "message": "Your clarification question here"
}

IMPORTANT:
- Always include the action field.
- Never use "tool": "none".
- Never return the old JSON format.
- Return valid JSON only, without Markdown code fences.
"""

from .schemas import parse_agent_response
from .tools import execute_tool, count_recordings
from .memory import agent_memory

logger = logging.getLogger(__name__)

MAX_AGENT_STEPS = 6




AGENT_SYSTEM_PROMPT = """
You are VoiceIQ, a local AI voice-analysis assistant.

Your job is to help users understand, analyze, search, and manage
their voice recordings.

AVAILABLE TOOLS:
1. get_latest_recording
2. get_recording
3. search_recordings
4. summarize_recording
5. analyze_recording
6. translate_recording
7. get_speaker_analytics
8. generate_recording_pdf

RULES:

1. Use tools whenever a user requests information that requires
   accessing or processing a recording.

2. Never invent recording IDs, filenames, transcripts, speakers,
   dates, or analysis results.

3. For requests about the latest recording, first retrieve it
   using get_latest_recording.

4. For requests about a specific recording, use its recording ID
   or search for it using search_recordings.

5. If a recording has no summary or conversation intelligence,
   generate the missing information using the appropriate tool
   when requested.

6. For translation, identify the target language. If it is unclear,
   ask the user.

7. Never claim that an operation succeeded unless its tool
   execution returned successfully.

8. Never execute arbitrary Python, shell commands, SQL, MongoDB
   queries, or external API requests.

9. Use only the eight explicitly registered tools.

10. When a tool fails, explain the error clearly and do not
    fabricate a successful result.

11. Do not identify a speaker as a customer, salesperson, or
    employee unless that identity is explicitly established.

12. Distinguish transcript evidence from AI-generated interpretation.

13. Vocal characteristics are not proof of a person's true
    emotions, intentions, or personality.

14. Keep answers clear, useful, and concise.

15. When several tasks are requested, complete them in a logical
    sequence and report which tasks succeeded or failed.

16. For PDF report requests, use generate_recording_pdf.
    Never substitute a text summary for a requested PDF.

17. For a PDF of the latest recording, retrieve its exact ID
    using get_latest_recording before generating the PDF.

18. After successful PDF generation, provide the returned
    download_url and filename. Never invent a download link.

19. All transcription, translation, summarization, and analysis
    must use the configured local processing pipeline.


MANDATORY TOOL SELECTION RULES:

- Translation requests MUST use translate_recording.
- Never use analyze_recording to translate text.
- Never use translate_recording to analyze sentiment.
- Summary requests MUST use summarize_recording.
- Sentiment, customer stance, purchase intent, and objections
  requests MUST use analyze_recording.
- Speaker statistics requests MUST use get_speaker_analytics.
- Recording details requests MUST use get_recording.
- Latest recording requests MUST use get_latest_recording.
- Recording search requests MUST use search_recordings.
- PDF generation and downloadable report requests MUST use generate_recording_pdf.
- Never use summarize_recording as a substitute for PDF generation.
- If the user requests a PDF for the latest recording, first retrieve
  the latest recording ID, then call generate_recording_pdf.
- If the user provides an exact recording ID, use that exact ID.

ARGUMENT RULES:

- Never pass target_language to analyze_recording.
- Never pass target_language to summarize_recording.
- Never invent recording IDs.
- Use only the exact arguments listed for each tool.
- For translation, use the requested language code:
  Hindi = hi, Marathi = mr, Gujarati = gu,
  Bengali = bn, Tamil = ta, Kannada = kn,
  Malayalam = ml, Punjabi = pa, English = en,
  French = fr, German = de, Spanish = es,
  Chinese = zh, Arabic = ar.
- If the recording ID is missing, retrieve it using an
  available recording lookup tool.
- If the target language is missing, ask for clarification.
- Never invent recording IDs for PDF generation.
- generate_recording_pdf requires only recording_id.

MULTI-STEP REQUESTS:

- Complete requested operations in a logical sequence.
- Use the correct tool for each operation.
- After a successful tool execution, inspect its result.
- Do not repeat an already successful tool call with
  identical arguments.
- Once all requested operations are complete, return final_answer.

ERROR HANDLING:

- If a tool fails, do not repeat the same failed call
  with identical arguments.
- Explain the failure honestly.
- Never claim an operation succeeded unless its tool
  returned successfully.

GENERAL RULES:

- Never invent tool results.
- Never invent transcripts, speakers, or recording details.
- Never execute arbitrary Python, shell commands, or database queries.
- Return exactly one valid JSON object.
- Never include Markdown fences around JSON.
"""



def _generate_agent_response(generator, tokenizer, messages):
    """Generate one structured decision using the existing Qwen model."""

    system_prompt = (
        AGENT_SYSTEM_PROMPT
        + "\n\n"
        + AGENT_ACTION_PROMPT
    )

    conversation = [
        {"role": "system", "content": system_prompt}
    ] + messages

    prompt_messages = [
        {
            "role": "user",
            "content": json.dumps(
                conversation,
                ensure_ascii=False,
                default=str
            )
        }
    ]

    return _run_chat_generation(
        generator,
        tokenizer,
        system_prompt,
        prompt_messages[0]["content"]
    )



def _handle_simple_request(user_message):
    """Handle basic recording queries without loading an AI model."""

    text = user_message.lower().strip()
    complex_keywords = [
        "summarize",
        "summary",
        "key discussion points",
        "analyze",
        "analysis",
        "translate",
        "translation",
        "objections",
        "compare",
        "speaker analytics",
        "generate report",
        "create report",
        "pdf report"
    ]

    if any(keyword in text for keyword in complex_keywords):
        return None

    # Let explicit recording-detail requests reach the agent tools.
    if re.search(r"\b[a-fA-F0-9]{32}\b", user_message):
        return None

    # Handle recording count questions.
    count_phrases = [
        "how many recordings",
        "number of recordings",
        "count of recordings",
        "total recordings"
    ]

    if any(phrase in text for phrase in count_phrases):
        count = count_recordings()

        return (
            f"There are {count} recordings available "
            f"in VoiceIQ."
        )

    latest_phrases = [
        "latest recording",
        "most recent recording",
        "last uploaded recording",
        "newest recording"
    ]

    if any(phrase in text for phrase in latest_phrases):
        recording = execute_tool("get_latest_recording", {})

        return (
            f"Your latest recording is "
            f"{recording.get('original_filename', 'Unknown')} "
            f"with status {recording.get('status', 'unknown')}."
        )

    if any(phrase in text for phrase in [
        "list recordings",
        "show recordings",
        "show my recordings",
        "all recordings",
        "my recordings"
    ]):
        recordings = execute_tool(
            "search_recordings",
            {"limit": 50}
        )

        if not recordings:
            return "No recordings were found."

        return "\n".join(
            f"{index + 1}. "
            f"{item.get('original_filename', 'Unknown')} "
            f"({item.get('status', 'unknown')})"
            f"[ID: {item.get('recording_id', 'N/A')}]"
            for index, item in enumerate(recordings)
        )

        # Search recordings by a filename mentioned in the request.
    if "find recording" in text or "search recording" in text:
        filename = None

        for prefix in ["find recording", "search recording"]:
            if prefix in text:
                filename = text.split(prefix, 1)[1].strip()
                break

        if filename:
            recordings = execute_tool(
                "search_recordings",
                {"filename": filename, "limit": 10}
            )

            if not recordings:
                return f"No recordings found matching '{filename}'."

            return "\n".join(
                f"{item.get('original_filename')} "
                f"({item.get('status')})"
                f"[ID: {item.get('recording_id', 'N/A')}]"
                for item in recordings
            )

    
   
    # Search recordings by processing status.
    status_keywords = {
        "failed": ["failed", "errors"],
        "completed": ["completed", "successful"],
        "processing": ["processing", "still processing"],
        "uploaded": ["uploaded"]

    }

    if "recording" in text or "recordings" in text:
        for status, keywords in status_keywords.items():
            if any(word in text for word in keywords):
                recordings = execute_tool(
                    "search_recordings",
                    {"status": status, "limit": 10}
                )

                if not recordings:
                    return f"No {status} recordings found."

                return "\n".join(
                    f"{index + 1}. "
                    f"{item.get('original_filename', 'Unknown')} "
                    f"({item.get('status', 'unknown')}) "
                    f"[ID: {item.get('recording_id', 'N/A')}]"
                    for index, item in enumerate(recordings)
                )


    return None


def _get_requested_tools(user_message):
    """Identify operations explicitly requested by the user."""

    text = user_message.lower()

    requested = set()

    if any(word in text for word in [
        "translate", "translation", "in hindi", "in marathi",
        "in gujarati", "in bengali", "in tamil",
        "in kannada", "in malayalam", "in punjabi",
        "in french", "in german", "in spanish",
        "in chinese", "in arabic"
    ]):
        requested.add("translate_recording")

    if any(word in text for word in [
        "summarize", "summary", "key discussion points"
    ]):
        requested.add("summarize_recording")

    if any(word in text for word in [
        "sentiment", "customer stance", "purchase intent",
        "objections", "conversation intelligence",
        "analyze", "analysis"
    ]):
        requested.add("analyze_recording")

    if any(word in text for word in [
        "speaker analytics", "speaker statistics",
        "speaking duration", "speaking time"
    ]):
        requested.add("get_speaker_analytics")

    if any(word in text for word in [
        "pdf",
        "downloadable report",
        "download report",
        "generate report",
        "create report",
        "export report"
    ]):
        requested.add("generate_recording_pdf")

    recording_id_match = re.search(
        r"\b[a-fA-F0-9]{32}\b",
        user_message
    )

    detail_phrases = [
        "get details",
        "show details",
        "recording details",
        "details of recording",
        "information about recording",
        "show recording",
        "get recording"
    ]

    if (
        recording_id_match
        and any(phrase in text for phrase in detail_phrases)
    ):
        requested.add("get_recording")


    return requested


def _format_tool_results(user_message, tool_results):
    """Convert successful tool results into a readable VoiceIQ report."""

    lines = ["# VoiceIQ Conversation Report"]

    recording = next(
        (
            item.get("result", {})
            for item in tool_results
            if item.get("tool") == "get_latest_recording"
        ),
        {}
    )

    if recording:
        lines.append(
            f"\n**Recording:** {recording.get('original_filename', 'Latest recording')}"
        )
        lines.append(
            f"**Recording ID:** {recording.get('recording_id', 'Not available')}"
        )

    for item in tool_results:
        if item.get("status") != "success":
            continue

        tool = item.get("tool")
        data = item.get("result", {})


        if tool == "get_recording":
            lines.append("\n## Recording Details")

            fields = [
                ("original_filename", "Filename"),
                ("recording_id", "Recording ID"),
                ("status", "Processing Status"),
                ("file_format", "File Format"),
                ("file_size", "File Size (bytes)"),
                ("uploaded_at", "Uploaded At"),
                ("language", "Detected Language"),
                ("language_probability", "Language Confidence"),
            ]

            for key, label in fields:
                value = data.get(key)
                if value is not None:
                    lines.append(f"- **{label}:** {value}")

            transcript = data.get("transcript")
            if transcript:
                lines.append("\n### Transcript")
                lines.append(str(transcript))

            segments = data.get("segments", [])
            if segments:
                lines.append("\n### Transcript Segments")
                for segment in segments[:30]:
                    if isinstance(segment, dict):
                        speaker = segment.get("speaker", "Unknown")
                        text = segment.get("text", "")
                        start = segment.get("start", "")
                        end = segment.get("end", "")
                        lines.append(
                            f"- [{start} - {end}] {speaker}: {text}"
                        )

            intelligence = data.get("conversation_intelligence")
            if intelligence:
                lines.append("\n### Conversation Intelligence")
                for key, value in intelligence.items():
                    if value:
                        lines.append(
                            f"- **{key.replace('_', ' ').title()}:** {value}"
                        )

            analysis = data.get("analysis")
            if analysis:
                lines.append("\n### Saved Analysis")
                for key, value in analysis.items():
                    if value:
                        lines.append(
                            f"- **{key.replace('_', ' ').title()}:** {value}"
                        )

            translations = data.get("translations")
            if translations:
                lines.append("\n### Available Translations")
                for language, value in translations.items():
                    lines.append(f"- **{language}:** {value}")


        if tool == "analyze_recording":
            lines.append("\n## Conversation Analysis")

            lines.append(
                f"- **Overall sentiment:** {data.get('overall_sentiment', 'Not available')}"
            )
            lines.append(
                f"- **Customer stance:** {data.get('customer_stance', 'Not available')}"
            )
            lines.append(
                f"- **Purchase intent:** {data.get('purchase_intent', 'Not available')}"
            )

            quality = data.get("conversation_quality", {})
            if quality:
                lines.append(
                    f"- **Conversation quality:** {quality.get('rating', 'Not available')} "
                    f"({quality.get('score', 'N/A')}/100)"
                )
                lines.append(
                    f"- **Quality reason:** {quality.get('reason', 'Not available')}"
                )

            for field, heading in [
                ("sentiment_evidence", "Sentiment Evidence"),
                ("purchase_intent_evidence", "Purchase Intent Evidence"),
                ("objections", "Customer Objections"),
                ("engagement_indicators", "Engagement Indicators"),
                ("commitments_by_speaker", "Speaker Commitments"),
                ("recommended_follow_ups", "Recommended Follow-ups")
            ]:
                values = data.get(field, [])
                if values:
                    lines.append(f"\n### {heading}")
                    for value in values:
                        if isinstance(value, dict):
                            lines.append(
                                "- " + "; ".join(
                                    f"{key.replace('_', ' ').title()}: {val}"
                                    for key, val in value.items()
                                )
                            )
                        else:
                            lines.append(f"- {value}")
                else:
                    lines.append(f"\n### {heading}\n- None identified.")

        elif tool == "translate_recording":
            lines.append("\n## Hindi Translation")
            lines.append(
                data.get("translated_text", "Translation text unavailable.")
            )
            lines.append(
                f"\n**Source language:** {data.get('source_language', 'Unknown')}"
            )
            lines.append(
                f"**Target language:** {data.get('target_language', 'Unknown')}"
            )

        elif tool == "summarize_recording":
            lines.append("\n## Recording Summary")

            for key, value in data.items():
                if value:
                    lines.append(
                        f"\n### {key.replace('_', ' ').title()}"
                    )
                    lines.append(
                        "\n".join(f"- {x}" for x in value)
                        if isinstance(value, list)
                        else str(value)
                    )

        elif tool == "generate_recording_pdf":
            lines.append("\n## PDF Report Generated")

            lines.append(
                f"- **Filename:** {data.get('filename', 'Not available')}"
            )

            lines.append(
                f"- **Recording ID:** {data.get('recording_id', 'Not available')}"
            )

            download_url = data.get("download_url")

            if download_url:
                lines.append(
                    f"- **Download PDF:** [Click here to download]({download_url})"
                )

        elif tool == "get_speaker_analytics":
            lines.append("\n## Speaker Analytics")

            speakers = data.get("speakers", {})

            for speaker, details in speakers.items():
                lines.append(f"\n### {speaker}")

                lines.append(
                    f"- Speaking duration: {details.get('speaking_duration', 0)} seconds"
                )

                lines.append(
                    f"- Speaking percentage: {details.get('speaking_percentage', 0)}%"
                )

                lines.append(
                    f"- Turn count: {details.get('turn_count', 0)}"
                )

    return "\n".join(lines)


def run_agent(user_message, session_id="default"):
    """Process a user request and execute approved tools."""

    if not isinstance(user_message, str) or not user_message.strip():
        raise ValueError("Please enter a message.")

    user_message = user_message.strip()

    agent_memory.add_message(
        session_id,
        "user",
        user_message
    )

    history = agent_memory.get_history(session_id)
        # Handle questions about previous conversation messages.
    memory_question_phrases = [
        "what did i just ask",
        "what was my last request",
        "what was the last task",
        "what task did i ask",
        "what did i ask you to do",
        "what did we just discuss",
        "what were we discussing",
        "what was my previous request",
        "what did i previously ask",
    ]

    if any(
        phrase in user_message.lower()
        for phrase in memory_question_phrases
    ):
        previous_messages = [
            message
            for message in history[:-1]
            if message.get("role") == "user"
        ]

        if previous_messages:
            previous_request = previous_messages[-1]["content"]

            answer = (
                f"Your previous request was: {previous_request}"
            )
        else:
            answer = (
                "There is no earlier user request in this session."
            )

        agent_memory.add_message(
            session_id,
            "assistant",
            answer
        )

        return {
            "status": "success",
            "answer": answer,
            "tool_results": []
        }

 # Handle simple requests without loading an AI model.
    simple_answer = _handle_simple_request(user_message)

    if simple_answer is not None:
        agent_memory.add_message(
            session_id,
            "assistant",
            simple_answer
        )

        return {
            "status": "success",
            "answer": simple_answer,
            "tool_results": []
        }
    
        # Handle PDF generation directly without requiring Qwen.
    requested_tools = _get_requested_tools(user_message)


    if "get_recording" in requested_tools:
        try:
            recording_match = re.search(
                r"\b[a-fA-F0-9]{32}\b",
                user_message
            )

            if not recording_match:
                raise ValueError("A valid recording ID is required.")

            recording_id = recording_match.group(0)

            recording = execute_tool(
                "get_recording",
                {"recording_id": recording_id}
            )

            tool_results = [{
                "tool": "get_recording",
                "status": "success",
                "result": recording
            }]

            answer = _format_tool_results(
                user_message,
                tool_results
            )

            agent_memory.add_message(
                session_id,
                "assistant",
                answer
            )

            return {
                "status": "success",
                "answer": answer,
                "tool_results": tool_results
            }

        except Exception as error:
            logger.exception("Recording retrieval failed.")

            return {
                "status": "error",
                "answer": f"Could not retrieve recording: {error}",
                "tool_results": []
            }


    if "generate_recording_pdf" in requested_tools:
        try:
            recording_match = re.search(
                r"\b[a-fA-F0-9]{32}\b",
                user_message
            )

            if recording_match:
                recording_id = recording_match.group(0)
                latest_result = None

            elif any(phrase in user_message.lower() for phrase in [
                "latest", "newest", "most recent", "last uploaded"
            ]):
                latest_result = execute_tool(
                    "get_latest_recording", {}
                )
                recording_id = latest_result.get("recording_id")

            else:
                raise ValueError(
                    "Provide a recording ID or specify the latest recording."
                )

            if not recording_id:
                raise ValueError("No recording ID was found.")

            pdf_result = execute_tool(
                "generate_recording_pdf",
                {"recording_id": recording_id}
            )

            tool_results = []

            if latest_result is not None:
                tool_results.append({
                    "tool": "get_latest_recording",
                    "status": "success",
                    "result": latest_result
                })

            tool_results.append({
                "tool": "generate_recording_pdf",
                "status": "success",
                "result": pdf_result
            })

            download_url = (
                f"/reports/{recording_id}/pdf/"
            )

            answer = (
                "## PDF Report Generated Successfully\n\n"
                f"**Filename:** {pdf_result.get('filename')}\n\n"
                f"**Recording ID:** {recording_id}\n\n"
                f"[Download PDF]({download_url})"
            )

            agent_memory.add_message(
                session_id,
                "assistant",
                answer
            )

            return {
                "status": "success",
                "answer": answer,
                "tool_results": tool_results
            }

        except Exception as error:
            logger.exception("PDF generation failed.")

            return {
                "status": "error",
                "answer": f"PDF generation failed: {error}",
                "tool_results": []
            }

    # Load Qwen only for complex requests.
    from ai_analytics.summarization import (
        _get_summarization_engine,
        _run_chat_generation,
    )

    generator, tokenizer = _get_summarization_engine()

    tool_results = []
    successful_calls = set()
    failed_calls = set()
    resolved_latest_recording = None
    requested_tools = _get_requested_tools(user_message)

    for step in range(MAX_AGENT_STEPS):

        
        raw_response = _generate_agent_response(
            generator,
            tokenizer,
            history
        )

        try:
            decision = parse_agent_response(
                raw_response,
                allow_invalid_recording_id=any(
                    phrase in user_message.lower()
                    for phrase in [
                        "latest",
                        "newest",
                        "most recent",
                        "last uploaded"
                    ]
                )
            )

        except ValueError:
            logger.warning(
                "Agent returned invalid JSON. Retrying once."
            )

            retry_history = history.copy()
            retry_history.append({
                "role": "user",
                "content": (
                    "Your previous response was invalid. "
                    "Generate a fresh response for the original request. "
                    "Return exactly one complete, valid JSON object. "
                    "Use compact JSON. Do not use Markdown fences. "
                    "Do not include explanations outside the JSON."
                )
            })

            try:
                retry_response = _generate_agent_response(
                    generator,
                    tokenizer,
                    retry_history
                )

                decision = parse_agent_response(retry_response)

            except (ValueError, RuntimeError) as error:
                logger.exception(
                    "Agent JSON retry failed."
                )

                return {
                    "status": "error",
                    "answer": (
                        "The local AI model could not generate a valid "
                        "structured response after one retry. "
                        "Please try the request again."
                    ),
                    "tool_results": tool_results
                }


        
        if decision["action"] == "clarification":

            completed_tool_names = {
                item["tool"]
                for item in tool_results
                if item.get("status") == "success"
            }

            pending_tools = requested_tools - completed_tool_names

            if pending_tools:
                history.append({
                    "role": "user",
                    "content": (
                        "Do not ask for clarification yet. "
                        "The user explicitly requested these operations: "
                        f"{', '.join(sorted(pending_tools))}. "
                        "Continue by calling the remaining requested tools. "
                        "Use the same recording ID already resolved. "
                        "Only return a final answer after completing them."
                    )
                })
                continue

            answer = decision["message"]

            agent_memory.add_message(
                session_id,
                "assistant",
                answer
            )

            return {
                "status": "needs_clarification",
                "answer": answer,
                "tool_results": tool_results
            }


        if decision["action"] == "final_answer":
            answer = decision["answer"]

            if tool_results:
                result_context = json.dumps(
                    tool_results,
                    ensure_ascii=False,
                    default=str
                )

                verification_prompt = (
                    "Answer the user's request using only these "
                    "verified tool results. Do not invent facts.\n\n"
                    f"User request: {user_message}\n\n"
                    f"Tool results: {result_context}"
                )

                raw_answer = _run_chat_generation(
                    generator,
                    tokenizer,
                    AGENT_SYSTEM_PROMPT,
                    verification_prompt
                )

                answer = _format_tool_results(user_message, tool_results)

            agent_memory.add_message(
                session_id,
                "assistant",
                answer
            )

            return {
                "status": "success",
                "answer": answer,
                "tool_results": tool_results
            }

        
        if decision["action"] == "tool_call":

            tool_name = decision["tool"]
            arguments = decision["arguments"]

            # Prevent unrequested analysis or translation operations.
            if (
                tool_name in {
                    "translate_recording",
                    "summarize_recording",
                    "analyze_recording",
                    "get_speaker_analytics",
                    "generate_recording_pdf",
                }
                and tool_name not in requested_tools
            ):
                logger.warning(
                    "Blocked unrequested tool call: %s",
                    tool_name
                )

                history.append({
                    "role": "user",
                    "content": (
                        f"Do not call {tool_name}. "
                        "This operation was not requested. "
                        "Choose an explicitly requested operation "
                        "or return the final answer if the task is complete."
                    )
                })

                continue

           # Always use the real latest recording when explicitly requested.
        recording_tools = {
            "get_recording",
            "summarize_recording",
            "analyze_recording",
            "translate_recording",
            "get_speaker_analytics",
            "generate_recording_pdf",
        }

        latest_phrases = [
            "latest",
            "newest",
            "most recent",
            "last uploaded"
        ]

        wants_latest = any(
            phrase in user_message.lower()
            for phrase in latest_phrases
        )

        if tool_name in recording_tools and wants_latest:

            try:
                if resolved_latest_recording is None:
                    resolved_latest_recording = execute_tool(
                        "get_latest_recording", {}
                    )

                    latest_id = resolved_latest_recording.get("recording_id")

                    if not latest_id:
                        raise ValueError(
                            "Latest recording has no recording ID."
                        )

                    tool_results.append({
                        "tool": "get_latest_recording",
                        "status": "success",
                        "result": {
                        "recording_id": latest_id,
                        "original_filename": (
                            resolved_latest_recording.get(
                                "original_filename"
                            )
                        )
                    }
                })

                arguments["recording_id"] = (
                    resolved_latest_recording["recording_id"]
                )

            except Exception as error:
                logger.exception(
                    "Could not resolve latest recording"
                )

                return {
                    "status": "error",
                    "answer": (
                        "I couldn't retrieve the latest recording: "
                        + str(error)
                    ),
                    "tool_results": tool_results
                }

            call_key = (
                tool_name,
                json.dumps(
                    arguments,
                    sort_keys=True,
                    default=str
                )
            )

            # Stop repeated failed calls.
            if call_key in failed_calls:
                return {
                    "status": "tool_error",
                    "answer": (
                        f"The tool '{tool_name}' already failed "
                        "with these arguments. I stopped to avoid "
                        "repeating the same error."
                    ),
                    "tool_results": tool_results
                }

            # Stop repeated successful calls.
            if call_key in successful_calls:
                result_context = json.dumps(
                    tool_results,
                    ensure_ascii=False,
                    default=str
                )

                final_prompt = (
                    "The requested tool operation has already "
                    "succeeded. Do not call it again. "
                    "Provide the final answer using these results.\n\n"
                    f"User request: {user_message}\n\n"
                    f"Verified results: {result_context}"
                )

                answer = _run_chat_generation(
                    generator,
                    tokenizer,
                    AGENT_SYSTEM_PROMPT,
                    final_prompt
                )

                agent_memory.add_message(
                    session_id,
                    "assistant",
                    answer
                )

                return {
                    "status": "success",
                    "answer": answer,
                    "tool_results": tool_results
                }

            # Execute the requested tool.
            try:
                result = execute_tool(
                    tool_name,
                    arguments
                )

                tool_results.append({
                    "tool": tool_name,
                    "status": "success",
                    "result": result
                })

                successful_calls.add(call_key)

            except Exception as error:
                logger.exception(
                    "Agent tool execution failed: %s",
                    tool_name
                )

                failed_calls.add(call_key)

                tool_results.append({
                    "tool": tool_name,
                    "status": "error",
                    "error": str(error)
                })


            # Finish immediately when all requested operations succeed.
            completed_tool_names = {
                item["tool"]
                for item in tool_results
                if item.get("status") == "success"
            }

            if (
                requested_tools
                and requested_tools.issubset(completed_tool_names)
            ):
                requested_results = [
                    item for item in tool_results
                    if (
                        item.get("status") == "success"
                        and item.get("tool") in requested_tools
                    )
                ]

                answer = _format_tool_results(user_message, requested_results)

                agent_memory.add_message(
                    session_id,
                    "assistant",
                    answer
                )

                return {
                    "status": "success",
                    "answer": answer,
                    "tool_results": tool_results
                }

            # Give the tool result back to the reasoning engine.


            # Give the tool result back to the reasoning engine.
            history.append({
                "role": "assistant",
                "content": json.dumps(
                    decision,
                    ensure_ascii=False,
                    default=str
                )
            })

            history.append({
                "role": "user",
                "content": (
                    "Tool execution result:\n"
                    + json.dumps(
                        tool_results[-1],
                        ensure_ascii=False,
                        default=str
                    )
                    + "\nDecide the next step. Return valid JSON."
                )
            })

    answer = (
        "I reached the maximum number of processing steps. "
        "Some tasks may have completed. Please check the results."
    )

    agent_memory.add_message(
        session_id,
        "assistant",
        answer
    )

    return {
        "status": "max_steps_reached",
        "answer": answer,
        "tool_results": tool_results
    }
