
import logging

from database.mongodb import recordings_collection

from ai_analytics.summarization import summarize_transcript
from ai_analytics.conversation_intelligence import analyze_conversation
from ai_analytics.translation import translate_text
from ai_analytics.speaker_analytics import analyze_speakers
from reports.pdf_generator import generate_pdf_report

logger = logging.getLogger(__name__)


def get_recording(recording_id):
    """Retrieve one recording using its exact recording ID."""
    if not recording_id:
        raise ValueError("Recording ID is required.")

    recording = recordings_collection.find_one(
        {"recording_id": str(recording_id)}
    )

    if not recording:
        raise ValueError("Recording not found.")

    recording.pop("_id", None)
    return recording

def count_recordings():
    """Return the exact number of recordings in the database."""
    return recordings_collection.count_documents({})

def get_latest_recording():
    """Retrieve the most recently uploaded recording."""
    recording = recordings_collection.find_one(
        {},
        sort=[("uploaded_at", -1)]
    )

    if not recording:
        raise ValueError("No recordings found.")

    recording.pop("_id", None)
    return recording


def search_recordings(filename=None, status=None, limit=10):
    """Search recordings using safe, predefined filters."""
    query = {}

    if filename:
        query["original_filename"] = {
            "$regex": str(filename),
            "$options": "i"
        }

    if status:
        allowed_statuses = {"completed", "processing", "failed", "uploaded"}

        if status not in allowed_statuses:
            raise ValueError("Invalid recording status.")

        query["status"] = status

    limit = max(1, min(int(limit), 50))

    results = list(
        recordings_collection.find(
            query,
            {
                "_id": 0,
                "recording_id": 1,
                "original_filename": 1,
                "status": 1,
                "language": 1,
                "uploaded_at": 1
            }
        ).sort("uploaded_at", -1).limit(limit)
    )

    return results


def summarize_recording(recording_id):
    """Generate and save a summary for an existing recording."""
    recording = get_recording(recording_id)

    transcript = recording.get("transcript", "")

    if not transcript:
        raise ValueError("This recording has no transcript.")

    result = summarize_transcript(transcript)

    recordings_collection.update_one(
        {"recording_id": str(recording_id)},
        {"$set": {"analysis": result}}
    )

    return result


def analyze_recording(recording_id):
    """Generate and save conversation intelligence."""
    recording = get_recording(recording_id)

    transcript = recording.get("transcript", "")

    if not transcript:
        raise ValueError("This recording has no transcript.")

    result = analyze_conversation(transcript)

    recordings_collection.update_one(
        {"recording_id": str(recording_id)},
        {"$set": {"conversation_intelligence": result}}
    )

    return result


def translate_recording(recording_id, target_language):
    """Translate and save an existing recording's transcript."""
    recording = get_recording(recording_id)

    transcript = recording.get("transcript", "")

    if not transcript:
        raise ValueError("This recording has no transcript.")

    source_language = recording.get("language")

    if not source_language:
        raise ValueError("Source language is unavailable.")

    result = translate_text(
        transcript,
        source_language,
        target_language
    )

    recordings_collection.update_one(
        {"recording_id": str(recording_id)},
        {
            "$set": {
                f"translations.{target_language}": result
            }
        }
    )

    return result


def get_speaker_analytics(recording_id):
    """Return saved speaker analytics or calculate them from segments."""
    recording = get_recording(recording_id)

    existing = recording.get("speaker_analytics")

    if existing and existing.get("speakers"):
        return existing

    segments = recording.get("segments", [])

    if not segments:
        raise ValueError("Speaker segments are unavailable.")

    result = analyze_speakers(segments)

    recordings_collection.update_one(
        {"recording_id": str(recording_id)},
        {"$set": {"speaker_analytics": result}}
    )

    return result

def generate_recording_pdf(recording_id):
    """Generate a downloadable PDF report for an existing recording."""
    if not recording_id:
        raise ValueError("Recording ID is required.")

    result = generate_pdf_report(str(recording_id))

    if not result.get("success"):
        raise ValueError(
            result.get("error", "PDF report generation failed.")
        )

    return result

# Only these tools are available to the AI agent.
TOOL_REGISTRY = {
    "get_latest_recording": get_latest_recording,
    "get_recording": get_recording,
    "search_recordings": search_recordings,
    "summarize_recording": summarize_recording,
    "analyze_recording": analyze_recording,
    "translate_recording": translate_recording,
    "get_speaker_analytics": get_speaker_analytics,
    "generate_recording_pdf": generate_recording_pdf,
}


def execute_tool(tool_name, arguments=None):
    """Execute only an explicitly registered tool."""
    if tool_name not in TOOL_REGISTRY:
        raise ValueError(f"Tool not permitted: {tool_name}")

    if arguments is None:
        arguments = {}

    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a dictionary.")

    try:
        return TOOL_REGISTRY[tool_name](**arguments)
    except Exception:
        logger.exception("VoiceIQ agent tool failed: %s", tool_name)
        raise
