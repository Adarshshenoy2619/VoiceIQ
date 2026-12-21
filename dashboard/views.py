from django.shortcuts import render

# Create your views here.

import logging
import os
import uuid
from datetime import datetime, timezone

from django.views.decorators.http import require_POST
from django.conf import settings
from django.shortcuts import render, redirect
from django.contrib import messages
from django.core.files.storage import FileSystemStorage

from pymongo.errors import PyMongoError

from database.mongodb import recordings_collection


logger = logging.getLogger(__name__)


from config.upload_settings import ALLOWED_EXTENSIONS, MAX_FILE_SIZE



def home(request):
    from config.languages import SUPPORTED_LANGUAGES
    recordings = list(
        recordings_collection.find().sort(
            "uploaded_at", -1
        ).limit(50)
    )

    for recording in recordings:
        recording["audio_url"] = (
            settings.MEDIA_URL + recording["stored_filename"]
        )

        recording["recording_id"] = str(
            recording.get("recording_id", "")
        )

        # Prepare speaker analytics for dashboard
        speaker_analytics = recording.get("speaker_analytics", {})

        if isinstance(speaker_analytics, dict):
            recording["speaker_analytics"] = speaker_analytics
        else:
            recording["speaker_analytics"] = {}

        raw_translations = recording.get("translations")

        if isinstance(raw_translations, dict):
            translation_list = list(raw_translations.values())

            translation_list.sort(
                key=lambda item: item.get("translated_at")
                or datetime.min.replace(tzinfo=timezone.utc),
                reverse=True,
            )

            for item in translation_list:
                code = item.get("target_language", "")
                item.setdefault(
                    "target_language_name",
                    SUPPORTED_LANGUAGES.get(code, code.upper())
                )

            recording["translation_list"] = translation_list

        else:
            recording["translation_list"] = []

    # Dashboard statistics across the entire MongoDB collection
    total_recordings = recordings_collection.count_documents({})
    completed_recordings = recordings_collection.count_documents(
        {"status": "completed"}
    )
    failed_recordings = recordings_collection.count_documents(
        {"status": "failed"}
    )
    uploaded_recordings = recordings_collection.count_documents(
        {"status": "uploaded"}
    )

    total_storage = sum(
        recording.get("file_size", 0) or 0
        for recording in recordings_collection.find(
            {},
            {"file_size": 1}
        )
    )

    return render(
        request,
        "dashboard/home.html",
        {
            "recordings": recordings,
            "supported_languages": SUPPORTED_LANGUAGES,
            "total_recordings": total_recordings,
            "completed_recordings": completed_recordings,
            "failed_recordings": failed_recordings,
            "uploaded_recordings": uploaded_recordings,
            "total_storage": total_storage,
        },
    )


def upload_audio(request):
    from ai_analytics.transcription import transcribe_audio
    from ai_analytics.speaker_analytics import analyze_speakers

    if request.method != "POST":
        return redirect("home")

    audio = request.FILES.get("audio")

    if not audio:
        messages.error(request, "Please select an audio file.")
        return redirect("home")

    extension = os.path.splitext(audio.name)[1].lower()

    if extension not in ALLOWED_EXTENSIONS:
        messages.error(
            request,
            "Unsupported format. Upload MP3, WAV, M4A, OGG, FLAC or AAC."
        )
        return redirect("home")

    if audio.size > MAX_FILE_SIZE:
        messages.error(
            request,
            "File is too large. The current upload limit is 100 MB."
        )
        return redirect("home")

    if audio.size == 0:
        messages.error(request, "The uploaded file is empty.")
        return redirect("home")

    upload_directory = settings.MEDIA_ROOT / "audio"
    upload_directory.mkdir(parents=True, exist_ok=True)

    filename = f"{uuid.uuid4().hex}{extension}"

    storage = FileSystemStorage(
        location=upload_directory
    )

    saved_name = storage.save(filename, audio)
    saved_path = storage.path(saved_name)

    recording_data = {
        "recording_id": uuid.uuid4().hex,
        "original_filename": audio.name,
        "stored_filename": f"audio/{saved_name}",
        "file_size": audio.size,
        "file_format": extension.lstrip("."),
        "status": "uploaded",
        "uploaded_at": datetime.now(timezone.utc),
        "transcript": None,
        "language": None,
        "language_probability": None,
        "segments": [],
        "speakers": [],
        "diarization_status": "pending",
        "diarization_error": None,
        "error_message": None,
        "translations": {},
        "analysis": None,
    }

    try:
        insert_result = recordings_collection.insert_one(recording_data)

    except PyMongoError:
        storage.delete(saved_name)
        messages.error(
            request,
            "Database error. Please check your MongoDB connection."
        )
        return redirect("home")

    try:
        transcription_result = transcribe_audio(saved_path)

        # Generate speaker-wise analytics
        speaker_analytics = {}

        if transcription_result.get("diarization_status") == "completed":
            speaker_analytics = analyze_speakers(
                transcription_result.get("segments", [])
            )

        recordings_collection.update_one(
            {"_id": insert_result.inserted_id},
            {
                "$set": {
                    "transcript": transcription_result["transcript"],
                    "language": transcription_result["language"],
                    "language_probability": transcription_result["language_probability"],
                    "segments": transcription_result["segments"],
                    "speakers": transcription_result.get("speakers", []),
                    "diarization_status": transcription_result.get("diarization_status", "pending"),
                    "diarization_error": transcription_result.get("diarization_error"),
                    "speaker_analytics": speaker_analytics,
                    "status": "completed",
                    "error_message": None,
                }
            },
        )

    except PyMongoError:
        messages.error(
            request,
            "Transcription finished, but failed to update MongoDB."
        )
        return redirect("home")

    except Exception as error:
        error_message = str(error)

        try:
            recordings_collection.update_one(
                {"_id": insert_result.inserted_id},
                {
                    "$set": {
                        "status": "failed",
                        "error_message": error_message,
                    }
                },
            )
        except PyMongoError:
            pass

        messages.error(
            request,
            f"Recording uploaded, but transcription failed: {error_message}"
        )
        return redirect("home")

    messages.success(
        request,
        "Recording uploaded and transcribed successfully!"
    )

    return redirect("home")


def translate_recording(request, recording_id):
    from config.languages import SUPPORTED_LANGUAGES
    from ai_analytics.translation import translate_text

    if request.method != "POST":
        return redirect("home")

    target_language = (request.POST.get("target_language") or "").strip().lower()
    if target_language not in SUPPORTED_LANGUAGES:
        messages.error(request, "Please select a valid target language.")
        return redirect("home")

    try:
        recording = recordings_collection.find_one({"recording_id": recording_id})
    except PyMongoError:
        messages.error(request, "Database error. Please check your MongoDB connection.")
        return redirect("home")

    if not recording:
        messages.error(request, "Recording not found.")
        return redirect("home")

    if recording.get("status") != "completed":
        messages.error(request, "Only completed recordings can be translated.")
        return redirect("home")

    transcript = (recording.get("transcript") or "").strip()
    if not transcript:
        messages.error(request, "This recording has no transcript text to translate.")
        return redirect("home")

    source_language = (recording.get("language") or "").strip().lower()
    if source_language not in SUPPORTED_LANGUAGES:
        messages.error(
            request,
            f"Source language '{recording.get('language')}' is not supported for translation."
        )
        return redirect("home")

    try:
        translation_result = translate_text(
            text=transcript,
            source_language=source_language,
            target_language=target_language,
        )

        existing_translations = recording.get("translations")
        if not isinstance(existing_translations, dict):
            existing_translations = {}

        existing_translations[target_language] = {
            "target_language": target_language,
            "target_language_name": SUPPORTED_LANGUAGES[target_language],
            "source_language": translation_result["source_language"],
            "translated_text": translation_result["translated_text"],
            "translated_at": datetime.now(timezone.utc),
        }

        recordings_collection.update_one(
            {"_id": recording["_id"]},
            {"$set": {"translations": existing_translations}},
        )

    except (ValueError, FileNotFoundError) as error:
        messages.error(request, str(error))
        return redirect("home")

    except PyMongoError:
        messages.error(request, "Translation succeeded, but failed to save to MongoDB.")
        return redirect("home")

    except Exception as error:
        messages.error(request, f"Translation failed: {error}")
        return redirect("home")

    messages.success(
        request,
        f"Translated transcript to {SUPPORTED_LANGUAGES[target_language]}!"
    )

    return redirect("home")


def summarize_recording(request, recording_id):
    from ai_analytics.summarization import summarize_transcript

    if request.method != "POST":
        return redirect("home")

    try:
        recording = recordings_collection.find_one({"recording_id": recording_id})
    except PyMongoError:
        logger.exception("MongoDB lookup failed during summarization")
        messages.error(request, "Database connection error. Please try again.")
        return redirect("home")

    if not recording:
        messages.error(request, "Recording not found.")
        return redirect("home")

    if recording.get("status") != "completed":
        messages.error(request, "Only completed recordings can be summarized.")
        return redirect("home")

    transcript = (recording.get("transcript") or "").strip()
    if not transcript:
        messages.error(request, "This recording has no transcript text to summarize.")
        return redirect("home")

    try:
        summary_result = summarize_transcript(transcript)

        analysis_data = {
            "short_summary": summary_result["short_summary"],
            "detailed_summary": summary_result["detailed_summary"],
            "key_discussion_points": summary_result["key_discussion_points"],
            "customer_requirements": summary_result["customer_requirements"],
            "questions_asked": summary_result["questions_asked"],
            "promises_and_commitments": summary_result["promises_and_commitments"],
            "action_items": summary_result["action_items"],
            "unresolved_issues": summary_result["unresolved_issues"],
            "important_dates_and_deadlines": summary_result["important_dates_and_deadlines"],
            "chunks_processed": summary_result["chunks_processed"],
            "model": summary_result["model"],
            "summarized_at": datetime.now(timezone.utc),
        }

        recordings_collection.update_one(
            {"_id": recording["_id"]},
            {"$set": {"analysis": analysis_data}},
        )

    except ValueError as error:
        messages.error(request, str(error))
        return redirect("home")

    except PyMongoError:
        logger.exception("MongoDB update failed while saving analysis")
        messages.error(request, "Summary was generated, but saving to the database failed.")
        return redirect("home")

    except Exception:
        logger.exception("Local summarization failed for recording_id=%s", recording_id)
        messages.error(request, "Unable to generate summary right now. Please try again.")
        return redirect("home")

    messages.success(request, "Conversation summary generated successfully!")

    return redirect("home")


@require_POST
def analyze_recording(request, recording_id):
    from ai_analytics.conversation_intelligence import analyze_conversation
    try:
        recording = recordings_collection.find_one(
            {"recording_id": recording_id}
        )

        if not recording:
            messages.error(request, "Recording not found.")
            return redirect("home")

        if recording.get("status") != "completed":
            messages.error(request, "Recording is not completed.")
            return redirect("home")

        transcript = recording.get("transcript", "")

        if not transcript.strip():
            messages.error(request, "No transcript available.")
            return redirect("home")

        intelligence_data = analyze_conversation(transcript)

        recordings_collection.update_one(
            {"_id": recording["_id"]},
            {
                "$set": {
                    "conversation_intelligence": intelligence_data
                }
            },
        )

        messages.success(
            request,
            "Conversation intelligence analysis completed successfully."
        )

    except Exception as error:
        logger.exception("Conversation analysis failed")
        messages.error(
            request,
            f"Conversation analysis failed: {error}"
        )

    return redirect("home")


def ai_agent_page(request):
    return render(request, "dashboard/ai_agent.html")

def api_agent_page(request):
    return render(request, "dashboard/api_agent.html")
