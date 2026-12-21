import json
import logging
import os
import re
import uuid
from datetime import datetime, timezone

from django.conf import settings
from django.core.files.storage import FileSystemStorage
from django.http import JsonResponse
from django.views.decorators.http import require_GET, require_POST
from django.views.decorators.csrf import csrf_exempt

from pymongo.errors import PyMongoError

from config.upload_settings import ALLOWED_EXTENSIONS, MAX_FILE_SIZE
from database.mongodb import recordings_collection

logger = logging.getLogger(__name__)

@require_GET
def health_check(request):
    return JsonResponse({
        "success": True,
        "application": "VoiceIQ",
        "status": "healthy",
        "message": "VoiceIQ API is running."
    })


@require_GET
def list_recordings(request):
    try:
        limit = int(request.GET.get("limit", 10))
        page = int(request.GET.get("page", 1))

        if not 1 <= limit <= 50:
            raise ValueError

        if page < 1:
            raise ValueError

    except (TypeError, ValueError):
        return JsonResponse({
            "success": False,
            "error": "Page must be positive and limit must be between 1 and 50."
        }, status=400)

    status = request.GET.get("status", "").strip()

    allowed_statuses = {
        "uploaded",
        "completed",
        "failed",
        "processing"
    }

    if status and status not in allowed_statuses:
        return JsonResponse({
            "success": False,
            "error": "Invalid recording status."
        }, status=400)

    query = {"status": status} if status else {}

    try:
        total = recordings_collection.count_documents(query)

        recordings = list(
            recordings_collection.find(
                query,
                {
                    "_id": 0,
                    "recording_id": 1,
                    "original_filename": 1,
                    "file_size": 1,
                    "file_format": 1,
                    "status": 1,
                    "uploaded_at": 1,
                    "language": 1,
                    "language_probability": 1,
                    "diarization_status": 1,
                    "error_message": 1
                }
            )
            .sort("uploaded_at", -1)
            .skip((page - 1) * limit)
            .limit(limit)
        )

        for recording in recordings:
            if recording.get("uploaded_at"):
                recording["uploaded_at"] = (
                    recording["uploaded_at"].isoformat()
                )

        return JsonResponse({
            "success": True,
            "count": len(recordings),
            "total": total,
            "page": page,
            "limit": limit,
            "recordings": recordings
        })

    except PyMongoError:
        return JsonResponse({
            "success": False,
            "error": "Unable to retrieve recordings."
        }, status=503)

@require_GET
def recording_detail(request, recording_id):

    if not re.fullmatch(r"[a-fA-F0-9]{32}", recording_id):
        return JsonResponse({
            "success": False,
            "error": "Invalid recording ID."
        }, status=400)

    try:
        recording = recordings_collection.find_one(
            {"recording_id": recording_id},
            {
                "_id": 0,
                "recording_id": 1,
                "original_filename": 1,
                "file_size": 1,
                "file_format": 1,
                "status": 1,
                "uploaded_at": 1,
                "language": 1,
                "language_probability": 1,
                "diarization_status": 1,
                 "diarization_error": 1,
                "transcript": 1,
                "segments": 1,
                "speakers": 1,
                "speaker_analytics": 1,
                "conversation_intelligence": 1,
                "pdf_report_status": 1,
                "error_message": 1,

            }
        )

        if not recording:
            return JsonResponse({
                "success": False,
                "error": "Recording not found."
            }, status=404)

        if recording.get("uploaded_at"):
            recording["uploaded_at"] = recording["uploaded_at"].isoformat()

        return JsonResponse({
            "success": True,
            "recording": recording
        })

    except PyMongoError:
        return JsonResponse({
            "success": False,
            "error": "Unable to retrieve recording."
        }, status=503)

@require_POST
def agent_chat(request):
    from ai_agent.agent import run_agent
    if request.content_type != "application/json":
        return JsonResponse({
            "success": False,
            "error": "Content-Type must be application/json."
        }, status=415)

    try:
        data = json.loads(request.body)

    except (json.JSONDecodeError, UnicodeDecodeError):
        return JsonResponse({
            "success": False,
            "error": "Invalid JSON request."
        }, status=400)

    if not isinstance(data, dict):
        return JsonResponse({
            "success": False,
            "error": "Request body must be a JSON object."
        }, status=400)

    user_message = data.get("message")

    if not isinstance(user_message, str) or not user_message.strip():
        return JsonResponse({
            "success": False,
            "error": "Message is required."
        }, status=400)

    if len(user_message) > 5000:
        return JsonResponse({
            "success": False,
            "error": "Message cannot exceed 5000 characters."
        }, status=400)

    try:
        if not request.session.session_key:
            request.session.create()

        session_id = f"api_{request.session.session_key}"

        result = run_agent(
            user_message=user_message,
            session_id=session_id
        )

        return JsonResponse({
            "success": result.get("status") in {
                "success",
                "needs_clarification"
            },
            **result
        })

    except Exception:
        logger.exception("AI Agent API request failed.")

        return JsonResponse({
            "success": False,
            "error": "The AI Agent could not process your request."
        }, status=500)



@csrf_exempt
@require_POST
def audio_upload(request):
    audio = request.FILES.get("audio")

    if not audio:
        return JsonResponse({
            "success": False,
            "error": "Audio file is required. Use the form field 'audio'."
        }, status=400)

    extension = os.path.splitext(audio.name)[1].lower()

    if extension not in ALLOWED_EXTENSIONS:
        return JsonResponse({
            "success": False,
            "error": "Unsupported audio format."
        }, status=415)

    if audio.size == 0:
        return JsonResponse({
            "success": False,
            "error": "Uploaded audio file is empty."
        }, status=400)

    if audio.size > MAX_FILE_SIZE:
        return JsonResponse({
            "success": False,
            "error": "File exceeds the 100 MB upload limit."
        }, status=413)

    upload_directory = settings.MEDIA_ROOT / "audio"
    upload_directory.mkdir(parents=True, exist_ok=True)

    filename = f"{uuid.uuid4().hex}{extension}"
    storage = FileSystemStorage(location=upload_directory)

    try:
        saved_name = storage.save(filename, audio)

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

        recordings_collection.insert_one(recording_data)

    except PyMongoError:
        if "saved_name" in locals():
            storage.delete(saved_name)

        logger.exception("Audio upload database operation failed.")

        return JsonResponse({
            "success": False,
            "error": "Could not save recording information to the database."
        }, status=503)

    except Exception:
        if "saved_name" in locals():
            storage.delete(saved_name)

        logger.exception("Audio file could not be saved.")

        return JsonResponse({
            "success": False,
            "error": "Could not save the uploaded audio file."
        }, status=500)

    return JsonResponse({
        "success": True,
        "message": "Audio uploaded successfully and added to the processing queue.",
        "recording_id": recording_data["recording_id"],
        "status": "uploaded",
    }, status=202)
