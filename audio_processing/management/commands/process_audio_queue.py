
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand
from pymongo import ReturnDocument
from pymongo.errors import PyMongoError


from database.mongodb import recordings_collection
from reports.pdf_generator import generate_pdf_report


logger = logging.getLogger(__name__)



def process_next_recording():
    """Claim and process the oldest uploaded recording."""

    recording = recordings_collection.find_one_and_update(
        {"status": "uploaded"},
        {
            "$set": {
                "status": "processing",
                "processing_started_at": datetime.now(timezone.utc),
            }
        },
        sort=[("uploaded_at", 1)],
        return_document=ReturnDocument.AFTER,
    )

    if not recording:
        return False

    recording_id = recording.get("recording_id")

    try:
        from ai_analytics.transcription import transcribe_audio
        from ai_analytics.speaker_analytics import analyze_speakers
        from ai_analytics.conversation_intelligence import analyze_conversation

        saved_path = Path(settings.MEDIA_ROOT) / recording["stored_filename"]

        if not saved_path.is_file():
            raise FileNotFoundError("Uploaded audio file was not found.")

        result = transcribe_audio(str(saved_path))

        transcript = (result.get("transcript") or "").strip()

        if not transcript:
            raise ValueError("Transcription returned an empty transcript.")

        speaker_analytics = {}
        conversation_intelligence = {}

        if result.get("diarization_status") == "completed":
            speaker_analytics = analyze_speakers(
                result.get("segments", [])
            )

        conversation_intelligence = analyze_conversation(transcript)

        recordings_collection.update_one(
            {"_id": recording["_id"]},
            {
                "$set": {
                    "transcript": result["transcript"],
                    "language": result["language"],
                    "language_probability": result["language_probability"],
                    "segments": result["segments"],
                    "speakers": result.get("speakers", []),
                    "diarization_status": result.get(
                        "diarization_status", "pending"
                    ),
                    "diarization_error": result.get("diarization_error"),
                    "speaker_analytics": speaker_analytics,
                    "conversation_intelligence": conversation_intelligence,
                    "status": "completed",
                    "error_message": None,
                    "processed_at": datetime.now(timezone.utc),
                }
            },
        )

        logger.info("Recording %s processed successfully.", recording_id)

    except Exception as error:
        logger.exception("Processing failed for recording %s.", recording_id)

        try:
            recordings_collection.update_one(
                {"_id": recording["_id"]},
                {
                    "$set": {
                        "status": "failed",
                        "error_message": str(error),
                        "processed_at": datetime.now(timezone.utc),
                    }
                },
            )
        except PyMongoError:
            logger.exception("Could not update failed recording status.")

        return True

    try:
        pdf_result = generate_pdf_report(recording_id)

        if pdf_result.get("success"):
            recordings_collection.update_one(
                {"_id": recording["_id"]},
                {
                    "$set": {
                        "pdf_report": {
                            "filename": pdf_result["filename"],
                            "file_path": pdf_result["file_path"],
                            "download_url": pdf_result["download_url"],
                            "file_size": pdf_result["file_size"],
                            "generated_at": datetime.now(timezone.utc),
                        },
                        "pdf_report_status": "completed",
                        "pdf_report_error": None,
                    }
                },
            )
            logger.info("PDF report generated for recording %s.", recording_id)
        else:
            logger.error(
                "PDF report generation failed for %s: %s",
                recording_id,
                pdf_result.get("error"),
            )

    except Exception:
        logger.exception("PDF report generation failed for recording %s.", recording_id)

        recordings_collection.update_one(
            {"_id": recording["_id"]},
            {
                "$set": {
                    "pdf_report_status": "failed",
                    "pdf_report_error": "PDF generation failed.",
                }
            },
        )

    return True



class Command(BaseCommand):
    help = "Process uploaded VoiceIQ recordings in the MongoDB queue."

    def add_arguments(self, parser):
        parser.add_argument(
            "--once",
            action="store_true",
            help="Process at most one recording and exit.",
        )
        parser.add_argument(
            "--poll-interval",
            type=float,
            default=3,
            help="Seconds to wait when the queue is empty.",
        )

    def handle(self, *args, **options):
        once = options["once"]
        poll_interval = options["poll_interval"]

        if poll_interval <= 0:
            self.stdout.write(
                self.style.ERROR("Poll interval must be greater than zero.")
            )
            return

        self.stdout.write(
            self.style.SUCCESS("VoiceIQ audio worker started.")
        )

        while True:
            try:
                processed = process_next_recording()

                if once:
                    if not processed:
                        self.stdout.write("No uploaded recordings in queue.")
                    break

                if not processed:
                    time.sleep(poll_interval)

            except KeyboardInterrupt:
                self.stdout.write("\nAudio worker stopped.")
                break

            except Exception:
                logger.exception("Unexpected audio worker error.")
                if once:
                    raise
                time.sleep(poll_interval)
