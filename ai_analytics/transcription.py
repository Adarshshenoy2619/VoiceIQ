import os

import logging
import subprocess
import tempfile

from pathlib import Path

from faster_whisper import WhisperModel
from .diarization import diarize_audio

logger = logging.getLogger(__name__)


# Load Whisper only when transcription is requested.
_model = None


def get_whisper_model():
    global _model

    if _model is None:
        print("Loading Faster-Whisper model...")
        _model = WhisperModel(
            "small",
            device="cpu",
            compute_type="int8"
        )
        print("Whisper model loaded successfully!")

    return _model


def assign_speakers(transcript_segments, speaker_segments):
    """Assign the speaker with the greatest time overlap."""

    for segment in transcript_segments:

        best_speaker = "UNKNOWN"
        best_overlap = 0.0

        for speaker_segment in speaker_segments:

            overlap_start = max(
                segment["start"],
                speaker_segment["start"]
            )

            overlap_end = min(
                segment["end"],
                speaker_segment["end"]
            )

            overlap = max(0.0, overlap_end - overlap_start)

            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = speaker_segment["speaker"]

        segment["speaker"] = best_speaker

    return transcript_segments



def prepare_audio_for_diarization(audio_path):
    """Convert audio to standard WAV for Pyannote."""

    temp_file = tempfile.NamedTemporaryFile(
        suffix=".wav",
        delete=False
    )

    temp_path = Path(temp_file.name)
    temp_file.close()

    ffmpeg_dir = (
        Path(os.environ["LOCALAPPDATA"])
        / "Microsoft"
        / "WinGet"
        / "Packages"
        / "Gyan.FFmpeg.Shared_Microsoft.Winget.Source_8wekyb3d8bbwe"
        / "ffmpeg-9.1-full_build-shared"
        / "bin"
    )

    process_env = os.environ.copy()
    process_env["PATH"] = (
        str(ffmpeg_dir) + os.pathsep + process_env.get("PATH", "")
    )

    try:
        subprocess.run(
            [
                str(ffmpeg_dir / "ffmpeg.exe"),
                "-y",
                "-i", str(audio_path),
                "-map", "0:a:0",
                "-vn",
                "-ar", "16000",
                "-ac", "1",
                "-c:a", "pcm_s16le",
                str(temp_path)
            ],
            check=True,
            capture_output=True,
            text=True,
            env=process_env
        )

        return temp_path

    except Exception:
        temp_path.unlink(missing_ok=True)
        raise



def transcribe_audio(audio_path):

    audio_path = Path(audio_path)

    if not audio_path.exists():
        raise FileNotFoundError(
            f"Audio file not found: {audio_path}"
        )

    # Step 1: Transcription using Whisper
    segments, info = get_whisper_model().transcribe(
        str(audio_path),
        beam_size=5,
        vad_filter=True
    )

    transcript_segments = []
    full_text = []

    for segment in segments:

        text = segment.text.strip()

        transcript_segments.append({
            "start": round(segment.start, 2),
            "end": round(segment.end, 2),
            "text": text
        })

        full_text.append(text)

    # Step 2: Speaker diarization using Pyannote
    diarization_status = "failed"
    diarization_error = None
    speakers = []

    temp_wav = None

    try:
        temp_wav = prepare_audio_for_diarization(audio_path)

        diarization_result = diarize_audio(temp_wav)

        speakers = diarization_result["speakers"]

        transcript_segments = assign_speakers(
            transcript_segments,
            diarization_result["segments"]
        )

        diarization_status = "completed"

    except Exception as error:
        logger.exception("Speaker diarization failed: %s", error)

        diarization_error = str(error)

        for segment in transcript_segments:
            segment["speaker"] = "UNKNOWN"

    finally:
        if temp_wav is not None:
            temp_wav.unlink(missing_ok=True)

    return {
        "transcript": " ".join(full_text),
        "language": info.language,
        "language_probability": round(
            info.language_probability, 4
        ),
        "segments": transcript_segments,
        "speakers": speakers,
        "diarization_status": diarization_status,
        "diarization_error": diarization_error
    }
