
import os
import logging
from pathlib import Path

# Make FFmpeg DLLs available to Python on Windows
_FFMPEG_BIN = (
    Path(os.environ["LOCALAPPDATA"])
    / "Microsoft"
    / "WinGet"
    / "Packages"
    / "Gyan.FFmpeg.Shared_Microsoft.Winget.Source_8wekyb3d8bbwe"
    / "ffmpeg-9.1-full_build-shared"
    / "bin"
)

_FFMPEG_DLL_HANDLE = None

if os.name == "nt" and _FFMPEG_BIN.is_dir():
    os.environ["PATH"] = (
        str(_FFMPEG_BIN) + os.pathsep + os.environ.get("PATH", "")
    )
    _FFMPEG_DLL_HANDLE = os.add_dll_directory(str(_FFMPEG_BIN))

from dotenv import load_dotenv
from pyannote.audio import Pipeline


logger = logging.getLogger(__name__)

load_dotenv()

_pipeline = None


def get_diarization_pipeline():
    """Load the speaker diarization model once."""

    global _pipeline

    if _pipeline is None:
        token = os.getenv("HUGGING_FACE_TOKEN")

        if not token:
            raise EnvironmentError(
                "HUGGING_FACE_TOKEN not found in .env"
            )

        logger.info("Loading speaker diarization model...")

        _pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-community-1",
            token=token
        )

        if _pipeline is None:
            raise RuntimeError(
                "Could not load speaker diarization model."
            )

        logger.info("Speaker diarization model loaded.")

    return _pipeline


def diarize_audio(audio_path):
    """Identify speaker turns in an audio recording."""

    audio_path = Path(audio_path)

    if not audio_path.exists():
        raise FileNotFoundError(
            f"Audio file not found: {audio_path}"
        )

    pipeline = get_diarization_pipeline()

    result = pipeline(str(audio_path))

    # pyannote Community-1 output
    diarization = getattr(
        result,
        "speaker_diarization",
        result
    )

    speaker_segments = []

    for turn, speaker in diarization:
        speaker_segments.append({
            "start": round(turn.start, 2),
            "end": round(turn.end, 2),
            "speaker": str(speaker)
        })

    return {
        "speakers": sorted({
            item["speaker"] for item in speaker_segments
        }),
        "segments": speaker_segments
    }