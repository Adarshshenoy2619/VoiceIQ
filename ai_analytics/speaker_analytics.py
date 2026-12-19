
from collections import defaultdict


def analyze_speakers(segments):
    """
    Generate speaker-wise statistics from diarized transcript segments.
    """

    speakers = defaultdict(lambda: {
        "transcript": [],
        "speaking_duration": 0.0,
        "turn_count": 0
    })

    total_duration = 0.0

    for segment in segments:

        speaker = segment.get("speaker", "UNKNOWN")
        text = segment.get("text", "").strip()

        start = float(segment.get("start", 0))
        end = float(segment.get("end", 0))

        duration = max(0.0, end - start)

        if not text or speaker == "UNKNOWN":
            continue

        speakers[speaker]["transcript"].append(text)
        speakers[speaker]["speaking_duration"] += duration
        speakers[speaker]["turn_count"] += 1

        total_duration += duration

    results = {}

    for speaker, data in speakers.items():

        duration = data["speaking_duration"]

        results[speaker] = {
            "transcript": " ".join(data["transcript"]),
            "speaking_duration": round(duration, 2),
            "turn_count": data["turn_count"],
            "speaking_percentage": round(
                (duration / total_duration) * 100, 2
            ) if total_duration else 0
        }

    return {
        "speakers": results,
        "total_speaking_duration": round(total_duration, 2),
        "speaker_count": len(results)
    }
