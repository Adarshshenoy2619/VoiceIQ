@'
# VoiceIQ — AI-Powered Voice Conversation Intelligence

VoiceIQ is a Django-based application that processes audio recordings and converts conversations into structured, actionable insights.

It combines speech recognition, speaker diarization, translation, summarization, conversation intelligence, and PDF reporting. Its AI inference pipeline is designed to run locally using downloaded models rather than external AI inference APIs.

## Key Features

- **Audio Upload:** Upload audio recordings through the Django dashboard.
- **Speech-to-Text:** Transcribe recordings using Faster-Whisper.
- **Language Detection:** Identify the language detected in the recording.
- **Speaker Diarization:** Identify different speakers and associate transcript segments with speaker labels.
- **Translation:** Translate transcripts using the local M2M100 model.
- **Conversation Summarization:** Generate concise summaries using a local Qwen model.
- **Conversation Intelligence:** Analyse sentiment, customer stance, purchase intent, objections, commitments, recommended follow-ups, and conversation quality.
- **Speaker Analytics:** View speaker participation and speaking-time statistics.
- **PDF Reports:** Generate downloadable PDF reports containing conversation information.
- **AI Agent:** Accept natural-language requests and orchestrate supported VoiceIQ operations.
- **Persistent Agent Memory:** Store conversation history by session in MongoDB.

## Technology Stack

| Component | Technology |
|---|---|
| Backend | Python, Django |
| Database | MongoDB |
| Local relational database | SQLite (Django configuration) |
| Speech recognition | Faster-Whisper |
| Speaker diarization | pyannote.audio |
| Translation | M2M100 |
| Conversation intelligence | Qwen2.5-1.5B-Instruct |
| Model inference | CTranslate2, PyTorch |
| PDF generation | ReportLab |
| Audio conversion | FFmpeg |
| Frontend | Django Templates, HTML, CSS, JavaScript |

## Project Structure

```text
VoiceIQ/
│
├── ai_agent/             # AI agent, tools, schemas and memory
├── ai_analytics/         # Transcription, diarization and AI analysis
├── api/                  # API-related application and tests
├── assets/               # Project assets and fonts
├── audio_processing/     # Audio processing functionality
├── config/               # Django project settings and URLs
├── dashboard/            # Dashboard views, URLs and tests
├── database/             # MongoDB connection and collections
├── media/                # Uploaded audio and generated reports
├── models/               # Locally downloaded AI models
├── reports/              # PDF report generation and download views
├── templates/            # Django HTML templates
│
├── manage.py
├── requirements.txt
├── .env                  # Private configuration (not committed)
├── .gitignore
└── README.md
