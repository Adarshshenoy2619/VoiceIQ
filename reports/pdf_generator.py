
import os
import re
from datetime import datetime
from xml.sax.saxutils import escape

from django.conf import settings

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
)

from database.mongodb import recordings_collection


ENGLISH_FONT_PATH = (
    settings.BASE_DIR
    / "assets"
    / "fonts"
    / "NotoSans-Regular.ttf"
)

DEVANAGARI_FONT_PATH = (
    settings.BASE_DIR
    / "assets"
    / "fonts"
    / "NotoSansDevanagari-Regular.ttf"
)

FONT_NAME = "NotoSans"
DEVANAGARI_FONT_NAME = "NotoDevanagari"


def register_report_fonts():
    """Register English and Devanagari fonts with ReportLab."""

    if not ENGLISH_FONT_PATH.exists():
        raise FileNotFoundError(
            f"English PDF font not found: {ENGLISH_FONT_PATH}"
        )

    if not DEVANAGARI_FONT_PATH.exists():
        raise FileNotFoundError(
            f"Devanagari PDF font not found: {DEVANAGARI_FONT_PATH}"
        )

    if FONT_NAME not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(
            TTFont(FONT_NAME, str(ENGLISH_FONT_PATH))
        )

    if DEVANAGARI_FONT_NAME not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(
            TTFont(
                DEVANAGARI_FONT_NAME,
                str(DEVANAGARI_FONT_PATH),
                shapable=True,
            )
        )

    pdfmetrics.registerFontFamily(
        FONT_NAME,
        normal=FONT_NAME,
        bold=FONT_NAME,
        italic=FONT_NAME,
        boldItalic=FONT_NAME,
    )

    pdfmetrics.registerFontFamily(
        DEVANAGARI_FONT_NAME,
        normal=DEVANAGARI_FONT_NAME,
        bold=DEVANAGARI_FONT_NAME,
        italic=DEVANAGARI_FONT_NAME,
        boldItalic=DEVANAGARI_FONT_NAME,
    )


def safe_text(value):
    """Convert values into safe printable text."""
    if value is None:
        return "Not available"

    if isinstance(value, (dict, list, tuple)):
        value = str(value)

    return escape(str(value)).replace("\n", "<br/>")


def make_styles():
    styles = getSampleStyleSheet()

    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            fontName=FONT_NAME,
            fontSize=21,
            leading=28,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#17365D"),
            spaceAfter=8,
        )
    )

    styles.add(
        ParagraphStyle(
            name="SectionHeading",
            parent=styles["Heading2"],
            fontName=FONT_NAME,
            fontSize=14,
            leading=20,
            textColor=colors.HexColor("#17365D"),
            spaceBefore=14,
            spaceAfter=7,
        )
    )

    styles.add(
        ParagraphStyle(
            name="ReportBody",
            parent=styles["BodyText"],
            fontName=FONT_NAME,
            fontSize=9,
            leading=14,
            alignment=TA_LEFT,
            spaceAfter=5,
        )
    )

    styles.add(
        ParagraphStyle(
            name="SmallText",
            parent=styles["BodyText"],
            fontName=FONT_NAME,
            fontSize=8,
            leading=11,
        )
    )

    return styles


def add_section(story, heading, styles):
    story.append(Paragraph(escape(heading), styles["SectionHeading"]))


def add_field(story, label, value, styles):
    story.append(
        Paragraph(
            f"<b>{escape(label)}:</b> {safe_text(value)}",
            styles["ReportBody"],
        )
    )


def add_list(story, heading, values, styles):
    if not values:
        return

    add_section(story, heading, styles)

    for item in values:
        if isinstance(item, dict):
            item = " | ".join(
                f"{key}: {value}"
                for key, value in item.items()
            )

        story.append(
            Paragraph(
                f"&#8226; {safe_text(item)}",
                styles["ReportBody"],
            )
        )


def footer(canvas, document):
    canvas.saveState()

    canvas.setFont(FONT_NAME, 8)
    canvas.setFillColor(colors.grey)

    canvas.drawString(
        18 * mm,
        12 * mm,
        "VoiceIQ | Conversation Intelligence Report",
    )

    canvas.drawRightString(
        A4[0] - 18 * mm,
        12 * mm,
        f"Page {document.page}",
    )

    canvas.restoreState()


def generate_pdf_report(recording_id):
    """
    Generate a PDF from already-saved MongoDB recording data.

    Does not rerun transcription, translation, summarization,
    or conversation intelligence models.
    """

    if not recording_id:
        raise ValueError("Recording ID is required.")

    recording = recordings_collection.find_one(
        {"recording_id": str(recording_id)},
        {"_id": 0},
    )

    if not recording:
        raise ValueError("Recording not found.")

    if recording.get("status") != "completed":
        raise ValueError(
            "PDF reports can only be generated for completed recordings."
        )

    transcript = recording.get("transcript", "")

    if not transcript:
        raise ValueError("Transcript is not available.")

    register_report_fonts()
    styles = make_styles()

    report_directory = settings.MEDIA_ROOT / "reports"
    os.makedirs(report_directory, exist_ok=True)

    safe_id = re.sub(
        r"[^A-Za-z0-9_-]",
        "_",
        str(recording_id),
    )

    filename = f"voiceiq_report_{safe_id}.pdf"
    file_path = report_directory / filename

    document = SimpleDocTemplate(
        str(file_path),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=20 * mm,
        title="VoiceIQ Conversation Report",
        author="VoiceIQ",
    )

    story = []

    story.append(
        Paragraph(
            "VoiceIQ Conversation Report",
            styles["ReportTitle"],
        )
    )

    story.append(
        Paragraph(
            "AI-powered Audio Analysis",
            styles["ReportBody"],
        )
    )

    story.append(Spacer(1, 10))

    add_section(story, "Recording Information", styles)

    add_field(
        story,
        "Filename",
        recording.get("original_filename"),
        styles,
    )

    add_field(
        story,
        "Recording ID",
        recording.get("recording_id"),
        styles,
    )

    add_field(
        story,
        "Language",
        recording.get("language"),
        styles,
    )

    add_field(
        story,
        "Status",
        recording.get("status"),
        styles,
    )

    uploaded_at = recording.get("uploaded_at")

    if uploaded_at:
        add_field(
            story,
            "Uploaded At",
            uploaded_at,
            styles,
        )

    # Transcript
    add_section(story, "Full Transcript", styles)

    story.append(
        Paragraph(
            safe_text(transcript),
            styles["ReportBody"],
        )
    )

    # Summary
    summary = recording.get("analysis")

    if summary:
        add_section(story, "Conversation Summary", styles)

        if isinstance(summary, dict):
            for key, value in summary.items():
                add_field(
                    story,
                    key.replace("_", " ").title(),
                    value,
                    styles,
                )
        else:
            story.append(
                Paragraph(
                    safe_text(summary),
                    styles["ReportBody"],
                )
            )

   
    # Conversation intelligence
    intelligence = recording.get("conversation_intelligence")

    if intelligence:
        add_section(
            story,
            "Conversation Intelligence",
            styles,
        )

        main_fields = [
            "overall_sentiment",
            "customer_stance",
            "purchase_intent",
        ]

        for key in main_fields:
            if key in intelligence:
                add_field(
                    story,
                    key.replace("_", " ").title(),
                    intelligence[key],
                    styles,
                )

        quality = intelligence.get("conversation_quality", {})

        if isinstance(quality, dict) and quality:
            add_section(story, "Conversation Quality", styles)

            for key in ["rating", "score", "reason"]:
                if key in quality:
                    add_field(
                        story,
                        key.replace("_", " ").title(),
                        quality[key],
                        styles,
                    )

        list_fields = [
            ("Sentiment Evidence", "sentiment_evidence"),
            ("Purchase Intent Evidence", "purchase_intent_evidence"),
            ("Engagement Indicators", "engagement_indicators"),
            ("Objections", "objections"),
            ("Commitments", "commitments_by_speaker"),
            ("Recommended Follow-ups", "recommended_follow_ups"),
        ]

        for heading, key in list_fields:
            add_list(
                story,
                heading,
                intelligence.get(key),
                styles,
            )


   
    # Speaker analytics
    speaker_data = recording.get("speaker_analytics")

    if speaker_data:
        add_section(story, "Speaker Analytics", styles)

        speakers = speaker_data.get("speakers", {})

        if isinstance(speakers, dict) and speakers:
            table_data = [
                [
                    "Speaker",
                    "Duration (sec)",
                    "Turns",
                    "Speaking %",
                ]
            ]

            for speaker_id, details in speakers.items():
                if not isinstance(details, dict):
                    continue

                table_data.append([
                    safe_text(speaker_id),
                    safe_text(details.get("speaking_duration")),
                    safe_text(details.get("turn_count")),
                    safe_text(details.get("speaking_percentage")),
                ])

            if len(table_data) > 1:
                table = Table(
                    table_data,
                    repeatRows=1,
                    colWidths=[
                        35 * mm,
                        35 * mm,
                        25 * mm,
                        40 * mm,
                    ],
                )

                table.setStyle(
                    TableStyle([
                        ("BACKGROUND", (0, 0), (-1, 0),
                         colors.HexColor("#17365D")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTNAME", (0, 0), (-1, -1), FONT_NAME),
                        ("FONTSIZE", (0, 0), (-1, -1), 8),
                        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("PADDING", (0, 0), (-1, -1), 6),
                    ])
                )

                story.append(table)

        add_field(
            story,
            "Total Speaking Duration (seconds)",
            speaker_data.get("total_speaking_duration"),
            styles,
        )

        add_field(
            story,
            "Speaker Count",
            speaker_data.get("speaker_count"),
            styles,
        )


    # Saved translations
    translations = recording.get("translations", {})

    if translations:
        story.append(PageBreak())
        add_section(story, "Saved Translations", styles)

        for language, translation_data in translations.items():
            add_section(
                story,
                f"Translation: {language.upper()}",
                styles,
            )

            if isinstance(translation_data, dict):
                translated_text = (
                    translation_data.get("translated_text")
                    or translation_data.get("translation")
                    or translation_data.get("text")
                )
            else:
                translated_text = translation_data

            story.append(
                Paragraph(
                    safe_text(translated_text),
                    styles["ReportBody"],
                )
            )

    document.build(
        story,
        onFirstPage=footer,
        onLaterPages=footer,
    )

    return {
        "success": True,
        "recording_id": str(recording_id),
        "filename": filename,
        "file_path": str(file_path),
        "download_url": f"{settings.MEDIA_URL}reports/{filename}",
        "file_size": os.path.getsize(file_path),
    }
