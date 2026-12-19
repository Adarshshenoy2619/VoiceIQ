
import os

from django.http import FileResponse, Http404

from reports.pdf_generator import generate_pdf_report


def download_pdf_report(request, recording_id):
    result = generate_pdf_report(recording_id)

    if not result.get("success"):
        raise Http404(result.get("error", "PDF report not available."))

    file_path = result.get("file_path")

    if not file_path or not os.path.isfile(file_path):
        raise Http404("PDF report file not found.")

    return FileResponse(
        open(file_path, "rb"),
        as_attachment=True,
        filename=result["filename"],
        content_type="application/pdf",
    )
