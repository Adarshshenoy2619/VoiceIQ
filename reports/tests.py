import tempfile
from pathlib import Path
from unittest.mock import patch

from django.test import SimpleTestCase
from django.urls import reverse


class PDFReportViewTests(SimpleTestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.pdf_path = Path(self.temp_dir.name) / "test_report.pdf"
        self.pdf_path.write_bytes(b"%PDF-1.4 test report content")

        self.recording_id = "61c8cbcd675949c1b7515d75fef87f4f"
        self.url = reverse(
            "download_pdf_report",
            args=[self.recording_id]
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    @patch("reports.views.generate_pdf_report")
    def test_successful_pdf_download(self, mock_generate):
        mock_generate.return_value = {
            "success": True,
            "filename": "test_report.pdf",
            "file_path": str(self.pdf_path),
        }

        response = self.client.get(self.url)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response["Content-Type"], "application/pdf")
        self.assertIn("attachment", response["Content-Disposition"])

        content = b"".join(response.streaming_content)

        self.assertEqual(content, b"%PDF-1.4 test report content")
        mock_generate.assert_called_once_with(self.recording_id)

    @patch("reports.views.generate_pdf_report")
    def test_pdf_generation_failure_returns_404(self, mock_generate):
        mock_generate.return_value = {
            "success": False,
            "error": "Recording not found.",
        }

        response = self.client.get(self.url)

        self.assertEqual(response.status_code, 404)

    @patch("reports.views.generate_pdf_report")
    def test_missing_pdf_file_returns_404(self, mock_generate):
        mock_generate.return_value = {
            "success": True,
            "filename": "missing.pdf",
            "file_path": str(self.pdf_path.parent / "missing.pdf"),
        }

        response = self.client.get(self.url)

        self.assertEqual(response.status_code, 404)