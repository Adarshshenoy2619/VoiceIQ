from django.test import SimpleTestCase
from django.urls import reverse, resolve

from dashboard import views
from reports.views import download_pdf_report


class DashboardURLTests(SimpleTestCase):

    def test_home_url(self):
        self.assertEqual(
            reverse("home"),
            "/"
        )

    def test_upload_url(self):
        self.assertEqual(
            reverse("upload_audio"),
            "/upload/"
        )

    def test_translate_url(self):
        recording_id = "61c8cbcd675949c1b7515d75fef87f4f"

        self.assertEqual(
            reverse("translate_recording", args=[recording_id]),
            f"/translate/{recording_id}/"
        )

    def test_summarize_url(self):
        recording_id = "61c8cbcd675949c1b7515d75fef87f4f"

        self.assertEqual(
            reverse("summarize_recording", args=[recording_id]),
            f"/summarize/{recording_id}/"
        )

    def test_analyze_url(self):
        recording_id = "61c8cbcd675949c1b7515d75fef87f4f"

        self.assertEqual(
            reverse("analyze_recording", args=[recording_id]),
            f"/analyze/{recording_id}/"
        )

    def test_pdf_url(self):
        recording_id = "61c8cbcd675949c1b7515d75fef87f4f"

        self.assertEqual(
            reverse("download_pdf_report", args=[recording_id]),
            f"/reports/{recording_id}/pdf/"
        )

    def test_home_resolves_to_correct_view(self):
        self.assertEqual(
            resolve("/").func,
            views.home
        )

    def test_pdf_resolves_to_correct_view(self):
        self.assertEqual(
            resolve(
                "/reports/61c8cbcd675949c1b7515d75fef87f4f/pdf/"
            ).func,
            download_pdf_report
        )