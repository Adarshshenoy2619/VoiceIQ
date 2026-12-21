
from django.urls import path
from reports.views import download_pdf_report
from . import views

urlpatterns = [
    path("", views.home, name="home"),
    path("upload/", views.upload_audio, name="upload_audio"),
    path("translate/<str:recording_id>/", views.translate_recording, name="translate_recording"),
    path("summarize/<str:recording_id>/", views.summarize_recording, name="summarize_recording"),
    path("analyze/<str:recording_id>/", views.analyze_recording, name="analyze_recording"),
    path("reports/<str:recording_id>/pdf/", download_pdf_report, name="download_pdf_report",),
    path("ai-agent/", views.ai_agent_page, name="ai_agent_page"),
    path("api-agent/", views.api_agent_page, name="api_agent_page"),
]
