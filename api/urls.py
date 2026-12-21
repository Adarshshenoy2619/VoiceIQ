from django.urls import path
from . import views

urlpatterns = [
    path("health/", views.health_check, name="api_health"),
    path("recordings/", views.list_recordings, name="api_recordings"),
    path("recordings/<str:recording_id>/", views.recording_detail, name="api_recording_detail"),
    path("agent/chat/", views.agent_chat, name="api_agent_chat"),
    path("upload/", views.audio_upload, name="api_audio_upload"),
]