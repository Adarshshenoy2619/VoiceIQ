import json

from django.test import SimpleTestCase

from ai_agent.schemas import (
    parse_agent_response,
    validate_tool_arguments,
)


class AgentSchemaTests(SimpleTestCase):

    def test_valid_latest_recording_tool(self):
        response = json.dumps({
            "action": "tool_call",
            "tool": "get_latest_recording",
            "arguments": {}
        })

        result = parse_agent_response(response)

        self.assertEqual(result["action"], "tool_call")
        self.assertEqual(result["tool"], "get_latest_recording")

    def test_valid_translation_tool(self):
        response = json.dumps({
            "action": "tool_call",
            "tool": "translate_recording",
            "arguments": {
                "target_language": "Hindi"
            }
        })

        result = parse_agent_response(response)

        self.assertEqual(
            result["arguments"]["target_language"],
            "Hindi"
        )

    def test_reject_unauthorized_tool(self):
        response = json.dumps({
            "action": "tool_call",
            "tool": "delete_database",
            "arguments": {}
        })

        with self.assertRaises(ValueError):
            parse_agent_response(response)

    def test_reject_invalid_recording_id(self):
        with self.assertRaises(ValueError):
            validate_tool_arguments(
                "get_recording",
                {"recording_id": "invalid-id"}
            )

    def test_accept_valid_recording_id(self):
        recording_id = "61c8cbcd675949c1b7515d75fef87f4f"

        result = validate_tool_arguments(
            "get_recording",
            {"recording_id": recording_id}
        )

        self.assertEqual(result["recording_id"], recording_id)

    def test_reject_unexpected_arguments(self):
        with self.assertRaises(ValueError):
            validate_tool_arguments(
                "get_latest_recording",
                {"unexpected": "value"}
            )

    def test_reject_missing_translation_language(self):
        with self.assertRaises(ValueError):
            validate_tool_arguments(
                "translate_recording",
                {}
            )

    def test_reject_invalid_search_limit(self):
        with self.assertRaises(ValueError):
            validate_tool_arguments(
                "search_recordings",
                {"limit": 100}
            )

    def test_accept_valid_search_limit(self):
        result = validate_tool_arguments(
            "search_recordings",
            {"limit": 10}
        )

        self.assertEqual(result["limit"], 10)

    def test_parse_final_answer(self):
        response = json.dumps({
            "action": "final_answer",
            "answer": "Analysis completed successfully."
        })

        result = parse_agent_response(response)

        self.assertEqual(result["action"], "final_answer")
        self.assertEqual(
            result["answer"],
            "Analysis completed successfully."
        )

    def test_parse_json_inside_code_fence(self):
        response = '''```json
        {
            "action": "final_answer",
            "answer": "VoiceIQ is working."
        }
        ```'''

        result = parse_agent_response(response)

        self.assertEqual(result["action"], "final_answer")

    def test_reject_invalid_json(self):
        with self.assertRaises(ValueError):
            parse_agent_response("This is not JSON")