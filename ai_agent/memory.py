
from database.mongodb import agent_memory_collection


class AgentMemory:

    def __init__(self, max_messages=12):
        self.max_messages = max_messages

        agent_memory_collection.create_index(
            "session_id",
            unique=True
        )

    def add_message(self, session_id, role, content):

        if not session_id:
            raise ValueError("Session ID is required.")

        if role not in {"user", "assistant"}:
            raise ValueError("Invalid message role.")

        if not isinstance(content, str) or not content.strip():
            raise ValueError("Message content cannot be empty.")

        message = {
            "role": role,
            "content": content.strip()
        }

        agent_memory_collection.update_one(
            {"session_id": str(session_id)},
            {
                "$push": {
                    "messages": {
                        "$each": [message],
                        "$slice": -self.max_messages
                    }
                }
            },
            upsert=True
        )

    def get_history(self, session_id):

        if not session_id:
            return []

        document = agent_memory_collection.find_one(
            {"session_id": str(session_id)},
            {"_id": 0, "messages": 1}
        )

        if not document:
            return []

        return document.get("messages", [])

    def clear_session(self, session_id):

        if not session_id:
            return False

        result = agent_memory_collection.delete_one(
            {"session_id": str(session_id)}
        )

        return result.deleted_count > 0

    def list_sessions(self, limit=20):

        limit = max(1, min(int(limit), 100))

        sessions = agent_memory_collection.find(
            {},
            {
                "_id": 0,
                "session_id": 1,
                "messages": 1
            }
        ).limit(limit)

        return [
            {
                "session_id": item["session_id"],
                "message_count": len(item.get("messages", []))
            }
            for item in sessions
        ]


agent_memory = AgentMemory()
