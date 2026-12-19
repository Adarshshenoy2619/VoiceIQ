import os
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure


MONGO_URI = os.getenv(
"MONGO_URI",
"mongodb://localhost:27017/"
)

client = MongoClient(
MONGO_URI,
serverSelectionTimeoutMS=5000
)

db = client["voiceiq"]

recordings_collection = db["recordings"]
analysis_collection = db["analysis"]
agent_memory_collection = db["agent_memory"]

def check_mongodb():
    try:
        client.admin.command("ping")
        print("MongoDB connected successfully!")
        return True
 
    except ConnectionFailure as error:
        print("MongoDB connection failed:", error)
    return False
