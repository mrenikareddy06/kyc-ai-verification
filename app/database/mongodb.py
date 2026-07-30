from motor.motor_asyncio import AsyncIOMotorClient
from app.core.config import settings

client: AsyncIOMotorClient = None
db = None


async def connect_to_mongo():
    global client, db
    client = AsyncIOMotorClient(
        settings.MONGODB_URL,
        serverSelectionTimeoutMS=3000,
    )
    db = client[settings.MONGODB_DB_NAME]
    await client.admin.command("ping")
    await db.kyc_records.create_index("created_at")
    await db.kyc_records.create_index("status")


async def close_mongo_connection():
    global client
    if client:
        client.close()


def get_database():
    return db
