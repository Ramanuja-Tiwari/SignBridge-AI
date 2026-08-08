from motor.motor_asyncio import AsyncIOMotorClient

from app.core.config import settings
from app.core.logger import logger


class MongoDB:
    client: AsyncIOMotorClient | None = None
    database = None


mongodb = MongoDB()


async def connect_to_mongo():
    try:
        mongodb.client = AsyncIOMotorClient(settings.MONGODB_URI)
        mongodb.database = mongodb.client[settings.DATABASE_NAME]

        await mongodb.client.admin.command("ping")

        logger.info("Connected to MongoDB")

    except Exception as e:
        logger.error(f" MongoDB Connection Error: {e}")
        raise


async def close_mongo_connection():
    if mongodb.client:
        mongodb.client.close()
        logger.info("MongoDB Connection Closed")