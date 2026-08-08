from fastapi import FastAPI

from app.api.router import api_router
from app.core.config import settings
from app.core.logger import logger
from app.core.database import (
    connect_to_mongo,
    close_mongo_connection,
)

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
)

app.include_router(api_router)


@app.on_event("startup")
async def startup():
    await connect_to_mongo()
    logger.info("SignBridge API Started")


@app.on_event("shutdown")
async def shutdown():
    await close_mongo_connection()
    logger.info(" SignBridge API Stopped")


@app.get("/")
async def root():
    logger.info("Root endpoint accessed")

    return {
        "message": f"Welcome to {settings.APP_NAME}"
    }