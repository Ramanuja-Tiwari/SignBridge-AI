from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.cors import CORSMiddleware
from app.api.websocket.control_room_ws import control_room_websocket
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from app.api.websocket.operator_ws import operator_websocket
from app.api.websocket.user_ws import user_websocket
from app.api.routes.auth import router as auth_router
from app.api.routes.health import router as health_router
from app.core.config import settings
from app.api.routes.sessions import router as sessions_router
from app.core.database import (
    close_mongo_connection,
    connect_to_mongo,
)
from app.core.logger import logger


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# REST APIs
app.include_router(health_router)
app.include_router(auth_router)
app.include_router(sessions_router)

@app.websocket("/ws/test")
async def websocket_test(websocket: WebSocket):
    await websocket.accept()

    print("WEBSOCKET CONNECTED")

    try:
        await websocket.send_json({
            "type": "connection",
            "message": "WebSocket is working!"
        })

        while True:
            data = await websocket.receive_text()

            print("RECEIVED:", data)

            await websocket.send_json({
                "type": "echo",
                "message": data
            })

    except WebSocketDisconnect:
        print("WEBSOCKET DISCONNECTED")


@app.on_event("startup")
async def startup():
    await connect_to_mongo()
    logger.info("SignBridge API Started")


@app.on_event("shutdown")
async def shutdown():
    await close_mongo_connection()
    logger.info("SignBridge API Stopped")


@app.get("/")
async def root():
    return {
        "message": f"Welcome to {settings.APP_NAME}"
    }

app.add_api_websocket_route(
    "/ws/user/{session_id}/{user_id}",
    user_websocket,
)

app.add_api_websocket_route(
    "/ws/operator/{session_id}/{operator_id}",
    operator_websocket,
)
app.add_api_websocket_route(
    "/ws/control-room/{operator_id}",
    control_room_websocket,
)