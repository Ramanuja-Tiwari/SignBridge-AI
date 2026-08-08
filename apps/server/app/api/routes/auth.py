from fastapi import APIRouter, Depends, HTTPException, status
from app.api.dependencies import get_current_user

from app.schemas.auth import (
    LoginRequest,
    RegisterRequest,
    TokenResponse,
)
from app.services.auth_service import AuthService


router = APIRouter(
    prefix="/auth",
    tags=["Authentication"],
)


@router.post(
    "/register",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
)
async def register(request: RegisterRequest):

    try:
        token = await AuthService.register(
            name=request.name,
            email=request.email,
            password=request.password,
        )

        return TokenResponse(
            access_token=token,
        )

    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        )


@router.post(
    "/login",
    response_model=TokenResponse,
)
async def login(request: LoginRequest):

    try:
        token = await AuthService.login(
            email=request.email,
            password=request.password,
        )

        return TokenResponse(
            access_token=token,
        )

    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(error),
        )


@router.get("/me")
async def get_me(
    current_user: dict = Depends(get_current_user),
):
    return {
        "authenticated": True,
        "user": current_user,
    }