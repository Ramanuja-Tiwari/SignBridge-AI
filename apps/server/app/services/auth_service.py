from app.core.security import (
    create_access_token,
    hash_password,
    verify_password,
)
from app.models.user import User
from app.repositories.user_repository import UserRepository


class AuthService:

    @staticmethod
    async def register(
        name: str,
        email: str,
        password: str,
    ) -> str:

        existing_user = await UserRepository.get_by_email(
            email
        )

        if existing_user:
            raise ValueError("A user with this email already exists")

        user = User(
            name=name,
            email=email,
            password=hash_password(password),
        )

        await UserRepository.create(user)

        return create_access_token(
            {
                "sub": email,
                "role": user.role.value,
            }
        )

    @staticmethod
    async def login(
        email: str,
        password: str,
    ) -> str:

        user = await UserRepository.get_by_email(
            email
        )

        if not user:
            raise ValueError("Invalid email or password")

        if not verify_password(
            password,
            user["password"],
        ):
            raise ValueError("Invalid email or password")

        if not user.get("is_active", True):
            raise ValueError("User account is inactive")

        return create_access_token(
            {
                "sub": user["email"],
                "role": user.get("role", "CITIZEN"),
            }
        )