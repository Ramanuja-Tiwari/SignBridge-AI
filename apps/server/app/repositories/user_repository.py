from app.core.database import mongodb
from app.models.user import User


class UserRepository:

    @staticmethod
    async def get_by_email(email: str):

        return await mongodb.database.users.find_one(
            {
                "email": email
            }
        )

    @staticmethod
    async def create(user: User):
        user_data = user.model_dump(mode="json")

        result = await mongodb.database.users.insert_one(
            user_data
        )

        return result.inserted_id