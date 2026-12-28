"""A small web service that keeps memories for signed-in users.

pip install memorbit fastapi uvicorn
uvicorn --app-dir examples web_api:app

curl -H "Authorization: Bearer token-of-sam" -X POST "localhost:8000/memories?text=Likes+tea"
curl -H "Authorization: Bearer token-of-sam" "localhost:8000/memories?query=tea"
"""

from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException

from memorbit import AsyncMemory, SQLiteStore

TOKENS = {"token-of-sam": "sam", "token-of-ann": "ann"}  # Use real authentication instead.
app = FastAPI()
memory = AsyncMemory(SQLiteStore("memories.db"))


def signed_in_user(authorization: Annotated[str, Header()] = "") -> str:
    user = TOKENS.get(authorization.removeprefix("Bearer "))
    if user is None:
        raise HTTPException(401)
    return user


# The user comes from the token. A user_id in the request would let anyone read anyone.
User = Annotated[str, Depends(signed_in_user)]


@app.post("/memories")
async def add(text: str, user: User) -> dict[str, str]:
    record = await memory.add(text, user_id=user)
    return {"id": record.id}


@app.get("/memories")
async def search(query: str, user: User) -> list[dict[str, str]]:
    found = await memory.search(query, user_id=user)
    return [{"id": r.record.id, "text": r.record.text} for r in found]


@app.delete("/memories/{id}")
async def forget(id: str, user: User) -> None:
    if not await memory.forget(id, user_id=user):
        raise HTTPException(404)
