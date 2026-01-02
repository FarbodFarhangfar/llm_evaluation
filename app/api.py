from fastapi import APIRouter, BackgroundTasks
from fastapi.responses import StreamingResponse
from app.state import RedisState
from app.background import score_message
from pydantic import BaseModel

from .logging import logger

from .config import GENERAL_PROMPT

router = APIRouter()


class ChatRequest(BaseModel):
    message: str


@router.post("/chat/{session_id}")
async def chat(
    session_id: str, payload: ChatRequest, background_tasks: BackgroundTasks
):
    """API endpoint to handle chat messages and stream LLM responses"""
    logger.info("Received chat request for session:", session_id)
    message = payload.message
    state = RedisState(session_id)
    state.append("user", message)

    background_tasks.add_task(score_message, session_id, message, router.evaluator)

    async def stream():
        history = state.history()
        message = history[:-1]
        message.insert(
            -1,
            {
                "role": "user",
                "content": GENERAL_PROMPT + "\nUser query:\n" + history[-1]["content"],
            },
        )
        async for token in router.llm.stream(message):
            yield token
        state.append("assistant", "[streamed]")

    return StreamingResponse(stream(), media_type="text/plain")


@router.get("/score/{session_id}")
async def get_score(session_id: str):
    """api endpoint to get the current score and metadata for a session"""
    logger.info("Fetching score for session:", session_id)
    state = RedisState(session_id)
    result = state.get_metadata()

    if not result:
        return {"status": "There is no score available yet."}

    return result
