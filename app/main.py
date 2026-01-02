import asyncio
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi import FastAPI

from contextlib import asynccontextmanager

from app.api import router
from app.llm.openai_llm import OpenAILLM

from app.embeddings.openai_embeddings import OpenAIEmbedding
from app.evaluation.engine import EvaluationEngine
from app.embeddings.factory import get_embedding_provider

from pydantic import BaseModel

from .config import GREETING_PROMPT
from .logging import logger
import os
import time

# initialize LLM and Evaluator
llm = OpenAILLM(os.getenv("OPENAI_API_KEY"))

embedder = get_embedding_provider()

evaluator = EvaluationEngine(embedder)


# startup and shutdown events
@asynccontextmanager
async def lifespan(app: FastAPI):
    await evaluator.prepare()
    yield


app = FastAPI(lifespan=lifespan)

# attach llm and evaluator to router
router.llm = llm
router.evaluator = evaluator

templates = Jinja2Templates(directory="app/templates")

app.include_router(router)


# Middleware for logging requests
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    logger.info(f"{request.method} {request.url.path} completed in {process_time:.3f}s")
    return response


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """handle the root path and render the index.html template with a greeting message"""
    open_ai_prompt = [
        {
            "role": "system",
            "content": GREETING_PROMPT,
        }
    ]
    greeting_message = await router.llm.generate(open_ai_prompt)

    return templates.TemplateResponse(
        "index.html", {"request": request, "greeting": greeting_message}
    )
