"""
main.py
-------
FastAPI meal planner API.

Endpoints:
  POST /chat              → parse query → search → generate recipe
  POST /admin/rebuild     → manually trigger index rebuild
  GET  /health            → health check
  GET  /docs              → auto Swagger UI (FastAPI built-in)
  GET  /redoc             → auto ReDoc UI (FastAPI built-in)

Run:
  uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import re
import json
import time
import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Optional
from config import openai, prompt, langfuse, LANGFUSE_PUBLIC_KEY
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastapi import FastAPI, HTTPException, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel, Field
from query_parser import parse_query, classify_intent, answer_general
from embeddings_store import build_index, search_products


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


# ── Pydantic Schemas ──────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="User's meal request in any language",
        examples=["make me a gluten free dinner for tonight",
                  "egg and tomato dinner",
                  "ik wil iets met kip en rijst"],
    )
    top_k: int = Field(
        default=15,
        ge=5,
        le=30,
        description="Number of products to retrieve before generating recipe",
    )


class Ingredient(BaseModel):
    product_id:     str
    product_name:   str
    quantity:       str
    price:          float
    original_price: Optional[float]
    discount_pct:   Optional[float]


class Recipe(BaseModel):
    recipe_name:        str
    description:        str
    ingredients:        list[Ingredient]
    steps:              list[str]
    total_cost:         float
    total_savings:      float
    prep_time_minutes:  int


class ParsedIntent(BaseModel):
    search_query:   str
    dietary:        list[str]
    meal_type:      Optional[str]
    ingredients:    list[str]
    cuisine:        Optional[str]
    max_budget:     Optional[float]
    max_time_min:   Optional[int]
    servings:       Optional[int]
    language:       str


class TimingMs(BaseModel):
    query_parsing:   int
    semantic_search: int
    llm_generation:  int
    total:           int


class ChatData(BaseModel):
    message: Optional[str] = None
    recipe: Optional[Recipe] = None


class ChatMeta(BaseModel):
    parsed_intent:     dict
    products_searched: Optional[int] = None
    products_found:    Optional[int] = None
    timing_ms:         Optional[TimingMs] = None


class ChatResponse(BaseModel):
    type: str
    data: ChatData
    meta: ChatMeta


class RebuildResponse(BaseModel):
    status:  str
    message: str


class HealthResponse(BaseModel):
    status:  str


class ChatHistoryItem(BaseModel):
    id: int
    ts: float
    request: dict
    response: ChatResponse


# ── Lifespan (startup + shutdown) ─────────────────────────────────────────────

scheduler = AsyncIOScheduler()

async def rebuild_index_job():
    """Daily index rebuild — runs at 00:05 every day."""
    log.info("[scheduler] Starting daily index rebuild …")
    try:
        await asyncio.to_thread(build_index)   # run blocking I/O in thread pool
        log.info("[scheduler] Index rebuild complete.")
    except Exception as e:
        log.error(f"[scheduler] Rebuild failed: {e}")

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs on startup:
      - Build index if it doesn't exist yet
      - Start daily rebuild scheduler

    Runs on shutdown:
      - Stop scheduler cleanly
    """
    # Startup
    chroma_dir = "./chroma_index"
    if not os.path.exists(chroma_dir) or not os.listdir(chroma_dir):
        log.info("[startup] No index found — building now (this may take ~30s) …")
        await asyncio.to_thread(build_index)
        log.info("[startup] Index ready.")
    else:
        log.info("[startup] Existing index found — skipping rebuild.")

    scheduler.add_job(rebuild_index_job, "cron", hour=0, minute=5)
    scheduler.start()
    log.info("[startup] Daily scheduler started (rebuilds at 00:05).")

    yield  # app is running

    # Shutdown
    langfuse.flush()
    scheduler.shutdown()
    log.info("[shutdown] Scheduler stopped.")


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title       = "Discount Meal Planner API",
    description = (
        "Generate recipes based on discounted supermarket products. "
        "Supports any query style in any language. "
        "Uses OpenAI embeddings + ChromaDB for fast semantic product search."
    ),
    version     = "1.0.0",
    lifespan    = lifespan,
)


# ── In-process chat history ───────────────────────────────────────────────────
CHAT_HISTORY: list[dict] = []
CHAT_HISTORY_MAX = 1000
_CHAT_HISTORY_ID = 0


def record_history(request: ChatRequest, response: dict) -> None:
    global _CHAT_HISTORY_ID
    _CHAT_HISTORY_ID += 1
    CHAT_HISTORY.append(
        {
            "id": _CHAT_HISTORY_ID,
            "ts": time.time(),
            "request": {"message": request.message, "top_k": request.top_k},
            "response": response,
        }
    )
    if len(CHAT_HISTORY) > CHAT_HISTORY_MAX:
        del CHAT_HISTORY[:-CHAT_HISTORY_MAX]


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Helper ────────────────────────────────────────────────────────────────────

def build_constraint_block(intent: dict) -> str:
    """Format parsed intent as constraint notes for the LLM prompt."""
    constraints = []
    if intent.get("dietary"):
        constraints.append(f"Dietary (STRICT, already pre-filtered): {', '.join(intent['dietary'])}")
    if intent.get("meal_type"):
        constraints.append(f"Meal type: {intent['meal_type']}")
    if intent.get("max_budget"):
        constraints.append(f"Max total budget: €{intent['max_budget']}")
    if intent.get("max_time_min"):
        constraints.append(f"Max prep time: {intent['max_time_min']} minutes")
    if intent.get("servings"):
        constraints.append(f"Servings: {intent['servings']} people")
    if intent.get("cuisine"):
        constraints.append(f"Cuisine style: {intent['cuisine']}")
    return "\n".join(constraints) if constraints else "No special constraints."


def format_product_lines(products: list[dict]) -> str:
    """Format product list as compact text for the LLM prompt."""
    lines = []
    for i, p in enumerate(products, 1):
        line = f'{i}. "{p["name"]}" | NOW €{p["price"]}'
        if p.get("original_price"):
            line += f' (was €{p["original_price"]}, -{p["discount_pct"]}% off)'
        line += f' [id:{p["id"]}]'
        lines.append(line)
    return "\n".join(lines)


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/")
async def root():
    return FileResponse("index.html", media_type="text/html")


@app.post(
    "/chat",
    response_model=ChatResponse,
    summary="Generate a recipe from discounted products",
    responses={
        200: {"description": "Recipe generated successfully or guidance returned"},
        404: {"description": "No matching products found", "model": ChatResponse},
        503: {"description": "Vector index not ready"},
        500: {"description": "LLM or internal error"},
    },
)
async def chat(req: ChatRequest):
    """
    Main endpoint — converts any user message into a recipe using today's discounted products.

    **Pipeline:**
    1. `parse_query` → extract structured intent (dietary, meal type, budget, etc.)
    2. `search_products` → semantic search over discounted products via ChromaDB
    3. `GPT-4o-mini` → generate recipe from top matched products

    **Supports any language** — Dutch, English, German, etc.
    """
    t0 = time.perf_counter()

    # Step 0: intent routing (general vs recipe)
    try:
        route = await asyncio.to_thread(classify_intent, req.message)
    except Exception:
        route = "recipe"

    if route == "general":
        try:
            reply = await asyncio.to_thread(answer_general, req.message)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"General response failed: {e}")

        resp = {
            "type": "general",
            "data": {
                "message": reply,
                "recipe": None,
            },
            "meta": {
                "parsed_intent": {
                    "search_query": "",
                    "dietary": [],
                    "meal_type": None,
                    "ingredients": [],
                    "cuisine": None,
                    "max_budget": None,
                    "max_time_min": None,
                    "servings": None,
                    "language": "en",
                },
                "products_found": 0,
                "products_searched": 0,
                "timing_ms": None,
            },
        }
        record_history(req, resp)
        return JSONResponse(status_code=200, content=resp)

    # Step 1: parse intent
    try:
        intent = await asyncio.to_thread(parse_query, req.message)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query parsing failed: {e}")

    t1 = time.perf_counter()
    log.info(
        f"[chat] Intent parsed in {(t1-t0)*1000:.0f}ms | "
        f"query='{intent['search_query']}' dietary={intent['dietary']} "
        f"meal={intent['meal_type']} budget={intent['max_budget']}"
    )

    # Step 2: semantic search
    try:
        matched_products = await asyncio.to_thread(search_products, intent, req.top_k)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {e}")

    t2 = time.perf_counter()
    log.info(f"[chat] Search: {(t2-t1)*1000:.0f}ms → {len(matched_products)} products")

    if not matched_products:
        resp = {
            "type": "no_results",
            "data": {
                "message": "No matching discounted products found for your request.",
                "recipe": None,
            },
            "meta": {
                "parsed_intent": intent,
                "products_found": 0,
                "products_searched": 0,
                "timing_ms": None,
            },
        }
        record_history(req, resp)
        return JSONResponse(status_code=404, content=resp)


    compiled_prompt = prompt.compile(
        user_message=req.message,
        constraints_block=build_constraint_block(intent),
        product_lines=format_product_lines(matched_products),
    )

    try:
        llm_resp = await asyncio.to_thread(
            lambda: openai.chat.completions.create(
                model       = "gpt-4o-mini",
                messages    = [{"role": "user", "content": compiled_prompt}],
                name        = "recipe-generation",
                langfuse_prompt = prompt,
                langfuse_public_key = LANGFUSE_PUBLIC_KEY,
                temperature = 0.7,
                max_tokens  = 800,
            )
        )
        raw    = llm_resp.choices[0].message.content
        raw    = re.sub(r"```json|```", "", raw).strip()
        recipe = json.loads(raw)
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=500, detail=f"LLM returned invalid JSON: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM call failed: {e}")

    t3 = time.perf_counter()
    log.info(f"[chat] LLM: {(t3-t2)*1000:.0f}ms | Total: {(t3-t0)*1000:.0f}ms")

    resp = {
        "type": "recipe",
        "data": {
            "message": None,
            "recipe": recipe,
        },
        "meta": {
            "parsed_intent": intent,
            "products_searched": len(matched_products),
            "products_found": None,
            "timing_ms": {
                "query_parsing":   round((t1 - t0) * 1000),
                "semantic_search": round((t2 - t1) * 1000),
                "llm_generation":  round((t3 - t2) * 1000),
                "total":           round((t3 - t0) * 1000),
            },
        },
    }
    record_history(req, resp)
    return resp


@app.post(
    "/admin/rebuild",
    response_model=RebuildResponse,
    summary="Manually trigger product index rebuild",
    tags=["Admin"],
)
async def admin_rebuild(background_tasks: BackgroundTasks):
    """
    Triggers a fresh fetch from the supermarket API and rebuilds the ChromaDB index.
    Runs in the background so the endpoint returns immediately.
    Use this if new discounts go live mid-day.
    """
    async def _rebuild():
        log.info("[admin] Manual rebuild triggered")
        await asyncio.to_thread(build_index)
        log.info("[admin] Manual rebuild complete")

    background_tasks.add_task(_rebuild)
    return {"status": "accepted", "message": "Index rebuild started in background"}


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    tags=["System"],
)
async def health():
    """Returns 200 OK if the API is running."""
    return {"status": "ok"}


@app.get(
    "/chat/history",
    response_model=list[ChatHistoryItem],
    summary="Get in-process chat history (most recent first)",
    tags=["Chat"],
)
async def chat_history(
    limit: int = Query(50, ge=1, le=500, description="Max number of items to return"),
):
    items = CHAT_HISTORY[-limit:]
    return list(reversed(items))
