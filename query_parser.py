"""
query_parser.py
---------------
Converts ANY user query style into a clean structured intent object.

This replaces all hardcoded regex/keyword logic.
One small LLM call (~100 tokens) handles every possible query variation.

Examples of what it handles:
  "egg and tomato dinner"
  "make me a recipe for tonight, gluten free"
  "ik wil iets met kip en rijst"                  ← Dutch
  "something cheap and filling for 2 people"
  "I'm vegan, what can I make with what's on sale?"
  "spicy noodles no peanuts"
  "leftover chicken ideas"
  "quick 15 minute lunch"
  "budget meal under 5 euros"
"""

import json
import re
import time
from config import OPENAI_CLIENT

# ── Structured intent output ──────────────────────────────────────────────────

# What we want to extract from ANY user message
INTENT_SCHEMA = {
    "ingredients":    [],       # explicit ingredients mentioned  e.g. ["egg", "tomato"]
    "meal_type":      None,     # breakfast | lunch | dinner | snack | dessert | None
    "dietary":        [],       # gluten-free | vegan | vegetarian | dairy-free | nut-free | halal
    "cuisine":        None,     # italian | asian | dutch | mexican | etc. | None
    "max_budget":     None,     # float in euros | None
    "max_time_min":   None,     # int minutes | None
    "servings":       None,     # int | None
    "search_query":   "",       # cleaned 3-8 word search phrase for embedding (most important)
    "language":       "en",     # detected language of user input
}

# ── Parser ────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a meal planning query parser.
Your job: extract structured intent from any user message about food/recipes.

Always return ONLY valid JSON matching this exact schema (no markdown, no extra text):
{
  "ingredients":   ["string"],   // food items explicitly mentioned, empty if none
  "meal_type":     "dinner",     // breakfast|lunch|dinner|snack|dessert or null
  "dietary":       ["string"],   // from: gluten-free, vegan, vegetarian, dairy-free, nut-free, halal
  "cuisine":       "italian",    // cuisine style or null
  "max_budget":    5.00,         // max euros budget or null
  "max_time_min":  30,           // max prep time in minutes or null
  "servings":      2,            // number of people or null
  "search_query":  "egg tomato dinner",  // 3-8 words capturing food essence for semantic search
  "language":      "en"          // detected language: en, nl, de, fr, etc.
}

Rules for search_query:
- Strip all filler: "make me", "I want", "for tonight", "can you", "please", "something"
- Keep only food-relevant words: ingredients, meal type, cuisine, dietary needs
- Always in English even if user wrote in Dutch/other language
- If user said "gluten free" include it in search_query
- Examples:
    "make me a recipe for tonight, gluten free"  → "gluten free dinner"
    "egg and tomato dinner"                       → "egg tomato dinner"
    "ik wil iets met kip en rijst"                → "chicken rice dinner"
    "quick cheap pasta no meat"                   → "vegetarian pasta quick"
    "something for 2 people under 5 euros"        → "budget dinner two people"
    "spicy asian noodles"                         → "spicy asian noodles"
    "leftover chicken ideas"                      → "chicken dinner"
"""

INTENT_ROUTER_PROMPT = """You are an intent router for a meal-planning assistant.
Classify the user's message into exactly one of:
- "general": greetings, small talk, or questions about the service
- "recipe": a request for meal ideas, recipes, ingredients, diets, or cooking help

Return ONLY valid JSON: {"intent": "general"} or {"intent": "recipe"}.
"""

GENERAL_MEAL_PROMPT = """You are a helpful, meal-focused assistant.
Answer the user's message briefly and keep it related to food, meals, or cooking.
If the user is just greeting, explain what you can do and give 2 short example queries.
Do not ask more than one question in your reply.
"""

def parse_query(user_message: str) -> dict:
    """
    Parse any user query into structured intent.
    
    Cost:  ~50-80 tokens input + ~80 tokens output = ~$0.00003 per call
    Speed: ~300-500ms
    
    Returns a dict with all fields from INTENT_SCHEMA.
    Never raises — returns best-effort fallback on any error.
    """
    try:
        resp = OPENAI_CLIENT.chat.completions.create(
            model       = "gpt-4o-mini",
            messages    = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_message},
            ],
            temperature = 0,          # deterministic parsing
            max_tokens  = 200,        # schema is small, 200 is plenty
        )
        raw  = resp.choices[0].message.content.strip()
        raw  = re.sub(r"```json|```", "", raw).strip()
        intent = json.loads(raw)

        # Merge with defaults so all keys always exist
        result = dict(INTENT_SCHEMA)
        result.update(intent)
        return result

    except Exception as e:
        print(f"[parser] Parse failed ({e}), using fallback")
        # Fallback: use raw message as search query, no dietary/filters
        fallback = dict(INTENT_SCHEMA)
        fallback["search_query"] = user_message
        return fallback


def classify_intent(user_message: str) -> str:
    """
    Return "general" or "recipe". Falls back to "recipe" on any error.
    """
    try:
        resp = OPENAI_CLIENT.chat.completions.create(
            model       = "gpt-4o-mini",
            messages    = [
                {"role": "system", "content": INTENT_ROUTER_PROMPT},
                {"role": "user",   "content": user_message},
            ],
            temperature = 0,
            max_tokens  = 50,
        )
        raw = resp.choices[0].message.content.strip()
        raw = re.sub(r"```json|```", "", raw).strip()
        data = json.loads(raw)
        intent = data.get("intent", "").lower().strip()
        if intent in {"general", "recipe"}:
            return intent
        return "recipe"
    except Exception:
        return "recipe"


def answer_general(user_message: str) -> str:
    """
    Generate a short, meal-related response for general conversation.
    """
    resp = OPENAI_CLIENT.chat.completions.create(
        model       = "gpt-4o-mini",
        messages    = [
            {"role": "system", "content": GENERAL_MEAL_PROMPT},
            {"role": "user",   "content": user_message},
        ],
        temperature = 0.5,
        max_tokens  = 150,
    )
    return resp.choices[0].message.content.strip()


# ── CLI test ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    start_time = time.perf_counter()

    test_queries = [
        "egg and tomato dinner",
        "make me a recipe for tonight, gluten free",
        "ik wil iets met kip en rijst",
        "something cheap and filling for 2 people under 6 euros",
        "I'm vegan, what can I make with what's on sale?",
        "spicy noodles no peanuts",
        "quick 15 minute lunch",
        "leftover chicken ideas",
        "snelle maaltijd voor vanavond zonder gluten",
    ]

    print("=" * 60)
    for q in test_queries:
        intent = parse_query(q)
        print(f"\nQuery:        '{q}'")
        print(f"search_query: '{intent['search_query']}'")
        print(f"dietary:       {intent['dietary']}")
        print(f"meal_type:     {intent['meal_type']}")
        print(f"ingredients:   {intent['ingredients']}")
        print(f"max_budget:    {intent['max_budget']}")
        print(f"max_time_min:  {intent['max_time_min']}")
        print(f"language:      {intent['language']}")
    print("=" * 60)
    end_time = time.perf_counter()
    print(f"Total parsing time for {len(test_queries)} queries: {(end_time - start_time) * 1000:.0f}ms")
