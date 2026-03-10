"""
Central configuration for environment loading and OpenAI client setup.
"""

import os
from dotenv import load_dotenv
from langfuse.openai import openai
from langfuse import Langfuse
 



load_dotenv(dotenv_path=".env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
if OPENAI_API_KEY:
    openai.api_key = OPENAI_API_KEY

OPENAI_CLIENT = openai.OpenAI(api_key=OPENAI_API_KEY)


LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY", "")
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_BASE_URL = (
    os.getenv("LANGFUSE_BASE_URL")
    or os.getenv("LANGFUSE_HOST")
    or "https://cloud.langfuse.com"
)


# Initialize Langfuse client
langfuse = Langfuse(
    public_key=LANGFUSE_PUBLIC_KEY or None,
    secret_key=LANGFUSE_SECRET_KEY or None,
    base_url=LANGFUSE_BASE_URL,
)




# Get production prompt
prompt = langfuse.get_prompt("meal_recipe_generator", label="latest")
