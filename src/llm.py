"""Optional LLM via Groq's OpenAI-compatible API. No key => offline extractive mode."""
import os
from dotenv import load_dotenv

load_dotenv()

def get_llm():
    key = os.getenv("GROQ_API_KEY")
    if not key:
        return None                      # tests/evals stay free, offline, deterministic
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model="openai/gpt-oss-20b",      # current free-tier workhorse
        api_key=key,
        base_url="https://api.groq.com/openai/v1",
        temperature=0,
        max_tokens=600,
        model_kwargs={"reasoning_effort": "low"},
    )