import os

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()


def _gemini(model: str, timeout: int = 30, **kwargs) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=model,
        timeout=timeout,
        max_retries=2,
        google_api_key=os.getenv("GEMINI_API_KEY"),
        **kwargs,
    )


def get_model(temperature: float | None = None) -> BaseChatModel:
    extra = {} if temperature is None else {"temperature": temperature}
    lite = _gemini("gemini-3.5-flash-lite", timeout=20, **extra)
    flash = _gemini("gemini-3.8-flash", thinking_level="low", **extra)
    hydrogen = _gemini("gemini-4-hydrogen", **extra)
    return lite.with_fallbacks([flash, hydrogen])
