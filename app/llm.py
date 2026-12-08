"""Single reusable model-call module (kept separate from the UI)."""
import os
from time import perf_counter

from dotenv import load_dotenv
from openai import (
    APIError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
    RateLimitError,
)

load_dotenv()

DEFAULT_INSTRUCTIONS = (
    "You are a general business information assistant. "
    "Distinguish facts from assumptions and acknowledge uncertainty. "
    "Do not present unverified legal or tax requirements as facts."
)

MAX_QUESTION_CHARS = 8000
MAX_INSTRUCTION_CHARS = 4000


def generate(question, instructions=DEFAULT_INSTRUCTIONS, *, client=None):
    """Send one standalone request (no conversation history) and return text + metadata."""
    question = (question or "").strip()
    if not question:
        raise ValueError("Enter a question.")
    if len(question) > MAX_QUESTION_CHARS or len(instructions or "") > MAX_INSTRUCTION_CHARS:
        raise ValueError("Input exceeds the lab limit.")
    model = os.getenv("AI_DEFAULT_MODEL", "").strip()
    if not model:
        raise ValueError("Set AI_DEFAULT_MODEL in .env.")
    if client is None:
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("Configure authorized API credentials.")
        client = OpenAI(
            timeout=float(os.getenv("AI_REQUEST_TIMEOUT", "60")),
            max_retries=0,  # no automatic retries: avoid repeated billed requests
        )
    started = perf_counter()
    response = client.responses.create(
        model=model,
        instructions=instructions or DEFAULT_INSTRUCTIONS,
        input=question,
        max_output_tokens=int(os.getenv("AI_MAX_OUTPUT_TOKENS", "1200")),
        store=False,
    )
    elapsed = round(perf_counter() - started, 3)
    usage = getattr(response, "usage", None)
    return {
        "text": response.output_text or "",
        "status": getattr(response, "status", None),
        "model": getattr(response, "model", None) or model,
        "input_tokens": getattr(usage, "input_tokens", None),
        "output_tokens": getattr(usage, "output_tokens", None),
        "latency_seconds": elapsed,
    }


def safe_error_message(exc):
    """Map an exception to a user-safe message. Never include the raw payload or secrets."""
    if isinstance(exc, AuthenticationError):
        return "Authentication failed. Check authorized configuration."
    if isinstance(exc, RateLimitError):
        return "Rate or quota limit reached. Review budget and provider settings."
    if isinstance(exc, APITimeoutError):
        return "Request timed out. Review network and timeout before retrying."
    if isinstance(exc, ValueError):
        return "Invalid input or local configuration."
    if isinstance(exc, APIError):
        return "Provider request failed. Review sanitized diagnostics."
    return "Unexpected error. Review sanitized diagnostics."
