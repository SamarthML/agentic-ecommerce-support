"""Create the Groq client with our timeout and retry limits.

The groq SDK already retries timeouts, connection errors, 408, 409, 429 and 5xx,
waiting about 0.5s and then 1s, or as long as the retry-after header asks (up to
60s). We only set the limits, instead of writing a second retry loop.
"""

import httpx
from groq import Groq

from app.config import Settings

TIMEOUT_SECONDS: float = 10.0  # per attempt, not in total
MAX_RETRIES: int = 2           # so at most 3 attempts per call


def make_groq_client(settings: Settings, http_client: httpx.Client) -> Groq:
    """Return a Groq client.

    http_client has no default, so nobody forgets the shared counter: real calls
    must pass CallBudget().http_client().
    """
    return Groq(
        api_key=settings.groq_api_key.get_secret_value(),
        timeout=TIMEOUT_SECONDS,
        max_retries=MAX_RETRIES,
        http_client=http_client,
    )
