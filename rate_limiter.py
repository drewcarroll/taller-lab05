"""Per-client sliding-window rate limiting to protect the API and cap cost.

Each client gets its own list of request timestamps for the minute and hour
windows; expired entries are dropped on every check. Token usage is tracked
separately as (timestamp, count) pairs within the minute window.
"""

import time
from collections import defaultdict

from fastapi import HTTPException

MINUTE = 60
HOUR = 3600


class RateLimitConfig:
    """Limits applied per client_id."""

    def __init__(self, requests_per_minute: int = 20,
                 requests_per_hour: int = 200,
                 tokens_per_minute: int = 100_000):
        self.requests_per_minute = requests_per_minute
        self.requests_per_hour = requests_per_hour
        self.tokens_per_minute = tokens_per_minute


class InMemoryRateLimiter:
    """Sliding-window limiter keyed by client_id, held in process memory."""

    def __init__(self, config: RateLimitConfig | None = None):
        self.config = config or RateLimitConfig()
        self._minute_requests: dict[str, list[float]] = defaultdict(list)
        self._hour_requests: dict[str, list[float]] = defaultdict(list)
        self._minute_tokens: dict[str, list[tuple[float, int]]] = defaultdict(list)

    @staticmethod
    def _prune(timestamps: list[float], now: float, window: float) -> list[float]:
        """Drop timestamps older than `window` seconds."""
        return [t for t in timestamps if now - t < window]

    def check_rate_limit(self, client_id: str) -> None:
        """Allow or reject one request for `client_id`.

        Cleans expired entries, raises HTTP 429 if either window is full, and
        otherwise records the current timestamp.
        """
        now = time.time()

        minute = self._prune(self._minute_requests[client_id], now, MINUTE)
        hour = self._prune(self._hour_requests[client_id], now, HOUR)

        if len(minute) >= self.config.requests_per_minute:
            raise HTTPException(status_code=429, detail={
                "error": "rate_limit",
                "message": f"Rate limit exceeded: {self.config.requests_per_minute} "
                           "requests per minute.",
            })
        if len(hour) >= self.config.requests_per_hour:
            raise HTTPException(status_code=429, detail={
                "error": "rate_limit",
                "message": f"Rate limit exceeded: {self.config.requests_per_hour} "
                           "requests per hour.",
            })

        minute.append(now)
        hour.append(now)
        self._minute_requests[client_id] = minute
        self._hour_requests[client_id] = hour

    def record_tokens(self, client_id: str, token_count: int) -> None:
        """Record `token_count` tokens consumed by `client_id` right now."""
        now = time.time()
        pairs = [(t, c) for t, c in self._minute_tokens[client_id] if now - t < MINUTE]
        pairs.append((now, token_count))
        self._minute_tokens[client_id] = pairs

    def get_token_usage(self, client_id: str) -> int:
        """Total tokens used by `client_id` in the last minute."""
        now = time.time()
        pairs = [(t, c) for t, c in self._minute_tokens[client_id] if now - t < MINUTE]
        self._minute_tokens[client_id] = pairs
        return sum(c for _, c in pairs)


# Process-wide limiter shared by the API.
rate_limiter = InMemoryRateLimiter()


if __name__ == "__main__":
    from fastapi import HTTPException as _HE

    limiter = InMemoryRateLimiter(RateLimitConfig(requests_per_minute=3))

    # Fourth request in the same minute should be rejected.
    for i in range(1, 5):
        try:
            limiter.check_rate_limit("test")
            print(f"request {i}: allowed")
        except _HE as exc:
            print(f"request {i}: 429 -> {exc.detail['message']}")

    # Token accounting accumulates within the minute window.
    limiter.record_tokens("test", 500)
    limiter.record_tokens("test", 500)
    print("token usage for 'test':", limiter.get_token_usage("test"))

    # A simulated old timestamp falls outside the window and is pruned.
    limiter._minute_requests["old"] = [time.time() - 120]
    limiter.check_rate_limit("old")
    print("client 'old' allowed after expired window:", limiter._minute_requests["old"] != [])
