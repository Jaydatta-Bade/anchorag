"""In-memory TTL+LRU response cache for the /query endpoint.

Deliberately process-local (no Redis): the demo deploys as a single
scale-to-zero instance, so a shared cache tier is engineering weight with
no payoff at this scale — the trade-off to revisit if this ever runs
multi-replica. No locking needed: it is only touched from the event loop.
"""

import time
from collections import OrderedDict
from typing import Any


class ResponseCache:
    def __init__(
        self,
        maxsize: int = 256,
        ttl_s: float = 900.0,
        time_fn=time.monotonic,
    ) -> None:
        self._maxsize = maxsize
        self._ttl_s = ttl_s
        self._now = time_fn
        self._entries: OrderedDict[Any, tuple[float, Any]] = OrderedDict()

    def get(self, key: Any) -> Any | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if self._now() >= expires_at:
            del self._entries[key]
            return None
        self._entries.move_to_end(key)
        return value

    def put(self, key: Any, value: Any) -> None:
        self._entries[key] = (self._now() + self._ttl_s, value)
        self._entries.move_to_end(key)
        while len(self._entries) > self._maxsize:
            self._entries.popitem(last=False)
