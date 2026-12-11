"""Optional Langfuse tracing.

If LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY (and LANGFUSE_HOST for self-hosting)
are set and the ``langfuse`` package is installed, each query becomes a trace with
nested ``retriever`` and ``generation`` observations (inputs, outputs, latency,
model). Otherwise every call is a cheap no-op, so the code path is identical.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

log = logging.getLogger(__name__)


class _NoopSpan:
    def update(self, **_: Any) -> None:
        return None


class Tracer:
    def __init__(self) -> None:
        self._client = None
        if os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"):
            try:
                from langfuse import get_client

                self._client = get_client()
                log.info("Langfuse tracing enabled")
            except ImportError:
                log.warning("LANGFUSE_* set but `langfuse` is not installed; tracing disabled")

    @property
    def enabled(self) -> bool:
        return self._client is not None

    @contextmanager
    def span(self, name: str, as_type: str = "span", **kwargs: Any) -> Iterator[Any]:
        if self._client is None:
            yield _NoopSpan()
            return
        with self._client.start_as_current_observation(name=name, as_type=as_type, **kwargs) as s:
            yield s

    def flush(self) -> None:
        if self._client is not None:
            self._client.flush()
