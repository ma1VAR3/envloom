"""The single-writer lease of a session (``docs/17`` §6 E-06, ``docs/01`` §6).

A session object takes the lease in the catalog when it opens and renews it from a background
heartbeat thread every ``ttl / 3`` seconds. A second writer (another process, or another session
object in the same process) fails with :class:`~envloom.errors.SessionLeaseError` until the lease
is released (``close``) or expires (the owner died). If a heartbeat finds the lease taken over, the
session is fenced: every later mutating call raises instead of writing to the log.
"""

import logging
import os
import threading
import uuid
from datetime import datetime

from envloom.catalog.base import SessionCatalog
from envloom.errors import SessionLeaseError

__all__ = ["LeaseKeeper", "default_holder"]

_log = logging.getLogger(__name__)


def default_holder() -> str:
    """A lease holder ID unique to this session object: ``pid-<pid>-<random>``."""
    return f"pid-{os.getpid()}-{uuid.uuid4().hex[:12]}"


class LeaseKeeper:
    """Holds and heartbeats one session lease.

    Args:
        catalog: Catalog with session support.
        session_id: The session.
        holder: Holder ID written to the catalog.
        ttl_s: Lease lifetime; renewed every ``ttl_s / 3``.

    Raises:
        SessionLeaseError: From the constructor, if another holder has the lease.
    """

    def __init__(self, catalog: SessionCatalog, session_id: str, holder: str, ttl_s: float) -> None:
        self._catalog = catalog
        self.session_id = session_id
        self.holder = holder
        self.ttl_s = ttl_s
        self.expires_at: datetime = catalog.acquire_session_lease(session_id, holder, ttl_s)
        self._lost: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name=f"envloom-lease-{session_id}", daemon=True
        )
        self._thread.start()

    @property
    def lost(self) -> str | None:
        """Why the lease was lost, or ``None`` while it is held."""
        return self._lost

    def check(self) -> None:
        """Raise if the lease was lost.

        Raises:
            SessionLeaseError: If a heartbeat found another holder.
        """
        if self._lost is not None:
            raise SessionLeaseError(self._lost)

    def _run(self) -> None:
        interval = max(self.ttl_s / 3.0, 0.05)
        while not self._stop.wait(interval):
            try:
                self.expires_at = self._catalog.renew_session_lease(
                    self.session_id, self.holder, self.ttl_s
                )
            except SessionLeaseError as exc:
                self._lost = str(exc)
                _log.error("session %s: %s", self.session_id, exc)
                return
            except Exception:  # a transient database error must not kill the heartbeat
                _log.exception("session %s: lease heartbeat failed", self.session_id)

    def stop(self, *, release: bool = True) -> None:
        """Stop the heartbeat and (by default) release the lease (idempotent)."""
        self._stop.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join()
        if release and self._lost is None:
            self._catalog.release_session_lease(self.session_id, self.holder)
