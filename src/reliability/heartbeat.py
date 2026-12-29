"""Renew a single claim while evidence and workflow execution are in progress."""
from threading import Event, Thread

from src.persistence.investigation_store import LeaseError


class LeaseHeartbeat:
    def __init__(self, store, owner, token, lease_seconds):
        self.store = store
        self.owner = owner
        self.token = token
        self.lease_seconds = lease_seconds
        self.stop = Event()
        self.error = None
        self.renewals = 0
        self.thread = Thread(target=self._run, name="aegis-lease-heartbeat", daemon=True)

    def _run(self):
        while not self.stop.wait(self.lease_seconds / 3):
            try:
                self.store.renew_lease(*self.owner, self.lease_seconds)
                self.renewals += 1
            except Exception as error:
                # An uncertain owner must not publish even a cancellation outcome.
                self.error = error
                self.token.cancel()
                return

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.stop.set()
        self.thread.join()
        if self.error is not None:
            raise LeaseError("Heartbeat failed, abandoning claim") from self.error
