from threading import Event


class InvestigationCancelled(RuntimeError):
    pass


class CancellationToken:

    def __init__(self):

        self._event = Event()

    def cancel(self):

        self._event.set()

    @property
    def cancelled(self):

        return self._event.is_set()

    def raise_if_cancelled(self):

        if self.cancelled:

            raise InvestigationCancelled(
                "Investigation cancelled"
            )

    def wait(self, timeout=None):

        return self._event.wait(timeout)