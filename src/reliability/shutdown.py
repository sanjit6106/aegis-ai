import os
import math

from dataclasses import dataclass


@dataclass(frozen=True)
class ShutdownConfig:

    drain_timeout: float = 660.0

    cancellation_timeout: float = 15.0

    def __post_init__(self):

        for value in (
            self.drain_timeout,
            self.cancellation_timeout
        ):

            if not math.isfinite(value) or value <= 0:

                raise ValueError(
                    "Invalid shutdown timeout"
                )

    @classmethod
    def from_env(cls):

        return cls(
            drain_timeout=float(
                os.getenv(
                    "AEGIS_DRAIN_TIMEOUT",
                    "660"
                )
            ),
            cancellation_timeout=float(
                os.getenv(
                    "AEGIS_CANCELLATION_TIMEOUT",
                    "15"
                )
            )
        )


class ShutdownController:

    def __init__(self, config=None):

        self.config = (
            config or ShutdownConfig.from_env()
        )

    def shutdown(self, worker, run_status):

        if worker is None:

            return {
                "shutdown_successful": True,
                "shutdown_mode": "not_required",
                "recovery_required": False,
                "interrupted": False
            }

        drain = run_status == "completed"

        mode = "drain" if drain else "cancel"

        interrupted = False

        timeout = (
            self.config.drain_timeout
            if drain
            else self.config.cancellation_timeout
        )

        try:

            stopped = worker.shutdown(
                drain=drain,
                timeout=timeout
            )

        except KeyboardInterrupt:

            interrupted = True
            stopped = False

        if not stopped:

            mode = "forced_cancellation"

            print(
                "[Shutdown] Requesting cancellation",
                flush=True
            )

            try:

                stopped = worker.shutdown(
                    drain=False,
                    timeout=self.config.cancellation_timeout
                )

            except KeyboardInterrupt:

                interrupted = True
                stopped = False

        return {
            "shutdown_successful": stopped,
            "shutdown_mode": mode,
            "recovery_required": not stopped,
            "interrupted": interrupted
        }