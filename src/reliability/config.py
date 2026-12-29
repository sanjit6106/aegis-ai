import os

from dataclasses import dataclass


@dataclass(frozen=True)
class ReliabilityConfig:

    request_timeout: float = 90.0

    investigation_timeout: float = 600.0

    max_attempts: int = 2

    initial_retry_delay: float = 2.0

    backoff_multiplier: float = 2.0

    def __post_init__(self):

        if self.request_timeout <= 0:
            raise ValueError("Invalid request timeout")

        if self.investigation_timeout <= 0:
            raise ValueError("Invalid investigation timeout")

        if self.max_attempts < 1:
            raise ValueError("Invalid maximum attempts")

        if self.initial_retry_delay < 0:
            raise ValueError("Invalid retry delay")

        if self.backoff_multiplier < 1:
            raise ValueError("Invalid backoff multiplier")

    @classmethod
    def from_env(cls):

        return cls(
            request_timeout=float(
                os.getenv(
                    "AEGIS_REQUEST_TIMEOUT",
                    "90"
                )
            ),
            investigation_timeout=float(
                os.getenv(
                    "AEGIS_INVESTIGATION_TIMEOUT",
                    "600"
                )
            ),
            max_attempts=int(
                os.getenv(
                    "AEGIS_MAX_ATTEMPTS",
                    "2"
                )
            ),
            initial_retry_delay=float(
                os.getenv(
                    "AEGIS_RETRY_DELAY",
                    "2"
                )
            ),
            backoff_multiplier=float(
                os.getenv(
                    "AEGIS_BACKOFF_MULTIPLIER",
                    "2"
                )
            )
        )