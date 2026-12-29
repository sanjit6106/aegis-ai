import time


class InvestigationTimeout(TimeoutError):
    pass


class TransientExecutionError(RuntimeError):
    pass


class PermanentExecutionError(RuntimeError):
    pass


class RetryController:

    def __init__(
        self,
        config,
        clock=time.monotonic,
        sleeper=time.sleep
    ):

        self.config = config
        self.clock = clock
        self.sleeper = sleeper

    def execute(self, operation):

        deadline = (
            self.clock()
            + self.config.investigation_timeout
        )

        for attempt in range(
            1,
            self.config.max_attempts + 1
        ):

            remaining = deadline - self.clock()

            if remaining <= 0:

                raise InvestigationTimeout(
                    "Investigation deadline exceeded"
                )

            try:

                result = operation(
                    remaining,
                    attempt
                )

                if self.clock() >= deadline:

                    raise InvestigationTimeout(
                        "Investigation deadline exceeded"
                    )

                return result

            except TransientExecutionError:

                if attempt >= self.config.max_attempts:
                    raise

                delay = (
                    self.config.initial_retry_delay
                    * self.config.backoff_multiplier
                    ** (attempt - 1)
                )

                remaining = deadline - self.clock()

                if delay >= remaining:

                    raise InvestigationTimeout(
                        "Insufficient time for retry"
                    )

                print(
                    f"[Retry] Attempt {attempt} failed. "
                    f"Retrying in {delay:.1f}s",
                    flush=True
                )

                self.sleeper(delay)