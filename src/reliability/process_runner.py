import subprocess
import time
import math

from src.reliability.retry import (
    InvestigationTimeout
)

from src.reliability.cancellation import (
    CancellationToken
)


class CancellableProcessRunner:

    def __init__(
        self,
        poll_interval=0.2,
        termination_grace=5.0
    ):

        if (
            not math.isfinite(poll_interval)
            or poll_interval <= 0
        ):
            raise ValueError("Invalid polling interval")

        if (
            not math.isfinite(termination_grace)
            or termination_grace <= 0
        ):
            raise ValueError("Invalid termination grace")

        self.poll_interval = poll_interval
        self.termination_grace = termination_grace

    def _terminate(self, process):

        if process.poll() is None:

            try:
                process.terminate()

            except ProcessLookupError:
                pass

        try:

            process.communicate(
                timeout=self.termination_grace
            )

        except subprocess.TimeoutExpired:

            print(
                "[Process] Forcefully terminating subprocess",
                flush=True
            )

            try:
                process.kill()

            except ProcessLookupError:
                pass

            process.communicate(
                timeout=self.termination_grace
            )

    def run(
        self,
        command,
        payload,
        timeout,
        cancellation_token=None,
        cwd=None,
        env=None
    ):

        token = (
            cancellation_token
            or CancellationToken()
        )

        token.raise_if_cancelled()

        if not math.isfinite(timeout) or timeout <= 0:

            raise InvestigationTimeout(
                "No execution budget remaining"
            )

        deadline = time.monotonic() + timeout

        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            cwd=cwd,
            env=env,
            start_new_session=True
        )

        first_communication = True

        try:

            while True:

                token.raise_if_cancelled()

                remaining = (
                    deadline - time.monotonic()
                )

                if remaining <= 0:

                    raise InvestigationTimeout(
                        "Agent workflow deadline exceeded"
                    )

                wait_time = min(
                    self.poll_interval,
                    remaining
                )

                try:

                    stdout, _ = process.communicate(
                        input=(
                            payload
                            if first_communication
                            else None
                        ),
                        timeout=wait_time
                    )

                    token.raise_if_cancelled()

                    if time.monotonic() >= deadline:

                        raise InvestigationTimeout(
                            "Agent workflow deadline exceeded"
                        )

                    return subprocess.CompletedProcess(
                        args=command,
                        returncode=process.returncode,
                        stdout=stdout
                    )

                except subprocess.TimeoutExpired:

                    first_communication = False

        except BaseException:

            self._terminate(process)

            raise