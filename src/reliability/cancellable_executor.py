import json
import os
import sys

from pathlib import Path

from src.reliability.config import (
    ReliabilityConfig
)

from src.reliability.retry import (
    RetryController,
    TransientExecutionError,
    PermanentExecutionError
)

from src.reliability.cancellation import (
    CancellationToken
)

from src.reliability.process_runner import (
    CancellableProcessRunner
)


ROOT = Path(__file__).resolve().parents[2]


class CancellableWorkflowExecutor:

    def __init__(
        self,
        reliability_config=None,
        process_runner=None
    ):

        self.reliability_config = (
            reliability_config
            or ReliabilityConfig.from_env()
        )

        self.process_runner = (
            process_runner
            or CancellableProcessRunner()
        )

    def invoke(
        self,
        state,
        config=None,
        cancellation_token=None
    ):

        token = (
            cancellation_token
            or CancellationToken()
        )

        token.raise_if_cancelled()

        payload = json.dumps(
            {
                "state": state,
                "config": config or {
                    "recursion_limit": 25
                }
            },
            allow_nan=False
        )

        def interruptible_sleep(delay):

            token.wait(delay)

            token.raise_if_cancelled()

        retry_controller = RetryController(
            self.reliability_config,
            sleeper=interruptible_sleep
        )

        def execute(remaining, attempt):

            token.raise_if_cancelled()

            print(
                f"[Executor] Attempt {attempt} | "
                f"Remaining budget: {remaining:.1f}s",
                flush=True
            )

            environment = os.environ.copy()
            # The model process has no role in database access or Kafka delivery.
            for key in ("AEGIS_DATABASE_URL", "AEGIS_PG_PASSWORD_FILE", "PGPASSWORD", "AEGIS_KAFKA_BOOTSTRAP_SERVERS"):
                environment.pop(key, None)

            environment["PYTHONUNBUFFERED"] = "1"

            environment["AEGIS_REQUEST_TIMEOUT"] = str(
                self.reliability_config.request_timeout
            )

            process = self.process_runner.run(
                command=[
                    sys.executable,
                    "-m",
                    "src.reliability.agent_process"
                ],
                payload=payload,
                timeout=remaining,
                cancellation_token=token,
                cwd=ROOT,
                env=environment
            )

            token.raise_if_cancelled()

            if process.returncode != 0:

                raise PermanentExecutionError(
                    f"Agent process exited with code "
                    f"{process.returncode}"
                )

            try:

                response = json.loads(
                    process.stdout
                )

            except json.JSONDecodeError as error:

                raise PermanentExecutionError(
                    "Invalid agent process response"
                ) from error

            if not isinstance(response, dict):

                raise PermanentExecutionError(
                    "Invalid response structure"
                )

            if response.get("success") is True:

                result = response.get("result")

                if not isinstance(result, dict):

                    raise PermanentExecutionError(
                        "Invalid workflow result"
                    )

                result[
                    "human_approval_required"
                ] = True

                result[
                    "automatic_remediation_allowed"
                ] = False

                result[
                    "deployment_approved"
                ] = False

                token.raise_if_cancelled()

                result["workflow_attempts"] = attempt
                result["early_prediction_enabled"] = False
                return result

            message = (
                f"{response.get('error_type')}: "
                f"{response.get('error')}"
            )

            if response.get("retryable") is True:

                raise TransientExecutionError(
                    message
                )

            raise PermanentExecutionError(
                message
            )

        return retry_controller.execute(
            execute
        )