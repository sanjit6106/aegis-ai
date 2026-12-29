import json
import os
import subprocess
import sys

from pathlib import Path

from src.reliability.config import (
    ReliabilityConfig
)

from src.reliability.retry import (
    RetryController,
    InvestigationTimeout,
    TransientExecutionError,
    PermanentExecutionError
)


ROOT = Path(__file__).resolve().parents[2]


class ReliableWorkflowExecutor:

    def __init__(self, reliability_config=None):

        self.reliability_config = (
            reliability_config
            or ReliabilityConfig.from_env()
        )

        self.retry_controller = RetryController(
            self.reliability_config
        )

    def invoke(self, state, config=None):

        payload = json.dumps({
            "state": state,
            "config": config or {
                "recursion_limit": 25
            }
        }, allow_nan=False)

        def execute(remaining, attempt):

            print(
                f"[Executor] Workflow attempt {attempt} | "
                f"Remaining budget: {remaining:.1f}s",
                flush=True
            )

            environment = os.environ.copy()

            environment["PYTHONUNBUFFERED"] = "1"

            environment["AEGIS_REQUEST_TIMEOUT"] = str(
                self.reliability_config.request_timeout
            )

            try:

                process = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "src.reliability.agent_process"
                    ],
                    input=payload,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=None,
                    cwd=ROOT,
                    env=environment,
                    timeout=remaining,
                    check=False
                )

            except subprocess.TimeoutExpired as error:

                raise InvestigationTimeout(
                    "Agent workflow exceeded "
                    "its execution deadline"
                ) from error

            if process.returncode != 0:

                raise PermanentExecutionError(
                    f"Agent subprocess exited with "
                    f"code {process.returncode}"
                )

            try:

                response = json.loads(
                    process.stdout
                )

            except json.JSONDecodeError as error:

                raise PermanentExecutionError(
                    "Invalid agent subprocess response"
                ) from error

            if response.get("success"):

                result = response["result"]

                result["human_approval_required"] = True

                result[
                    "automatic_remediation_allowed"
                ] = False

                result["deployment_approved"] = False

                return result

            message = (
                f"{response.get('error_type')}: "
                f"{response.get('error')}"
            )

            if response.get("retryable"):

                raise TransientExecutionError(
                    message
                )

            raise PermanentExecutionError(
                message
            )

        return self.retry_controller.execute(
            execute
        )