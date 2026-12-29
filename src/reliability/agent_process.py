import contextlib
import json
import sys
import traceback

import httpx

from ollama import ResponseError


def is_transient(error):

    if isinstance(
        error,
        (
            httpx.TimeoutException,
            httpx.NetworkError,
            ConnectionError
        )
    ):
        return True

    if isinstance(error, ResponseError):

        return getattr(
            error,
            "status_code",
            None
        ) in {
            408,
            429,
            500,
            502,
            503,
            504
        }

    if isinstance(error, httpx.HTTPStatusError):

        return error.response.status_code in {
            408,
            429,
            500,
            502,
            503,
            504
        }

    return False


def main():

    try:

        payload = json.load(sys.stdin)

        with contextlib.redirect_stdout(sys.stderr):

            from src.agents.workflow import (
                build_workflow
            )

            workflow = build_workflow()

            result = workflow.invoke(
                payload["state"],
                config=payload.get(
                    "config",
                    {"recursion_limit": 25}
                )
            )

        response = {
            "success": True,
            "result": result
        }

    except Exception as error:

        traceback.print_exc(
            file=sys.stderr
        )

        response = {
            "success": False,
            "error_type": type(error).__name__,
            "error": str(error),
            "retryable": is_transient(error)
        }

    sys.stdout.write(
        json.dumps(
            response,
            allow_nan=False
        )
    )

    sys.stdout.flush()


if __name__ == "__main__":

    main()