import os

import httpx

from langchain_ollama import ChatOllama

from src.reliability.config import (
    ReliabilityConfig
)


def get_llm():

    config = ReliabilityConfig.from_env()

    return ChatOllama(
        model=os.getenv(
            "AEGIS_LLM_MODEL",
            "qwen2.5:3b"
        ),
        base_url=os.getenv(
            "OLLAMA_BASE_URL",
            "http://localhost:11434"
        ),
        temperature=0.1,
        num_ctx=8192,
        num_predict=1024,
        client_kwargs={
            "timeout": httpx.Timeout(
                config.request_timeout,
                connect=10.0
            )
        }
    )