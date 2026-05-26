"""
LLM Helper — Centralized Cerebras LLM Factory
===============================================
This module provides a single function to create a LangChain ChatOpenAI
instance configured for the Cerebras API with the gpt-oss-120b model.

Why Cerebras?
  Cerebras provides blazing-fast inference for large language models.
  Their API is OpenAI-compatible, so we reuse LangChain's ChatOpenAI class
  and just point it at the Cerebras endpoint.

Usage:
    from shared.llm_helper import get_llm
    llm = get_llm()
    response = llm.invoke("Hello!")
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# Load environment variables from .env file in the project root
# This searches the current dir and parent dirs for a .env file
_env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
load_dotenv(dotenv_path=_env_path)


def get_llm(
    temperature: float = 0.7,
    max_tokens: int = 1024,
    streaming: bool = False,
):
    """
    Create and return a ChatOpenAI instance configured for Cerebras.

    Args:
        temperature: Controls randomness (0 = deterministic, 1 = creative).
        max_tokens:  Maximum number of tokens in the response.
        streaming:   Whether to stream tokens as they are generated.

    Returns:
        A LangChain ChatOpenAI object ready to use.

    Environment Variables:
        CEREBRAS_API_KEY — Set in genai_rag_projects/.env (loaded automatically).
    """
    api_key = os.environ.get("CEREBRAS_API_KEY", "")
    if not api_key:
        raise EnvironmentError(
            "CEREBRAS_API_KEY not found.\n"
            "  Add it to genai_rag_projects/.env:\n"
            "  CEREBRAS_API_KEY=your-key-here"
        )

    return ChatOpenAI(
        model="gpt-oss-120b",
        api_key=api_key,
        base_url="https://api.cerebras.ai/v1",
        temperature=temperature,
        max_tokens=max_tokens,
        streaming=streaming,
    )
