# Core — Prompt Engineering Playground (type this live in class)
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shared.llm_helper import get_llm
from langchain_core.messages import SystemMessage, HumanMessage


def run_prompt(system_prompt: str, user_prompt: str, temperature: float = 0.7) -> str:
    """Send a system + user prompt to the LLM and return the response."""
    llm = get_llm(temperature=temperature)
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    response = llm.invoke(messages)
    return response.content
