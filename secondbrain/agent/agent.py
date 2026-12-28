from secondbrain.agent.prompts import agent_prompt
from secondbrain.rag.llm.gemini_llm import call_llm


class Agent:
    """Tool-calling Gemini agent that sees only the given tool schemas (LO-MCP)."""

    def __init__(self, schemas: list[dict]):
        self.schemas = schemas

    def invoke(self, payload: dict):
        return call_llm(agent_prompt.format_messages(**payload), tools=self.schemas)


def create_agent(schemas: list[dict] | None = None) -> Agent:
    """`schemas` = subset to expose; default = every tool."""
    if schemas is None:
        from secondbrain.agent.tools import get_tools
        from secondbrain.lomcp.specs import tool_schema

        schemas = [tool_schema(t) for t in get_tools()]
    return Agent(schemas)
