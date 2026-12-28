from mcp.server.fastmcp import FastMCP

from secondbrain.agent.service import list_memories
from secondbrain.config import settings


def register_resources(mcp: FastMCP):

    @mcp.resource("secondbrain://system")
    def system_resource():

        return {
            "project": "Agentic Knowledge Navigator (SecondBrain)",
            "version": "1.0",
            "framework": "LangGraph",
            "llm": settings.llm_model,
            "vector_store": "Qdrant",
            "memory": "Mem0",
        }


    @mcp.resource("secondbrain://memories")
    def memories_resource():

        return list_memories()


    @mcp.resource("secondbrain://documents")
    def documents_resource():

        from secondbrain.documents import registry

        return [{k: d[k] for k in ("doc_id", "name", "type", "status")} for d in registry.list_all()]
