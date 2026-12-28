import hashlib
import json

from langchain_core.utils.function_calling import convert_to_openai_tool

# Short example utterances make the embedding of each tool more discriminative.
TOOL_EXAMPLES = {
    "search_documents": [
        "what does the document say about X",
        "find the passage about Y",
        "according to my notes",
    ],
    "list_documents": [
        "which documents have I uploaded",
        "show my files",
        "what is in my knowledge base",
    ],
    "summarize_documents": [
        "summarize the document",
        "give me an overview",
        "short summary of chapter 2",
    ],
    "generate_questions": [
        "generate interview questions",
        "create practice questions from my notes",
        "quiz me",
    ],
    "remember": ["remember that I work in the exam cell", "note that my deadline is Friday", "keep in mind that I prefer short answers"],
    "forget": ["forget my old address", "delete what you know about my job"],
    "list_memories": ["what do you remember about me", "show my saved facts", "what do you know about me"],
}


# Always exposed next to the predicted tools: how the agent asks for a tool the prediction left out.
REQUEST_TOOLS = "request_tools"
REQUEST_TOOLS_SCHEMA = {
    "type": "function",
    "function": {
        "name": REQUEST_TOOLS,
        "description": "Call this only if none of your tools fits the task; the full tool list is then loaded.",
        "parameters": {"type": "object", "properties": {"need": {"type": "string"}}, "required": ["need"]},
    },
}


def tool_schema(tool) -> dict:
    """The JSON schema that would be sent to the LLM for this tool."""
    return convert_to_openai_tool(tool)


def schema_tokens(schema: dict) -> int:
    """Cheap token estimate (about 4 characters per token)."""
    return max(1, len(json.dumps(schema, separators=(",", ":"))) // 4)


def spec_hash(name: str, description: str, schema: dict) -> str:
    blob = json.dumps({"n": name, "d": description, "s": schema}, sort_keys=True)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12]


def embedding_text(tool) -> str:
    examples = "; ".join(TOOL_EXAMPLES.get(tool.name, []))
    base = f"{tool.name.replace('_', ' ')}: {tool.description}"
    return f"{base} Examples: {examples}" if examples else base
