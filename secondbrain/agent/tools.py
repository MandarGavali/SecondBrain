from langchain_core.tools import StructuredTool

from secondbrain.tools import memory
from secondbrain.tools.search import search_documents_evidence
from secondbrain.tools.documents import list_documents
from secondbrain.tools.summarize import summarize_documents
from secondbrain.tools.questions import generate_questions


search_tool = StructuredTool.from_function(
    func=search_documents_evidence,
    name="search_documents",
    description=(
        "Search the indexed knowledge base and return the most "
        "relevant document chunks. "
        "Use this whenever the user asks about information contained "
        "inside their uploaded documents."
    ),
    response_format="content_and_artifact",
)

list_documents_tool = StructuredTool.from_function(
    func=list_documents,
    name="list_documents",
    description=(
        "Return the names of all indexed documents uploaded by the user."
    ),
)

summarize_tool = StructuredTool.from_function(
    func=summarize_documents,
    name="summarize_documents",
    description=(
        "Generate a concise summary of information retrieved from the "
        "knowledge base."
    ),
    response_format="content_and_artifact",
)

generate_questions_tool = StructuredTool.from_function(
    func=generate_questions,
    name="generate_questions",
    description=(
        "Generate interview questions based on the indexed knowledge base."
    ),
    response_format="content_and_artifact",
)



remember_tool = StructuredTool.from_function(
    func=memory.remember, name="remember",
    description="Save a fact about the user in long-term memory. Use this when the user asks to remember something.",
)

forget_tool = StructuredTool.from_function(
    func=memory.forget, name="forget",
    description="Remove a fact from long-term memory. Use this when the user asks to forget something.",
)

list_memories_tool = StructuredTool.from_function(
    func=memory.list_memories, name="list_memories",
    description="Return what is remembered about the user, such as preferences and personal details.",
)


def document_tools():
    return [search_tool, list_documents_tool, summarize_tool, generate_questions_tool]


def get_tools():
    return [*document_tools(), remember_tool, forget_tool, list_memories_tool]