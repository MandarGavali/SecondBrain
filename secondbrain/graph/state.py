# defines what data flows through the graph

from typing import Annotated, Optional
from typing_extensions import TypedDict

from langgraph.graph.message import add_messages
from langgraph.graph import MessagesState

class AgentState(MessagesState):
    user_id: str


class AdaptiveState(TypedDict, total=False):
    """State for the adaptive graph (GRAPH_MODE=adaptive).

    NOTE: this state is persisted per thread by the Mongo checkpointer, so every per-turn field is
    reset by `new_turn_input()` at the start of each turn.
    """
    messages: Annotated[list, add_messages]
    user_id: str
    user_query: str
    standalone_query: Optional[str]  # user_query with follow-up references resolved from the history
    rewritten_query: Optional[str]
    route: Optional[str]            # no_search | simple | complex
    route_method: Optional[str]     # heuristic | llm | fallback | forced | disabled
    memory_context: str
    route_probs: Optional[list]     # P(no_search), P(simple), P(complex)
    memories: list                  # recalled active memories, same shape as evidence
    selected_tools: list            # LO-MCP output (tool names)
    use_agent: bool                 # simple question whose best tool is not document search
    tool_fallback: bool             # full manifest was loaded because the prediction missed a tool
    agent_steps: int
    evidence: list                  # [{text,page,document,doc_id,source,chunk_id,score,relevant}]
    answer: Optional[str]
    retries: int
    graded: Optional[int]           # passages graded relevant before generation; None = not graded yet
    is_grounded: Optional[bool]
    groundedness: Optional[float]
    verification_reason: Optional[str]
    confidence_score: Optional[float]
    confidence_label: Optional[str]
    abstained: bool
    needs_review: bool
    draft_answer: Optional[str]     # last answer that was verified, also kept when the system abstains
    metrics: dict
