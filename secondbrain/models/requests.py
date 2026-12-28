from typing import Optional, Union
from pydantic import BaseModel


class ChatRequest(BaseModel):
    query: str                        # 1 to MAX_QUERY_CHARS characters, checked in run_turn
    thread_id: Union[int, str]
    user_id: Optional[str] = None     # defaults to str(thread_id) to preserve current behaviour
    session_end: bool = False         # True -> trigger AAM memory reflection after this turn
