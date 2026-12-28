import json
import re


def parse_json(text: str, opener: str = "{", closer: str = "}"):
    """First JSON object/array inside an LLM reply, or None if there is none."""
    match = re.search(re.escape(opener) + r".*" + re.escape(closer), text or "", re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
