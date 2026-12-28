from dotenv import load_dotenv
load_dotenv()

from mcp.server.fastmcp import FastMCP

from secondbrain.mcp_server.registry import register_everything

mcp = FastMCP(
    name="SecondBrain",
    instructions=(
        "The Agentic Knowledge Navigator (SecondBrain) answers questions from uploaded documents "
        "with document and page citations, and keeps long-term memory."
    ),
)

register_everything(mcp)

if __name__ == "__main__":
    mcp.run()