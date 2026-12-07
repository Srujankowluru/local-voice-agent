"""MCP server. The process speaks stdio. Tools are discovered by the client at runtime."""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from voice import tools

mcp = FastMCP("voice-tools")
mcp.tool()(tools.calculate)
mcp.tool()(tools.add_task)
mcp.tool()(tools.list_tasks)
mcp.tool()(tools.complete_task)
mcp.tool()(tools.set_timer)
mcp.tool()(tools.list_timers)
mcp.tool()(tools.send_message)
mcp.tool()(tools.list_messages)
mcp.tool()(tools.weather)
mcp.tool()(tools.search_docs)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
