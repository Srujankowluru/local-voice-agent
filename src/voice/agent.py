"""LangChain tool loop. The tool list comes from the MCP server, and calls go back to it."""

from __future__ import annotations

import asyncio
import sys
import time

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langchain_ollama import ChatOllama
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, Field, create_model

SYSTEM = (
    "You are a local assistant. Use a tool when the user asks for a calculation, a timer, "
    "a task, a message, the weather, or a fact from the technical notes. "
    "When you use search_docs, cite the document id in the reply. "
    "If the retrieved notes do not state the fact, say that the notes do not contain it. "
    "If no tool is needed, answer directly."
)


def _schema(name: str, schema: dict) -> type[BaseModel]:
    properties = schema.get("properties") or {}
    required = set(schema.get("required") or [])
    fields = {}
    for key, spec in properties.items():
        kind = {"integer": int, "number": float, "boolean": bool}.get(spec.get("type"), str)
        default = ... if key in required else None
        fields[key] = (kind, Field(default, description=spec.get("description") or ""))
    if not fields:
        fields["unused"] = (str, Field("", description="unused"))
    return create_model(f"{name}Args", **fields)


async def _turn(text: str, model: str) -> dict:
    started = time.perf_counter()
    params = StdioServerParameters(command=sys.executable, args=["-m", "voice.mcp_server"])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            tools = []
            for spec in listed.tools:
                schema = _schema(spec.name, spec.inputSchema or {})
                tools.append(
                    StructuredTool.from_function(
                        name=spec.name,
                        description=spec.description or spec.name,
                        args_schema=schema,
                        func=lambda **_: "",
                    )
                )
            llm = ChatOllama(model=model, temperature=0).bind_tools(tools)
            messages = [SystemMessage(content=SYSTEM), HumanMessage(content=text)]
            used = []
            citations = []
            reply = ""
            for _ in range(4):
                ai = await llm.ainvoke(messages)
                messages.append(ai)
                if not ai.tool_calls:
                    reply = ai.content if isinstance(ai.content, str) else str(ai.content)
                    break
                for call in ai.tool_calls:
                    result = await session.call_tool(call["name"], call.get("args") or {})
                    body = "\n".join(getattr(block, "text", str(block)) for block in result.content)
                    used.append({"name": call["name"], "args": call.get("args") or {}, "result": body})
                    if call["name"] == "search_docs":
                        citations.append(body)
                    messages.append(ToolMessage(content=body, tool_call_id=call["id"]))
            else:
                reply = "stopped after four tool calls"
    return {
        "reply": reply,
        "tools": used,
        "citations": citations,
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        "discovered": [spec.name for spec in listed.tools],
    }


def ask(text: str, model: str = "qwen2.5:7b-instruct") -> dict:
    return asyncio.run(_turn(text, model))
