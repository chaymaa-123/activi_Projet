"""Partie C : Client MCP (streamable-http) connecté à un agent LangGraph pour MaintiDoc."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from activi_projet.config import OLLAMA_MODEL_NAME

DEFAULT_MCP_URL = os.getenv("MAINTIDOC_MCP_URL", "http://127.0.0.1:8000/mcp")


async def call_mcp_tool_async(
    tool_name: str,
    arguments: dict[str, Any],
    mcp_url: str = DEFAULT_MCP_URL,
) -> str:
    """Appelle un outil exposé par le serveur MCP MaintiDoc via streamable-http."""
    async with streamable_http_client(mcp_url) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments=arguments)
            texts = [c.text for c in result.content if hasattr(c, "text")]
            return "\n".join(texts) if texts else json.dumps(result.model_dump(), ensure_ascii=False)


def call_mcp_tool(tool_name: str, arguments: dict[str, Any], mcp_url: str = DEFAULT_MCP_URL) -> str:
    """Wrapper synchrone autour de call_mcp_tool_async."""
    return asyncio.run(call_mcp_tool_async(tool_name, arguments, mcp_url=mcp_url))


def run_mcp_langgraph_agent(
    user_question: str,
    user_id: str = "tech_demo",
    mcp_url: str = DEFAULT_MCP_URL,
    model_name: str = OLLAMA_MODEL_NAME,
) -> str:
    """Exécute un agent LangGraph connecté au serveur MCP de maintenance via streamable-http."""

    @tool
    def mcp_get_equipment_history(equipment_id: str) -> str:
        """Consulte l'historique des interventions d'un équipement via le serveur MCP."""
        return call_mcp_tool("get_equipment_history", {"equipment_id": equipment_id, "user_id": user_id}, mcp_url)

    @tool
    def mcp_get_open_tickets(equipment_id: str) -> str:
        """Consulte les tickets ouverts d'un équipement via le serveur MCP."""
        return call_mcp_tool("get_open_tickets", {"equipment_id": equipment_id, "user_id": user_id}, mcp_url)

    @tool
    def mcp_create_ticket(equipment_id: str, title: str, description: str, approval_token: str = "") -> str:
        """Tente de créer un ticket via MCP (refusé côté serveur sans approval_token humain valide)."""
        return call_mcp_tool(
            "create_ticket",
            {
                "equipment_id": equipment_id,
                "title": title,
                "description": description,
                "approval_token": approval_token,
                "user_id": user_id,
            },
            mcp_url,
        )

    tools = [mcp_get_equipment_history, mcp_get_open_tickets, mcp_create_ticket]
    llm = ChatOllama(model=model_name, temperature=0.1).bind_tools(tools)

    def reasoner(state: MessagesState) -> dict[str, Any]:
        return {"messages": [llm.invoke(state["messages"])]}

    builder = StateGraph(MessagesState)
    builder.add_node("reasoner", reasoner)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "reasoner")
    builder.add_conditional_edges("reasoner", tools_condition, {"tools": "tools", END: END})
    builder.add_edge("tools", "reasoner")
    graph = builder.compile()

    messages = [
        SystemMessage(
            content=(
                "Tu es MaintiDoc connecté au serveur MCP de maintenance. "
                "Utilise les outils MCP pour consulter l'historique ou les tickets ouverts. "
                "Ne crée jamais de ticket sans jeton d'approbation humaine explicite."
            )
        ),
        HumanMessage(content=user_question),
    ]
    final_state = graph.invoke({"messages": messages}, config={"recursion_limit": 8})
    for m in reversed(final_state["messages"]):
        if isinstance(m, AIMessage) and m.content:
            return str(m.content)
    return ""
