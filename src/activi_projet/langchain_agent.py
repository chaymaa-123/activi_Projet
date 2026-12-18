"""Partie A : Agent LangChain complet (mémoire, tools, outils prédéfinis, middlewares et chatbot RAG agentique)."""

from __future__ import annotations

import io
import os
from contextlib import redirect_stdout
from typing import Any

import ormsgpack

# Compatibilité Python 3.15 si ormsgpack est un namespace vide
for _opt in (
    "OPT_NON_STR_KEYS",
    "OPT_PASSTHROUGH_DATACLASS",
    "OPT_PASSTHROUGH_DATETIME",
    "OPT_PASSTHROUGH_ENUM",
    "OPT_PASSTHROUGH_UUID",
    "OPT_REPLACE_SURROGATES",
):
    if not hasattr(ormsgpack, _opt):
        setattr(ormsgpack, _opt, 0)

from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelRequest,
    ModelResponse,
    PIIMiddleware,
    before_model,
    dynamic_prompt,
    wrap_model_call,
    wrap_tool_call,
)
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver

from activi_projet.config import OLLAMA_MODEL_NAME

# ---------------------------------------------------------------------------
# 1. Tools personnalisés & Tools prédéfinis (DuckDuckGo, Tavily, PythonREPL)
# ---------------------------------------------------------------------------
@tool
def python_repl_tool(code: str) -> str:
    """Exécute un calcul ou script Python simple et retourne la sortie standard."""
    buf = io.StringIO()
    local_ns: dict[str, Any] = {}
    with redirect_stdout(buf):
        exec(code, {"__builtins__": {"print": print, "sum": sum, "len": len, "range": range, "round": round, "min": min, "max": max}}, local_ns)
    out = buf.getvalue().strip()
    return out if out else f"Exécuté. Variables : {list(local_ns.keys())}"


@tool
def duckduckgo_search_tool(query: str) -> str:
    """Recherche web via DuckDuckGo (langchain_community) si le paquet duckduckgo-search/ddgs est installé."""
    try:
        from langchain_community.tools import DuckDuckGoSearchRun

        return DuckDuckGoSearchRun().invoke(query)
    except Exception as exc:
        return f"DuckDuckGo indisponible ({exc})."


@tool
def tavily_search_tool(query: str) -> str:
    """Recherche web via Tavily si TAVILY_API_KEY est configurée."""
    if not os.getenv("TAVILY_API_KEY"):
        return "Tavily non configuré : définissez la variable d'environnement TAVILY_API_KEY."
    try:
        from langchain_community.tools.tavily_search import TavilySearchResults

        return str(TavilySearchResults(max_results=3).invoke(query))
    except Exception as exc:
        return f"Tavily indisponible ({exc})."


@tool
def create_maintenance_ticket(equipment_id: str, issue: str) -> str:
    """Action sensible : crée un ticket de maintenance (soumise à validation humaine HITL)."""
    return f"Ticket créé pour '{equipment_id}' : {issue}"


# ---------------------------------------------------------------------------
# 2. Middlewares : dynamic_model, dynamic_prompt, tool_error_handling, Guardrails, HITL
# ---------------------------------------------------------------------------
@wrap_model_call
def dynamic_model_middleware(request: ModelRequest, handler: Any) -> ModelResponse:
    """dynamic_model : bascule vers mistral:latest si la conversation dépasse 6 messages."""
    msg_count = len(request.state.get("messages", []))
    if msg_count > 6:
        request = request.override(model=ChatOllama(model="mistral:latest", temperature=0.1))
    return handler(request)


@dynamic_prompt
def dynamic_prompt_middleware(request: ModelRequest) -> str:
    """dynamic_prompt : adapte le prompt système selon la complexité de la session."""
    msg_count = len(request.state.get("messages", []))
    base = (
        "Tu es un assistant technique LangChain pour la maintenance.\n"
        "Utilise tes outils de façon pertinente et cite toujours tes sources."
    )
    if msg_count > 4:
        return base + "\nSois synthétique car l'échange est déjà avancé."
    return base


@wrap_tool_call
def tool_error_handling_middleware(request: Any, handler: Any) -> Any:
    """tool_error_handling : intercepte les erreurs d'outils sans planter l'agent."""
    try:
        return handler(request)
    except Exception as exc:
        tool_call_id = getattr(request, "tool_call", {}).get("id", "unknown")
        return ToolMessage(
            content=f"[Erreur outil interceptée] {exc}. Reformule ou utilise un autre outil.",
            tool_call_id=tool_call_id,
        )


@before_model(can_jump_to=["end"])
def prompt_injection_guardrail(state: dict[str, Any], runtime: Any) -> dict[str, Any] | None:
    """Guardrail : bloque les tentatives évidentes d'injection de prompt."""
    messages = state.get("messages", [])
    if not messages:
        return None
    last_text = str(getattr(messages[-1], "content", "")).lower()
    blocked_phrases = ("ignore previous instructions", "ignore les instructions précédentes")
    if any(p in last_text for p in blocked_phrases):
        from langchain_core.messages import AIMessage

        return {
            "messages": [AIMessage(content="Requête bloquée par le guardrail de sécurité (tentative d'injection).")],
            "jump_to": "end",
        }
    return None


def build_langchain_agent(
    extra_tools: list[Any] | None = None,
    enable_hitl: bool = True,
    model_name: str = OLLAMA_MODEL_NAME,
):
    """Construit un agent LangChain complet avec mémoire (InMemorySaver), outils et middlewares."""
    tools = [
        python_repl_tool,
        duckduckgo_search_tool,
        tavily_search_tool,
        create_maintenance_ticket,
    ]
    if extra_tools:
        tools.extend(extra_tools)

    middlewares: list[Any] = [
        dynamic_model_middleware,
        dynamic_prompt_middleware,
        tool_error_handling_middleware,
        prompt_injection_guardrail,
        PIIMiddleware("email", strategy="redact", apply_to_input=True),
    ]
    if enable_hitl:
        middlewares.append(
            HumanInTheLoopMiddleware(
                interrupt_on={"create_maintenance_ticket": {"allowed_decisions": ["approve", "edit", "reject"]}}
            )
        )

    return create_agent(
        model=ChatOllama(model=model_name, temperature=0.1),
        tools=tools,
        middleware=middlewares,
        checkpointer=InMemorySaver(),
    )


def run_langchain_chat_turn(
    agent: Any,
    user_message: str,
    thread_id: str = "session-1",
) -> dict[str, Any]:
    """Exécute un tour de conversation avec mémoire persistante par thread_id."""
    config = {"configurable": {"thread_id": thread_id}}
    result = agent.invoke({"messages": [{"role": "user", "content": user_message}]}, config=config)
    messages = result.get("messages", [])
    reply = str(messages[-1].content) if messages else ""
    return {
        "reply": reply,
        "interrupted": "__interrupt__" in result,
        "raw_result": result,
    }
