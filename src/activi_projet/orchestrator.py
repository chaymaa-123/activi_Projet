"""Partie D : Orchestrateur multi-agents LangGraph MaintiDoc (RAG multimodal + MCP maintenance + validation humaine)."""

from __future__ import annotations

import json
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from activi_projet.agent import run_agentic_rag
from activi_projet.mcp_server import (
    compute_approval_token,
    create_ticket,
    get_equipment_history,
    get_open_tickets,
)


class OrchestratorState(TypedDict):
    question: str
    user_id: str
    equipment_id: str | None
    image_path: str | None
    route: Literal["documentation", "maintenance_mcp", "clarification"]
    doc_answer: str
    doc_sources: list[dict[str, Any]]
    mcp_history: list[dict[str, Any]]
    mcp_open_tickets: list[dict[str, Any]]
    proposed_ticket: dict[str, Any] | None
    final_answer: str


def build_maintidoc_orchestrator(
    text_store: Any = None,
    clip_store: Any = None,
    embed_model: Any = None,
    clip_model: Any = None,
    clip_processor: Any = None,
    device: str = "cpu",
    doc_summary: dict[str, Any] | None = None,
):
    """Construit et compile l'orchestrateur LangGraph multi-agents de MaintiDoc."""

    def orchestrator_router(state: OrchestratorState) -> dict[str, Any]:
        q = state["question"].lower()
        mcp_keywords = ("historique", "intervention", "ticket", "panne", "voyant", "défaut")
        wants_mcp = any(k in q for k in mcp_keywords)

        if wants_mcp and not state.get("equipment_id"):
            return {
                "route": "clarification",
                "final_answer": (
                    "Pour consulter l'historique ou préparer un ticket, veuillez préciser "
                    "l'identifiant de l'équipement (ex. `pompe_a`, `panneau_cmd_01`, `compresseur_b`)."
                ),
            }
        if wants_mcp:
            return {"route": "maintenance_mcp"}
        return {"route": "documentation"}

    def route_selector(state: OrchestratorState) -> Literal["agent_documentaire", "agent_maintenance_mcp", "finalize"]:
        if state["route"] == "clarification":
            return "finalize"
        if state["route"] == "maintenance_mcp":
            return "agent_maintenance_mcp"
        return "agent_documentaire"

    def agent_documentaire(state: OrchestratorState) -> dict[str, Any]:
        """Agent spécialisé RAG multimodal (texte, tableaux, images CLIP)."""
        if all(x is not None for x in (text_store, clip_store, embed_model, clip_model, clip_processor)):
            ans, sources, _ = run_agentic_rag(
                user_question=state["question"],
                text_store=text_store,
                clip_store=clip_store,
                embed_model=embed_model,
                clip_model=clip_model,
                clip_processor=clip_processor,
                device=device,
                doc_summary=doc_summary,
                query_image_path=state.get("image_path"),
            )
            return {"doc_answer": ans, "doc_sources": sources}

        return {
            "doc_answer": "Index documentaire non chargé en mémoire. Veuillez indexer un PDF dans Streamlit.",
            "doc_sources": [],
        }

    def agent_maintenance_mcp(state: OrchestratorState) -> dict[str, Any]:
        """Agent spécialisé MCP : consulte l'historique, les tickets ouverts et prépare un brouillon de ticket."""
        eq_id = state["equipment_id"] or ""
        uid = state["user_id"]

        history = get_equipment_history(eq_id, user_id=uid)
        open_tickets = get_open_tickets(eq_id, user_id=uid)

        q_lower = state["question"].lower()
        proposed: dict[str, Any] | None = None
        if any(w in q_lower for w in ("ticket", "prépare", "ouvrir", "créer")):
            proposed = {
                "equipment_id": eq_id,
                "title": f"Intervention demandée sur {eq_id}",
                "description": state["question"],
                "requires_human_approval": True,
            }

        return {
            "mcp_history": history,
            "mcp_open_tickets": open_tickets,
            "proposed_ticket": proposed,
        }

    def finalize_node(state: OrchestratorState) -> dict[str, Any]:
        """Rend la main à l'orchestrateur et produit la réponse finale consolidée."""
        if state["route"] == "clarification":
            return {"final_answer": state["final_answer"]}

        if state["route"] == "documentation":
            return {"final_answer": state.get("doc_answer", "")}

        parts = [f"### État de l'équipement `{state['equipment_id']}` (via MCP)"]
        hist = state.get("mcp_history", [])
        if hist:
            parts.append("**Dernières interventions :**")
            for h in hist[:3]:
                parts.append(f"- {h['date']} ({h['technician']}, {h['status']}) : {h['summary']}")
        else:
            parts.append("- Aucune intervention enregistrée.")

        tickets = state.get("mcp_open_tickets", [])
        parts.append(f"\n**Tickets ouverts :** {len(tickets)}")
        for t in tickets[:3]:
            parts.append(f"- #{t['id']} : {t['title']}")

        if state.get("proposed_ticket"):
            parts.append(
                "\n**Brouillon de ticket prêt (validation humaine requise avant création) :**\n"
                f"```json\n{json.dumps(state['proposed_ticket'], ensure_ascii=False, indent=2)}\n```"
            )
        return {"final_answer": "\n".join(parts)}

    builder = StateGraph(OrchestratorState)
    builder.add_node("orchestrator", orchestrator_router)
    builder.add_node("agent_documentaire", agent_documentaire)
    builder.add_node("agent_maintenance_mcp", agent_maintenance_mcp)
    builder.add_node("finalize", finalize_node)

    builder.add_edge(START, "orchestrator")
    builder.add_conditional_edges("orchestrator", route_selector)
    builder.add_edge("agent_documentaire", "finalize")
    builder.add_edge("agent_maintenance_mcp", "finalize")
    builder.add_edge("finalize", END)

    return builder.compile()


def approve_and_create_ticket(user_id: str, proposed_ticket: dict[str, Any]) -> dict[str, Any]:
    """Valide humainement le brouillon et crée le ticket via MCP avec jeton d'approbation."""
    eq_id = proposed_ticket["equipment_id"]
    title = proposed_ticket["title"]
    desc = proposed_ticket["description"]
    token = compute_approval_token(user_id, eq_id, title, desc)
    return create_ticket(eq_id, title, desc, approval_token=token, user_id=user_id)
