"""Orchestration agentique ReAct avec LangGraph (cerveau Qwen/Ollama + outils multimodaux texte/tableaux/images)."""

from __future__ import annotations

import os
from typing import Any

import ormsgpack
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

# Compatibilité Python 3.15 si ormsgpack est un namespace vide sans binaire compilé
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

from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from llama_index.core.vector_stores.types import VectorStoreQuery

from activi_projet.config import OLLAMA_MODEL_NAME
from activi_projet.ingestion import search_clip_multimodal


def run_agentic_rag(
    user_question: str,
    text_store: Any,
    clip_store: Any,
    embed_model: Any,
    clip_model: Any,
    clip_processor: Any,
    device: str,
    doc_summary: dict[str, Any] | None = None,
    chat_history: list[dict[str, str]] | None = None,
    query_image_path: str | None = None,
    llm_model: str = OLLAMA_MODEL_NAME,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Compile and execute a LangGraph ReAct agent over text/tables, CLIP text/image search, and document metadata."""
    collected_sources: list[dict[str, Any]] = []

    @tool
    def search_text_and_tables(query: str) -> str:
        """Recherche dans le texte, les tableaux Markdown et les descriptions d'images du document PDF."""
        query_emb = embed_model.get_query_embedding(query)
        q_obj = VectorStoreQuery(query_embedding=query_emb, similarity_top_k=4, mode="default")
        result = text_store.query(q_obj)

        if not result.nodes:
            return "Aucun passage textuel ou tableau trouvé."

        chunks = []
        for node, score in zip(result.nodes, result.similarities):
            meta = node.metadata or {}
            page = meta.get("page", "?")
            node_type = meta.get("type", "texte")
            img_path = meta.get("image_path")
            collected_sources.append(
                {
                    "page": page,
                    "type": node_type,
                    "score": float(score),
                    "text": node.get_text(),
                    "image_path": img_path,
                }
            )
            chunks.append(f"[{node_type.upper()} | Page {page} | Score {score:.3f}]\n{node.get_text()}")
        return "\n\n---\n\n".join(chunks)

    @tool
    def search_images_clip(query: str) -> str:
        """Recherche des schémas, figures et diagrammes dans le PDF via une requête texte (embeddings CLIP)."""
        matches = search_clip_multimodal(
            clip_store=clip_store,
            clip_model=clip_model,
            clip_processor=clip_processor,
            device=device,
            query_text=query,
            top_k=3,
        )
        if not matches:
            return "Aucun schéma ou image trouvé."

        chunks = []
        for m in matches:
            collected_sources.append(
                {
                    "page": m["page"],
                    "type": "image",
                    "score": m["score"],
                    "text": m["description"],
                    "image_path": m["image_path"],
                }
            )
            chunks.append(f"[IMAGE {m['image_name']} | Page {m['page']} | Score CLIP {m['score']:.3f}]\n{m['description']}")
        return "\n\n---\n\n".join(chunks)

    @tool
    def search_by_image(image_path: str) -> str:
        """Recherche des schémas et figures similaires dans le PDF à partir d'une image fournie (similarité cosinus CLIP)."""
        if not image_path or not os.path.exists(image_path):
            return f"Image introuvable : {image_path}"

        matches = search_clip_multimodal(
            clip_store=clip_store,
            clip_model=clip_model,
            clip_processor=clip_processor,
            device=device,
            query_image_path=image_path,
            top_k=3,
        )
        if not matches:
            return "Aucune image similaire trouvée dans le document."

        chunks = []
        for m in matches:
            collected_sources.append(
                {
                    "page": m["page"],
                    "type": "image",
                    "score": m["score"],
                    "text": m["description"],
                    "image_path": m["image_path"],
                }
            )
            chunks.append(f"[IMAGE SIMILAIRE {m['image_name']} | Page {m['page']} | Score CLIP {m['score']:.3f}]\n{m['description']}")
        return "\n\n---\n\n".join(chunks)

    @tool
    def get_document_overview() -> str:
        """Retourne un résumé de la structure du document indexé (nom, hash SHA-256, pages, tableaux, images)."""
        if not doc_summary:
            return "Aucun résumé de document en mémoire. Utilisez search_text_and_tables ou search_images_clip."
        lines = [
            f"Document : {doc_summary.get('source', 'Inconnu')}",
            f"SHA-256 : {doc_summary.get('doc_hash', 'N/A')[:16]}...",
            f"Nombre de pages : {doc_summary.get('num_pages', '?')}",
            f"Fragments de texte : {doc_summary.get('num_text_chunks', 0)}",
            f"Tableaux extraits : {doc_summary.get('num_tables', 0)}",
            f"Images extraites : {doc_summary.get('num_images', 0)}",
        ]
        for img in doc_summary.get("images", []):
            lines.append(f"- Page {img['page']} ({img['image_name']}): {img.get('description', '')[:160]}")
        return "\n".join(lines)

    tools = [search_text_and_tables, search_images_clip, search_by_image, get_document_overview]

    llm = ChatOllama(model=llm_model, temperature=0.1)
    llm_with_tools = llm.bind_tools(tools)

    # Construction du graphe LangGraph ReAct (Reasoning -> Action -> Observation)
    def reasoner_node(state: MessagesState) -> dict[str, Any]:
        response = llm_with_tools.invoke(state["messages"])
        return {"messages": [response]}

    builder = StateGraph(MessagesState)
    builder.add_node("reasoner", reasoner_node)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "reasoner")
    builder.add_conditional_edges("reasoner", tools_condition, {"tools": "tools", END: END})
    builder.add_edge("tools", "reasoner")
    react_graph = builder.compile()

    messages: list[Any] = [
        SystemMessage(
            content=(
                "Tu es un assistant technique agentique (pattern ReAct) pour l'analyse de documents PDF.\n"
                "Tu disposes de quatre outils :\n"
                "- `search_text_and_tables` : pour chercher des explications, formules, procédures et tableaux.\n"
                "- `search_images_clip` : pour trouver des schémas/figures à partir d'une description textuelle.\n"
                "- `search_by_image` : pour trouver des schémas similaires lorsqu'un chemin d'image utilisateur est fourni.\n"
                "- `get_document_overview` : pour connaître la structure globale du PDF.\n\n"
                "Règles strictes :\n"
                "1. Appelle toujours au moins un outil pertinent avant de répondre (si une image utilisateur est jointe, appelle `search_by_image`).\n"
                "2. Base ta réponse EXCLUSIVEMENT sur les résultats retournés par les outils.\n"
                "3. Cite systématiquement le numéro de page pour chaque fait, tableau ou schéma.\n"
                "4. Si l'information est absente des extraits retournés, dis : 'Information non disponible dans le document'."
            )
        )
    ]

    if chat_history:
        for msg in chat_history[-4:]:
            if msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))

    if query_image_path and os.path.exists(query_image_path):
        user_content = (
            f"{user_question}\n\n"
            f"[Image jointe par l'utilisateur : {query_image_path}. "
            "Utilise l'outil `search_by_image` avec ce chemin pour trouver les schémas correspondants.]"
        )
    else:
        user_content = user_question

    messages.append(HumanMessage(content=user_content))

    final_state = react_graph.invoke({"messages": messages}, config={"recursion_limit": 10})
    result_messages = final_state["messages"]

    # Extract tool trace and final answer from LangGraph execution history
    tool_trace: list[dict[str, Any]] = []
    tool_outputs_by_id: dict[str, str] = {}
    for m in result_messages:
        if isinstance(m, ToolMessage):
            tool_outputs_by_id[m.tool_call_id] = str(m.content)

    for m in result_messages:
        if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
            for tc in m.tool_calls:
                tool_trace.append(
                    {
                        "tool": tc["name"],
                        "args": tc.get("args", {}),
                        "output_preview": tool_outputs_by_id.get(tc["id"], "")[:300],
                    }
                )

    final_content = ""
    for m in reversed(result_messages):
        if isinstance(m, AIMessage) and m.content:
            final_content = str(m.content)
            break

    return final_content, collected_sources, tool_trace
