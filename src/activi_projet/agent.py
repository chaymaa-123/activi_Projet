"""LangChain agentic orchestration for multimodal RAG (text, tables, CLIP images)."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from llama_index.core.vector_stores.types import VectorStoreQuery

from activi_projet.config import OLLAMA_MODEL_NAME
from activi_projet.ingestion import encode_clip_text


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
    llm_model: str = OLLAMA_MODEL_NAME,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Run a LangChain tool-calling agent over text/tables, CLIP images, and document metadata."""
    collected_sources: list[dict[str, Any]] = []
    tool_trace: list[dict[str, Any]] = []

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
        """Recherche des schémas, figures et diagrammes dans le PDF via embeddings multimodaux CLIP."""
        query_emb = encode_clip_text(query, clip_model, clip_processor, device)
        q_obj = VectorStoreQuery(query_embedding=query_emb, similarity_top_k=3, mode="default")
        result = clip_store.query(q_obj)

        if not result.nodes:
            return "Aucun schéma ou image trouvé."

        chunks = []
        for node, score in zip(result.nodes, result.similarities):
            meta = node.metadata or {}
            page = meta.get("page", "?")
            img_name = meta.get("image_name", "")
            img_path = meta.get("image_path")
            desc = meta.get("description") or node.get_text()
            collected_sources.append(
                {
                    "page": page,
                    "type": "image",
                    "score": float(score),
                    "text": desc,
                    "image_path": img_path,
                }
            )
            chunks.append(f"[IMAGE {img_name} | Page {page} | Score CLIP {score:.3f}]\n{desc}")
        return "\n\n---\n\n".join(chunks)

    @tool
    def get_document_overview() -> str:
        """Retourne un résumé de la structure du document indexé (nom, pages, tableaux, images)."""
        if not doc_summary:
            return "Aucun résumé de document en mémoire. Utilisez search_text_and_tables ou search_images_clip."
        lines = [
            f"Document : {doc_summary.get('source', 'Inconnu')}",
            f"Nombre de pages : {doc_summary.get('num_pages', '?')}",
            f"Fragments de texte : {doc_summary.get('num_text_chunks', 0)}",
            f"Tableaux extraits : {doc_summary.get('num_tables', 0)}",
            f"Images extraites : {doc_summary.get('num_images', 0)}",
        ]
        for img in doc_summary.get("images", []):
            lines.append(f"- Page {img['page']} ({img['image_name']}): {img.get('description', '')[:160]}")
        return "\n".join(lines)

    tools = [search_text_and_tables, search_images_clip, get_document_overview]
    tools_map = {t.name: t for t in tools}

    llm = ChatOllama(model=llm_model, temperature=0.1)
    llm_with_tools = llm.bind_tools(tools)

    messages: list[Any] = [
        SystemMessage(
            content=(
                "Tu es un assistant technique agentique pour l'analyse de documents PDF (maintenance, ingénierie, articles scientifiques).\n"
                "Tu disposes de trois outils :\n"
                "- `search_text_and_tables` : pour chercher des explications, formules, procédures et tableaux.\n"
                "- `search_images_clip` : pour trouver des schémas, figures et diagrammes.\n"
                "- `get_document_overview` : pour connaître la structure globale du PDF.\n\n"
                "Règles strictes :\n"
                "1. Appelle toujours au moins un outil pertinent avant de répondre.\n"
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

    messages.append(HumanMessage(content=user_question))

    # Multi-step agentic loop (up to 4 iterations)
    final_content = ""
    for _ in range(4):
        ai_msg = llm_with_tools.invoke(messages)
        messages.append(ai_msg)

        if not getattr(ai_msg, "tool_calls", None):
            final_content = ai_msg.content
            break

        for tc in ai_msg.tool_calls:
            name = tc["name"]
            args = tc.get("args", {})
            tool_fn = tools_map.get(name)
            output = tool_fn.invoke(args) if tool_fn else f"Outil inconnu : {name}"
            tool_trace.append({"tool": name, "args": args, "output_preview": str(output)[:300]})
            messages.append(ToolMessage(content=str(output), tool_call_id=tc["id"]))
    else:
        final_content = messages[-1].content if hasattr(messages[-1], "content") else str(messages[-1])

    return final_content, collected_sources, tool_trace
