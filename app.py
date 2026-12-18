"""Interface Streamlit MaintiDoc : RAG Multimodal Agentique + Orchestrateur LangGraph + MCP + Validation Humaine."""

import os
import streamlit as st
import torch
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from transformers import CLIPModel, CLIPProcessor

from activi_projet.config import (
    CLIP_MODEL_NAME,
    DEFAULT_PDF,
    IMAGES_DIR,
    OLLAMA_MODEL_NAME,
    TEXT_EMBED_MODEL,
    UPLOAD_DIR,
)
from activi_projet.ingestion import get_pgvector_stores, index_pdf_document
from activi_projet.orchestrator import approve_and_create_ticket, build_maintidoc_orchestrator

st.set_page_config(
    page_title="MaintiDoc - Assistant Maintenance Multimodal",
    page_icon="🛠️",
    layout="wide",
)

st.title("🛠️ MaintiDoc : Assistant Technique Multimodal & Agentique")
st.markdown(
    "Extraction **LlamaIndex** (texte, tableaux, images) · **CLIP & BLIP** · "
    "**PGVector** · Orchestrateur **LangGraph** · **MCP** (validation humaine) · **Qwen 2.5 (Ollama)**"
)


@st.cache_resource
def init_models_and_stores():
    """Load embedding models (HuggingFace + CLIP) and PGVector stores once."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embed_model = HuggingFaceEmbedding(model_name=TEXT_EMBED_MODEL)
    clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(device)
    clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
    text_store, clip_store = get_pgvector_stores()
    return device, embed_model, clip_model, clip_processor, text_store, clip_store


device, embed_model, clip_model, clip_processor, text_store, clip_store = init_models_and_stores()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "doc_summary" not in st.session_state:
    st.session_state.doc_summary = None
if "pending_ticket" not in st.session_state:
    st.session_state.pending_ticket = None

# ---------------------------------------------------------
# Barre latérale : PDF + Contexte Maintenance MCP
# ---------------------------------------------------------
with st.sidebar:
    st.header("📄 Document PDF")
    uploaded_file = st.file_uploader("Charger un PDF (maintenance, technique...)", type=["pdf"])
    use_blip = st.checkbox("Générer des descriptions visuelles (BLIP)", value=True)
    force_reindex = st.checkbox("Forcer la réindexation (ignorer SHA-256)", value=False)

    target_pdf_path = None
    if uploaded_file is not None:
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        target_pdf_path = os.path.join(UPLOAD_DIR, uploaded_file.name)
        with open(target_pdf_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.info(f"Fichier prêt : `{uploaded_file.name}`")
    elif os.path.exists(DEFAULT_PDF):
        target_pdf_path = DEFAULT_PDF
        st.caption(f"Document par défaut : `{DEFAULT_PDF}`")

    if st.button("🚀 Extraire et Indexer dans PGVector", use_container_width=True, disabled=target_pdf_path is None):
        with st.spinner("Extraction (texte, tableaux, images), description et indexation PGVector..."):
            summary = index_pdf_document(
                pdf_path=target_pdf_path,
                images_dir=IMAGES_DIR,
                embed_model=embed_model,
                clip_model=clip_model,
                clip_processor=clip_processor,
                device=device,
                reset_tables=True,
                use_blip=use_blip,
                force_reindex=force_reindex,
            )
            st.session_state.doc_summary = summary
            if not summary.get("already_indexed"):
                st.cache_resource.clear()
        if summary.get("already_indexed"):
            st.info(
                f"Document déjà indexé (SHA-256 `{summary['doc_hash'][:12]}...`). "
                "Réindexation ignorée (cochez « Forcer la réindexation » pour recalculer)."
            )
        else:
            st.success(
                f"Indexation terminée : {summary['num_pages']} pages, "
                f"{summary['num_text_chunks']} fragments, "
                f"{summary['num_tables']} tableaux, "
                f"{summary['num_images']} images."
            )

    if st.session_state.doc_summary:
        s = st.session_state.doc_summary
        st.divider()
        st.subheader("📊 Document actif")
        st.write(f"**Source :** `{s['source']}`")
        if s.get("doc_hash"):
            st.caption(f"SHA-256 : `{s['doc_hash'][:16]}...`")
        st.write(f"- Pages : **{s['num_pages']}**")
        st.write(f"- Fragments texte : **{s['num_text_chunks']}**")
        st.write(f"- Tableaux : **{s['num_tables']}**")
        st.write(f"- Images indexées : **{s['num_images']}**")
        if s["images"]:
            with st.expander("🖼️ Descriptions des images générées"):
                for img in s["images"]:
                    st.markdown(f"**Page {img['page']} — `{img['image_name']}`**")
                    st.caption(img.get("description", ""))

    st.divider()
    st.header("🔧 Contexte Maintenance (MCP)")
    selected_user = st.selectbox("Technicien connecté", ["tech_demo", "supervisor_demo"])
    eq_choice = st.selectbox(
        "Équipement ciblé (optionnel)",
        ["(Aucun)", "panneau_cmd_01", "pompe_a", "compresseur_b"],
    )
    selected_equipment = None if eq_choice == "(Aucun)" else eq_choice


def _render_sources(sources, route=None):
    if route:
        st.caption(f"🔀 Route LangGraph sélectionnée : `{route}`")
    if sources:
        with st.expander("📄 Sources, Tableaux et Schémas retrouvés"):
            for s in sources:
                st.markdown(f"**Page {s['page']}** (`{s['type'].upper()}`) — Score : `{s['score']:.4f}`")
                if s.get("image_path") and os.path.exists(s["image_path"]):
                    st.image(s["image_path"], caption=f"Image page {s['page']}", width=350)
                st.caption(s["text"][:400] + ("..." if len(s["text"]) > 400 else ""))


# ---------------------------------------------------------
# Historique du chat
# ---------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            _render_sources(msg.get("sources", []), msg.get("route"))

# ---------------------------------------------------------
# Validation humaine d'un brouillon de ticket MCP
# ---------------------------------------------------------
if st.session_state.pending_ticket:
    ticket = st.session_state.pending_ticket
    st.warning("⚠️ Validation humaine requise avant création du ticket dans le système MCP")
    st.json(ticket)
    col1, col2 = st.columns(2)
    with col1:
        if st.button("✅ Approuver et créer le ticket via MCP", use_container_width=True):
            created = approve_and_create_ticket(selected_user, ticket)
            st.session_state.pending_ticket = None
            st.success(f"Ticket #{created['id']} créé avec succès (statut : {created['status']}).")
    with col2:
        if st.button("❌ Rejeter le brouillon", use_container_width=True):
            st.session_state.pending_ticket = None
            st.info("Création du ticket annulée.")

# ---------------------------------------------------------
# Saisie utilisateur (texte + image optionnelle) -> Orchestrateur LangGraph
# ---------------------------------------------------------
query_image_file = st.file_uploader(
    "🖼️ Joindre une image à votre question (optionnel, recherche multimodale CLIP)",
    type=["png", "jpg", "jpeg"],
)
query_image_path = None
if query_image_file is not None:
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    query_image_path = os.path.join(UPLOAD_DIR, f"query_{query_image_file.name}")
    with open(query_image_path, "wb") as f:
        f.write(query_image_file.getbuffer())
    st.image(query_image_path, caption="Image jointe à la requête", width=220)

query = st.chat_input("Posez une question technique ou demandez l'historique / un ticket MCP...")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)
        if query_image_path:
            st.image(query_image_path, width=200)

    with st.chat_message("assistant"):
        with st.spinner(f"Orchestration LangGraph + MCP ({OLLAMA_MODEL_NAME})..."):
            orchestrator = build_maintidoc_orchestrator(
                text_store=text_store,
                clip_store=clip_store,
                embed_model=embed_model,
                clip_model=clip_model,
                clip_processor=clip_processor,
                device=device,
                doc_summary=st.session_state.doc_summary,
            )
            result = orchestrator.invoke(
                {
                    "question": query,
                    "user_id": selected_user,
                    "equipment_id": selected_equipment,
                    "image_path": query_image_path,
                    "route": "documentation",
                    "doc_answer": "",
                    "doc_sources": [],
                    "mcp_history": [],
                    "mcp_open_tickets": [],
                    "proposed_ticket": None,
                    "final_answer": "",
                }
            )
            ans = result.get("final_answer", "")
            sources = result.get("doc_sources", [])
            route = result.get("route")
            if result.get("proposed_ticket"):
                st.session_state.pending_ticket = result["proposed_ticket"]

            st.markdown(ans)
            _render_sources(sources, route)

    st.session_state.messages.append(
        {"role": "assistant", "content": ans, "sources": sources, "route": route}
    )
    if result.get("proposed_ticket"):
        st.rerun()
