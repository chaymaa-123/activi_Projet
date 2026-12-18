"""Interface Streamlit pour MaintiDoc : RAG Multimodal Agentique (LlamaIndex + PGVector + CLIP + Qwen/Ollama + LangChain)."""

import os
import streamlit as st
import torch
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from transformers import CLIPModel, CLIPProcessor

from activi_projet.agent import run_agentic_rag
from activi_projet.config import (
    CLIP_MODEL_NAME,
    DEFAULT_PDF,
    IMAGES_DIR,
    OLLAMA_MODEL_NAME,
    TEXT_EMBED_MODEL,
    UPLOAD_DIR,
)
from activi_projet.ingestion import get_pgvector_stores, index_pdf_document

st.set_page_config(
    page_title="MaintiDoc - RAG Multimodal Agentique",
    page_icon="🛠️",
    layout="wide",
)

st.title("🛠️ MaintiDoc : Assistant Technique Multimodal Agentique")
st.markdown(
    "Extraction **LlamaIndex** (texte, tableaux, images) · Embeddings **HuggingFace & CLIP** · "
    "Stockage **PGVector** · Orchestration **LangChain** · LLM **Qwen 2.5 (Ollama)**"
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

# ---------------------------------------------------------
# Barre latérale : Chargement et indexation du PDF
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
                # Refresh PGVectorStore handles after table reset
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

# ---------------------------------------------------------
# Affichage de l'historique du chat
# ---------------------------------------------------------
def _render_sources_and_trace(sources, trace):
    if trace:
        with st.expander("🔧 Outils sélectionnés par l'Agent LangChain"):
            for step in trace:
                st.markdown(f"- **`{step['tool']}`** — args : `{step['args']}`")
    if sources:
        with st.expander("📄 Sources, Tableaux et Schémas retrouvés"):
            for s in sources:
                st.markdown(f"**Page {s['page']}** (`{s['type'].upper()}`) — Score : `{s['score']:.4f}`")
                if s.get("image_path") and os.path.exists(s["image_path"]):
                    st.image(s["image_path"], caption=f"Image page {s['page']}", width=350)
                st.caption(s["text"][:400] + ("..." if len(s["text"]) > 400 else ""))


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            _render_sources_and_trace(msg.get("sources", []), msg.get("trace", []))

# ---------------------------------------------------------
# Saisie utilisateur (texte + image optionnelle) et exécution LangGraph ReAct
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

query = st.chat_input("Posez une question technique (texte, tableau ou schéma)...")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)
        if query_image_path:
            st.image(query_image_path, width=200)

    with st.chat_message("assistant"):
        with st.spinner(f"Orchestration agentique LangGraph ReAct ({OLLAMA_MODEL_NAME})..."):
            ans, sources, trace = run_agentic_rag(
                user_question=query,
                text_store=text_store,
                clip_store=clip_store,
                embed_model=embed_model,
                clip_model=clip_model,
                clip_processor=clip_processor,
                device=device,
                doc_summary=st.session_state.doc_summary,
                chat_history=st.session_state.messages[:-1],
                query_image_path=query_image_path,
            )
            st.markdown(ans)
            _render_sources_and_trace(sources, trace)

    st.session_state.messages.append(
        {"role": "assistant", "content": ans, "sources": sources, "trace": trace}
    )
