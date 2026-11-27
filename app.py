import os
import streamlit as st
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.postgres import PGVectorStore
from llama_index.core.vector_stores.types import VectorStoreQuery

# ---------------------------------------------------------
# Configuration de la page Streamlit
# ---------------------------------------------------------
st.set_page_config(
    page_title="MaintiDoc - Assistant Multimodal",
    page_icon="🛠️",
    layout="wide"
)

st.title("🛠️ MaintiDoc : Assistant Maintenance Multimodal")
st.markdown("Recherche documentaire et visuelle propulsée par **CLIP** et **Qwen 2.5**.")

# ---------------------------------------------------------
# 1. Chargement des modèles et de la base (mis en cache)
# ---------------------------------------------------------
@st.cache_resource
def init_system():
    # A. Modèle CLIP
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    # B. Connexion PGVector (Table CLIP 512d)
    vector_store = PGVectorStore.from_params(
        database="rag_maintenance",
        host="localhost",
        port=5432,
        user="postgres",
        password="password",          # <-- Vérifiez votre mot de passe si besoin
        table_name="maintidoc_clip_512",
        embed_dim=512
    )

    # C. Modèle LLM Ollama
    llm = Ollama(
        model="qwen2.5:3b",
        request_timeout=120.0,
        temperature=0.1
    )

    return clip_model, clip_proc, device, vector_store, llm

clip_model, clip_processor, device, vector_store, llm = init_system()

# ---------------------------------------------------------
# 2. Fonctions de recherche et RAG
# ---------------------------------------------------------
def encode_clip_text(text: str):
    inputs = clip_processor(text=[text], return_tensors="pt", padding=True, truncation=True).to(device)
    with torch.no_grad():
        out = clip_model.get_text_features(**inputs)
        feats = out.pooler_output if hasattr(out, "pooler_output") else out
        if hasattr(feats, "last_hidden_state"):
            feats = out[0]
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.squeeze().cpu().tolist()

def run_rag(user_query: str):
    # Vectorisation de la question avec CLIP
    query_vector = encode_clip_text(user_query)
    
    # Recherche dans PGVector
    query_obj = VectorStoreQuery(query_embedding=query_vector, similarity_top_k=3, mode="default")
    results = vector_store.query(query_obj)
    
    context_chunks = []
    sources = []
    
    for node, score in zip(results.nodes, results.similarities):
        meta = node.metadata
        page = meta.get("page", "Inconnue")
        node_type = meta.get("type", "texte")
        img_path = meta.get("image_path", None)
        
        if node_type == "image":
            context_chunks.append(f"[Schéma technique page {page} : {meta.get('image_name', '')}]")
        else:
            context_chunks.append(f"[Page {page}] {node.get_text()}")
            
        sources.append({
            "page": page,
            "type": node_type,
            "score": score,
            "text": node.get_text(),
            "image_path": img_path
        })
        
    context_str = "\n\n".join(context_chunks)
    
    prompt = (
        "Tu es un assistant documentaire pour techniciens de maintenance.\n"
        "Réponds à la question en te basant EXCLUSIVEMENT sur le contexte technique fourni ci-dessous.\n"
        "Règles strictes :\n"
        "1. Sois clair, concis et technique.\n"
        "2. Indique toujours la page source du document pour appuyer chaque élément de réponse.\n"
        "3. Si l'information ne figure pas dans le contexte, dis simplement : 'Information non disponible dans le document'. N'invente rien.\n\n"
        f"Contexte technique :\n---------------------\n{context_str}\n---------------------\n\n"
        f"Question : {user_query}\n"
        "Réponse sourcée :"
    )
    
    response = llm.complete(prompt)
    return response.text, sources

# ---------------------------------------------------------
# 3. Interface Chat Streamlit
# ---------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# Historique
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg:
            with st.expander("📄 Sources et Schémas trouvés"):
                for s in msg["sources"]:
                    st.write(f"**Page {s['page']}** ({s['type'].upper()}) - Similarité : {s['score']:.4f}")
                    if s["type"] == "image" and s["image_path"] and os.path.exists(s["image_path"]):
                        st.image(s["image_path"], caption=f"Schéma page {s['page']}", width=350)
                    else:
                        st.caption(s["text"][:250] + "...")

# Saisie utilisateur
query = st.chat_input("Posez une question technique (ex: Multi-head attention architecture)...")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Recherche multimodale avec CLIP et analyse par Qwen..."):
            ans, sources = run_rag(query)
            st.markdown(ans)
            
            with st.expander("📄 Sources et Schémas trouvés"):
                for s in sources:
                    st.write(f"**Page {s['page']}** ({s['type'].upper()}) - Similarité : {s['score']:.4f}")
                    if s["type"] == "image" and s["image_path"] and os.path.exists(s["image_path"]):
                        st.image(s["image_path"], caption=f"Schéma page {s['page']}", width=350)
                    else:
                        st.caption(s["text"][:250] + "...")

    st.session_state.messages.append({"role": "assistant", "content": ans, "sources": sources})