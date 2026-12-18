"""PDF extraction (text, tables, images), CLIP encoding, image captioning, and PGVector indexing via LlamaIndex."""

from __future__ import annotations

import hashlib
import os
import re
import sys
from typing import Any

# Prevent pymupdf.layout / pymupdf4llm from loading onnxruntime if incompatible
sys.modules.setdefault("pymupdf.layout", None)  # type: ignore[arg-type]
sys.modules.setdefault("pymupdf4llm", None)  # type: ignore[arg-type]
import fitz  # PyMuPDF
import psycopg2
import torch
from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.vector_stores.types import VectorStoreQuery
from llama_index.vector_stores.postgres import PGVectorStore
from PIL import Image

from activi_projet.config import (
    BLIP_MODEL_NAME,
    CLIP_EMBED_DIM,
    DB_HOST,
    DB_NAME,
    DB_PASSWORD,
    DB_PORT,
    DB_USER,
    TEXT_EMBED_DIM,
    TEXT_TABLE_NAME,
    CLIP_TABLE_NAME,
)


def encode_clip_text(text: str, clip_model: Any, clip_processor: Any, device: str) -> list[float]:
    """Encode a text query into a normalized 512-d CLIP embedding."""
    inputs = clip_processor(text=[text], return_tensors="pt", padding=True, truncation=True).to(device)
    with torch.no_grad():
        out = clip_model.get_text_features(**inputs)
        feats = out.pooler_output if hasattr(out, "pooler_output") else out
        if hasattr(feats, "last_hidden_state"):
            feats = out[0]
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.squeeze().cpu().tolist()


def encode_clip_image(image_path: str, clip_model: Any, clip_processor: Any, device: str) -> list[float]:
    """Encode an image file into a normalized 512-d CLIP embedding."""
    image = Image.open(image_path).convert("RGB")
    inputs = clip_processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        out = clip_model.get_image_features(**inputs)
        feats = out.pooler_output if hasattr(out, "pooler_output") else out
        if hasattr(feats, "last_hidden_state"):
            feats = out[0]
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.squeeze().cpu().tolist()


def _table_to_markdown(table_data: list[list[Any]]) -> str:
    """Convert a PyMuPDF extracted table (2D list) into a Markdown table string."""
    if not table_data:
        return ""
    cleaned_rows: list[list[str]] = []
    for row in table_data:
        cleaned_rows.append([str(cell).replace("\n", " ").strip() if cell is not None else "" for cell in row])

    header = cleaned_rows[0]
    sep = ["---"] * len(header)
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for row in cleaned_rows[1:]:
        # Pad or trim to match header length
        padded = (row + [""] * len(header))[: len(header)]
        lines.append("| " + " | ".join(padded) + " |")
    return "\n".join(lines)


def extract_pdf_content(pdf_path: str, images_dir: str) -> dict[str, Any]:
    """Extract text, tables, and images from a PDF using PyMuPDF."""
    os.makedirs(images_dir, exist_ok=True)
    doc = fitz.open(pdf_path)
    source_name = os.path.basename(pdf_path)

    extracted_texts: list[dict[str, Any]] = []
    extracted_tables: list[dict[str, Any]] = []
    extracted_images: list[dict[str, Any]] = []
    page_text_map: dict[int, str] = {}

    for page_idx in range(len(doc)):
        page_num = page_idx + 1
        page = doc[page_idx]

        # 1. Text extraction
        page_text = page.get_text("text") or ""
        page_text_map[page_num] = page_text
        if page_text.strip():
            extracted_texts.append(
                {
                    "text": page_text,
                    "page": page_num,
                    "source": source_name,
                    "type": "texte",
                }
            )

        # 2. Table extraction
        try:
            tables_finder = page.find_tables()
            for t_idx, table in enumerate(tables_finder.tables):
                md = _table_to_markdown(table.extract())
                if md.strip():
                    extracted_tables.append(
                        {
                            "text": f"[Tableau - Page {page_num}, Table {t_idx + 1}]\n{md}",
                            "page": page_num,
                            "table_index": t_idx + 1,
                            "source": source_name,
                            "type": "tableau",
                        }
                    )
        except Exception:
            # Some pages or PDFs may not support table detection cleanly
            pass

        # 3. Image extraction
        for img_idx, img_info in enumerate(page.get_images(full=True)):
            xref = img_info[0]
            base_img = doc.extract_image(xref)
            img_ext = base_img.get("ext", "png")
            img_name = f"page_{page_num}_img_{img_idx}.{img_ext}"
            img_full_path = os.path.join(images_dir, img_name)

            with open(img_full_path, "wb") as f:
                f.write(base_img["image"])

            extracted_images.append(
                {
                    "image_path": img_full_path,
                    "image_name": img_name,
                    "page": page_num,
                    "source": source_name,
                    "type": "image",
                }
            )

    num_pages = len(doc)
    doc.close()

    return {
        "source": source_name,
        "num_pages": num_pages,
        "texts": extracted_texts,
        "tables": extracted_tables,
        "images": extracted_images,
        "page_text_map": page_text_map,
    }


def _extract_figure_captions(page_text: str) -> list[str]:
    """Extract Figure/Fig./Schema captions from a page's text."""
    pattern = re.compile(r"(?:Figure|Fig\.|Schéma|Diagram)\s*\d+[:.\s][^\n]{5,200}", re.IGNORECASE)
    return pattern.findall(page_text)


def generate_image_descriptions(
    extracted_images: list[dict[str, Any]],
    page_text_map: dict[int, str],
    device: str = "cpu",
    use_blip: bool = True,
) -> list[dict[str, Any]]:
    """Generate textual descriptions for extracted images using BLIP + page context."""
    blip_model = None
    blip_processor = None

    if use_blip and extracted_images:
        try:
            from transformers import BlipForConditionalGeneration, BlipProcessor

            blip_processor = BlipProcessor.from_pretrained(BLIP_MODEL_NAME)
            blip_model = BlipForConditionalGeneration.from_pretrained(BLIP_MODEL_NAME).to(device)
        except Exception:
            blip_model = None
            blip_processor = None

    for img_data in extracted_images:
        page_num = img_data["page"]
        page_text = page_text_map.get(page_num, "")
        captions = _extract_figure_captions(page_text)

        visual_caption = ""
        if blip_model is not None and blip_processor is not None:
            try:
                raw_image = Image.open(img_data["image_path"]).convert("RGB")
                inputs = blip_processor(raw_image, return_tensors="pt").to(device)
                with torch.no_grad():
                    out = blip_model.generate(**inputs, max_new_tokens=50)
                visual_caption = blip_processor.decode(out[0], skip_special_tokens=True).strip()
            except Exception:
                visual_caption = ""

        parts = [f"Image '{img_data['image_name']}' (Page {page_num}, source: {img_data['source']})."]
        if visual_caption:
            parts.append(f"Description visuelle : {visual_caption}.")
        if captions:
            parts.append("Légendes détectées sur la page : " + " | ".join(captions))
        elif page_text.strip():
            snippet = " ".join(page_text.split())[:300]
            parts.append(f"Contexte de la page : {snippet}...")

        img_data["description"] = " ".join(parts)

    return extracted_images


def get_pgvector_stores() -> tuple[PGVectorStore, PGVectorStore]:
    """Return PGVectorStore instances for text/tables/descriptions (384d) and CLIP images (512d)."""
    text_store = PGVectorStore.from_params(
        database=DB_NAME,
        host=DB_HOST,
        port=DB_PORT,
        user=DB_USER,
        password=DB_PASSWORD,
        table_name=TEXT_TABLE_NAME,
        embed_dim=TEXT_EMBED_DIM,
    )
    clip_store = PGVectorStore.from_params(
        database=DB_NAME,
        host=DB_HOST,
        port=DB_PORT,
        user=DB_USER,
        password=DB_PASSWORD,
        table_name=CLIP_TABLE_NAME,
        embed_dim=CLIP_EMBED_DIM,
    )
    return text_store, clip_store


def reset_pgvector_tables() -> None:
    """Drop existing LlamaIndex PGVector tables so a newly uploaded PDF replaces old vectors."""
    conn = psycopg2.connect(
        dbname=DB_NAME,
        host=DB_HOST,
        port=DB_PORT,
        user=DB_USER,
        password=DB_PASSWORD,
    )
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute(f"DROP TABLE IF EXISTS data_{TEXT_TABLE_NAME};")
        cur.execute(f"DROP TABLE IF EXISTS data_{CLIP_TABLE_NAME};")
    conn.close()


def compute_file_sha256(file_path: str) -> str:
    """Compute the SHA-256 hash of a file to identify and deduplicate indexed PDFs."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def is_document_indexed(doc_hash: str) -> bool:
    """Check whether a PDF with the given SHA-256 hash is already stored in PGVector."""
    conn = psycopg2.connect(
        dbname=DB_NAME,
        host=DB_HOST,
        port=DB_PORT,
        user=DB_USER,
        password=DB_PASSWORD,
    )
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT to_regclass(%s);",
                (f"public.data_{TEXT_TABLE_NAME}",),
            )
            if cur.fetchone()[0] is None:
                return False
            cur.execute(
                f"SELECT 1 FROM data_{TEXT_TABLE_NAME} WHERE metadata_->>'doc_hash' = %s LIMIT 1;",
                (doc_hash,),
            )
            return cur.fetchone() is not None
    finally:
        conn.close()


def search_clip_multimodal(
    clip_store: PGVectorStore,
    clip_model: Any,
    clip_processor: Any,
    device: str,
    query_text: str | None = None,
    query_image_path: str | None = None,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Cosine similarity search in PGVector accepting either a text query or an image query."""
    if query_image_path and os.path.exists(query_image_path):
        query_emb = encode_clip_image(query_image_path, clip_model, clip_processor, device)
    elif query_text:
        query_emb = encode_clip_text(query_text, clip_model, clip_processor, device)
    else:
        return []

    q_obj = VectorStoreQuery(query_embedding=query_emb, similarity_top_k=top_k, mode="default")
    result = clip_store.query(q_obj)
    matches: list[dict[str, Any]] = []
    for node, score in zip(result.nodes, result.similarities):
        meta = node.metadata or {}
        matches.append(
            {
                "page": meta.get("page", "?"),
                "type": meta.get("type", "image"),
                "score": float(score),
                "image_name": meta.get("image_name", ""),
                "image_path": meta.get("image_path"),
                "description": meta.get("description") or node.get_text(),
            }
        )
    return matches


def index_pdf_document(
    pdf_path: str,
    images_dir: str,
    embed_model: Any,
    clip_model: Any,
    clip_processor: Any,
    device: str,
    reset_tables: bool = True,
    use_blip: bool = True,
    force_reindex: bool = False,
) -> dict[str, Any]:
    """Full ingestion pipeline: SHA-256 check, extract text/tables/images, describe images, and index in PGVector."""
    doc_hash = compute_file_sha256(pdf_path)

    if not force_reindex and is_document_indexed(doc_hash):
        extracted = extract_pdf_content(pdf_path, images_dir)
        return {
            "source": extracted["source"],
            "doc_hash": doc_hash,
            "already_indexed": True,
            "num_pages": extracted["num_pages"],
            "num_text_chunks": 0,
            "num_tables": len(extracted["tables"]),
            "num_images": len(extracted["images"]),
            "images": extracted["images"],
            "tables": extracted["tables"],
        }

    if reset_tables:
        reset_pgvector_tables()

    extracted = extract_pdf_content(pdf_path, images_dir)
    images_with_desc = generate_image_descriptions(
        extracted["images"],
        extracted["page_text_map"],
        device=device,
        use_blip=use_blip,
    )

    text_store, clip_store = get_pgvector_stores()

    # 1. Index text chunks, tables, and image textual descriptions in text_store (384d)
    splitter = SentenceSplitter(chunk_size=512, chunk_overlap=64)
    raw_text_docs = [
        Document(
            text=item["text"],
            metadata={
                "page": item["page"],
                "source": item["source"],
                "type": "texte",
                "doc_hash": doc_hash,
            },
        )
        for item in extracted["texts"]
    ]
    text_nodes = splitter.get_nodes_from_documents(raw_text_docs)

    table_docs = [
        Document(
            text=tbl["text"],
            metadata={
                "page": tbl["page"],
                "source": tbl["source"],
                "type": "tableau",
                "table_index": tbl["table_index"],
                "doc_hash": doc_hash,
            },
        )
        for tbl in extracted["tables"]
    ]

    img_desc_docs = [
        Document(
            text=img["description"],
            metadata={
                "page": img["page"],
                "source": img["source"],
                "type": "image_description",
                "image_path": img["image_path"],
                "image_name": img["image_name"],
                "doc_hash": doc_hash,
            },
        )
        for img in images_with_desc
    ]

    all_text_nodes = text_nodes + table_docs + img_desc_docs
    if all_text_nodes:
        text_storage = StorageContext.from_defaults(vector_store=text_store)
        VectorStoreIndex(
            nodes=all_text_nodes,
            storage_context=text_storage,
            embed_model=embed_model,
        )

    # 2. Index images with CLIP 512d embeddings in clip_store
    clip_nodes: list[Document] = []
    for img in images_with_desc:
        vec = encode_clip_image(img["image_path"], clip_model, clip_processor, device)
        clip_nodes.append(
            Document(
                text=img["description"],
                embedding=vec,
                metadata={
                    "page": img["page"],
                    "source": img["source"],
                    "type": "image",
                    "image_path": img["image_path"],
                    "image_name": img["image_name"],
                    "description": img["description"],
                    "doc_hash": doc_hash,
                },
            )
        )

    if clip_nodes:
        clip_store.add(clip_nodes)

    return {
        "source": extracted["source"],
        "doc_hash": doc_hash,
        "already_indexed": False,
        "num_pages": extracted["num_pages"],
        "num_text_chunks": len(text_nodes),
        "num_tables": len(table_docs),
        "num_images": len(clip_nodes),
        "images": images_with_desc,
        "tables": extracted["tables"],
    }
