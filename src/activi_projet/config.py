"""Configuration constants for the MaintiDoc Multimodal Agentic RAG system."""

import os

DB_NAME = os.getenv("PG_DB", "rag_maintenance")
DB_HOST = os.getenv("PG_HOST", "localhost")
DB_PORT = int(os.getenv("PG_PORT", "5433"))
DB_USER = os.getenv("PG_USER", "postgres")
DB_PASSWORD = os.getenv("PG_PASSWORD", "postgres")

TEXT_TABLE_NAME = "maintidoc_docs_384"
CLIP_TABLE_NAME = "maintidoc_clip_512"

TEXT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
TEXT_EMBED_DIM = 384

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
CLIP_EMBED_DIM = 512

BLIP_MODEL_NAME = "Salesforce/blip-image-captioning-base"
OLLAMA_MODEL_NAME = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

IMAGES_DIR = "extracted_images"
UPLOAD_DIR = "uploaded_pdfs"
DEFAULT_PDF = "attention is all you need.pdf"
