# Qdrant Cloud RAG Sample Knowledge Base

## Overview
This project demonstrates a simple Retrieval-Augmented Generation (RAG) system built with LlamaIndex, Google Gemini, and Qdrant Cloud as external vector storage.

## How External Storage Works
- Documents in the `data/` directory are split into overlapping text chunks.
- Each chunk is converted into a vector embedding using `gemini-embedding-2`.
- Embeddings and chunk text/metadata are stored in a remote Qdrant Cloud collection rather than local JSON files.
- At query time, the system connects directly to the Qdrant collection, retrieves the top matching chunks by cosine similarity, and passes them to `gemini-4-hydrogen` to synthesize a grounded answer.

## Supported File Types
- Markdown (`.md`, `.markdown`)
- Plain text (`.txt`)
- PDF (`.pdf`)
- Word documents (`.docx`)
