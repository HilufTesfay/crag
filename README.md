# crag

> Retrieval-Augmented Generation core routines for document embedding and intelligent retrieval

## Overview

**crag** is a project utilizing modern NLP and embedding techniques for fast, intelligent document retrieval. The repository demonstrates how to embed textual documents, index them with FAISS, and apply various retrieval and ranking operations.

## Features

- **Document Embedding:** Uses `sentence_transformers` to convert documents into dense vector representations.
- **Similarity Search:** Leverages FAISS for fast document similarity queries.
- **Retrieval Functions:** Includes tools for ranking, coverage analysis, and decision routines.
- **Experiment Tracking:** Integrated logging utilities for tracking workflow execution.

## Repository Structure

- `nobook/main.ipynb`: Main Jupyter notebook demonstrating usage and core workflows.
- `src/rag.py`: The main RAG routines (functions: embed, retrieve, avg_similarity, query_term_coverage, document_agreement, crag_decision).
- `src/utils/logger.py`: Helper functions for logging and experiment tracking.

## Usage

1. Clone the repository:
    ```bash
    git clone https://github.com/HilufTesfay/crag.git
    cd crag
    ```

2. Open `nobook/main.ipynb` in Jupyter Notebook.

3. The notebook provides examples of:
    - Embedding a list of documents
    - Indexing with FAISS
    - Running retrieval and similarity checks

4. Make sure you have the required dependencies:

    ```bash
    pip install sentence-transformers faiss-cpu nltk
    ```

5. NLTK data downloads are handled in the notebook.

## Example Workflow

```python
from src.rag import embed, retrieve

documents = ["Lions are mammals...", "Lions live in prides...", ...]
doc_embeddings = embed(documents)
dimension = doc_embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(doc_embeddings)
```

## Contributing

Contributions and questions are welcome! Please use [issues](https://github.com/HilufTesfay/crag/issues).

---

*Generated README based on the code structure. Please update further for your specific project details and goals.*
