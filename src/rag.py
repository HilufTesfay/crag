import faiss
import numpy as np
import nltk
import logging
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from utils.logger import setup_logging

setup_logging("main")
logger=logging.getLogger(__name__)

nltk.download("punkt")
nltk.download("stopwords")
STOPWORDS = set(stopwords.words("english"))


model = SentenceTransformer("all-MiniLM-L6-v2")


def embed(texts):
    logger.info("embeding documents")
    return model.encode(texts, normalize_embeddings=True)


def retrieve(query,documents,index, k=4):
    logger.info("Retriving from documents")
    query_emb = embed([query])
    scores, indices = index.search(query_emb, k)
    retrieved_docs = [documents[i] for i in indices[0]]
    retrieved_scores = scores[0]
    return retrieved_docs, retrieved_scores, query_emb


def avg_similarity(scores):
    return float(np.mean(scores))

def query_term_coverage(query, docs):
    tokens = [
        t.lower() for t in word_tokenize(query)
        if t.isalpha() and t.lower() not in STOPWORDS
    ]
    if not tokens:
        return 0.0

    matches = set()
    for doc in docs:
        doc_tokens = set(word_tokenize(doc.lower()))
        for t in tokens:
            if t in doc_tokens:
                matches.add(t)

    return len(matches) / len(set(tokens))

def document_agreement(docs):
    embs = embed(docs)
    sims = cosine_similarity(embs, embs)
    upper = sims[np.triu_indices(len(docs), k=1)]
    return float(np.mean(upper)) if len(upper) else 1.0


def crag_decision(avg_sim, coverage, agreement):
    if avg_sim >= 0.80 and coverage >= 0.60 and agreement >= 0.70:
        return "STATE A — USE"

    if 0.60 <= avg_sim < 0.80 and coverage >= 0.40:
        return "STATE B — RE-QUERY"

    if avg_sim < 0.60 and coverage < 0.40:
        return "STATE C — EXPAND"

    if avg_sim >= 0.75 and coverage >= 0.50 and agreement < 0.50:
        return "STATE D — ABSTAIN"

    return "UNDECIDED"
