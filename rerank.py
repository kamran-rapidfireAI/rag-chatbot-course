from sentence_transformers import CrossEncoder

from search import config, search

reranker = CrossEncoder(config.get("reranker", "cross-encoder/ms-marco-MiniLM-L6-v2"))


def find_chunks(question):
    chunks = search(question)
    scores = reranker.predict([(question, chunk.page_content) for chunk in chunks])
    ranked = sorted(zip(scores, chunks), key=lambda pair: pair[0], reverse=True)
    return [chunk for score, chunk in ranked[: config["top_n"]]]
