import json

from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings

config = json.load(open("config.json"))
embedder = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
store = InMemoryVectorStore.load("data/index.json", embedder)


def search(question):
    return store.search(question, **config["search"])


def find_chunks(question):
    return search(question)[: config["top_n"]]


if __name__ == "__main__":
    for chunk in find_chunks(input("Question: ")):
        print("\nPost", chunk.metadata["post_id"], "-", chunk.page_content[:300])
