import json

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

config = json.load(open("config.json"))

posts = []
for line in open("data/posts.jsonl"):
    row = json.loads(line)
    posts.append(Document(page_content=row["text"], metadata={"post_id": row["id"]}))

splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=config["chunk_size"], chunk_overlap=config["chunk_overlap"]
)
chunks = splitter.split_documents(posts)
print(len(posts), "posts became", len(chunks), "chunks")

embedder = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2", show_progress=True
)
store = InMemoryVectorStore(embedder)
store.add_documents(chunks)
store.dump("data/index.json")
print("Index saved")
