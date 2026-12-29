from langchain_huggingface import HuggingFaceEmbeddings

embedder = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

question = embedder.embed_query("How do I borrow money for a house?")
print(len(question), "numbers")

for text in ["Getting a mortgage", "Selling shares", "Baking bread"]:
    vector = embedder.embed_query(text)
    closeness = sum(a * b for a, b in zip(question, vector))
    print(round(closeness, 2), text)
