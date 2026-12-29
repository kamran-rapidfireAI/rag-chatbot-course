from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from prompt import QUESTION, RULES
from rerank import config, find_chunks

prompt = ChatPromptTemplate([("system", RULES), ("human", QUESTION)])
model = ChatOpenAI(model=config["model"], max_tokens=config["max_tokens"])
chain = prompt | model


def answer(question):
    chunks = find_chunks(question)
    posts = "\n\n".join(chunk.page_content for chunk in chunks)
    reply = chain.invoke({"posts": posts, "question": question})
    return reply.text, [chunk.metadata["post_id"] for chunk in chunks]


if __name__ == "__main__":
    while True:
        question = input("\nYou: ")
        if not question:
            break
        reply, sources = answer(question)
        print("\nBot:", reply)
        print("Sources:", ", ".join(sources))
