from langchain_openai import ChatOpenAI
from pydantic import BaseModel

TASK = """Question: {question}

Posts that answer the question well:
{posts}

Answer to grade:
{answer}

Is the answer to grade correct? It must address the question, agree with at least
one post on the main point, and contradict none. Refusing to answer is not correct."""


class Grade(BaseModel):
    reason: str
    correct: bool


judge = ChatOpenAI(model="gpt-5.4-mini").with_structured_output(Grade)


def grade(question, posts, answer):
    text = TASK.format(question=question, posts="\n---\n".join(posts), answer=answer)
    return judge.invoke(text)
