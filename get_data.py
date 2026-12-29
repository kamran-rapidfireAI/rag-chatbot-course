import json
import random
from pathlib import Path

from datasets import load_dataset

random.seed(42)
Path("data").mkdir(exist_ok=True)

corpus = load_dataset("BeIR/fiqa", "corpus", split="corpus")
queries = load_dataset("BeIR/fiqa", "queries", split="queries")
posts = {row["_id"]: row["text"] for row in corpus if row["text"].strip()}
questions = {row["_id"]: row["text"] for row in queries}


def load_answers(split):
    answers = {}
    for row in load_dataset("BeIR/fiqa-qrels", split=split):
        post_id = str(row["corpus-id"])
        if post_id in posts:
            answers.setdefault(str(row["query-id"]), []).append(post_id)
    return answers


def save(name, rows):
    with open(f"data/{name}.jsonl", "w") as file:
        for row in rows:
            file.write(json.dumps(row) + "\n")


train = load_answers("train")
test = load_answers("test")
chosen = random.sample(sorted(train), 256)

practice = [{"id": q, "question": questions[q], "right": train[q]} for q in chosen]
exam = [{"id": q, "question": questions[q], "right": test[q]} for q in test]

keep = {post for item in practice + exam for post in item["right"]}
others = {post for right in train.values() for post in right} - keep
keep |= set(random.sample(sorted(others), 5000 - len(keep)))

save("posts", [{"id": post, "text": posts[post]} for post in sorted(keep)])
save("practice", practice)
save("exam", exam)
print(len(keep), "posts,", len(practice), "practice and", len(exam), "exam questions")
