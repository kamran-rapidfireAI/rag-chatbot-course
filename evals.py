import json
import sys
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

import metrics
from chatbot import answer
from judge import grade

name, label = sys.argv[1], sys.argv[2]

posts = {}
for line in open("data/posts.jsonl"):
    row = json.loads(line)
    posts[row["id"]] = row["text"]
questions = [json.loads(line) for line in open(f"data/{name}.jsonl")]


def check(item):
    reply, found = answer(item["question"])
    found, right = list(dict.fromkeys(found)), item["right"]
    result = grade(item["question"], [posts[post] for post in right], reply)
    scores = {
        "Precision": metrics.precision(found, right),
        "Recall": metrics.recall(found, right),
        "F1 Score": metrics.f1(found, right),
        "MRR": metrics.mrr(found, right),
        "NDCG@5": metrics.ndcg(found, right),
        "Accuracy": int(result.correct),
    }
    return {**item, "answer": reply, "reason": result.reason, "scores": scores}


with ThreadPoolExecutor(8) as pool:
    results = list(tqdm(pool.map(check, questions), total=len(questions)))

json.dump(results, open(f"data/{name}_{label}.json", "w"), indent=2)
for metric in results[0]["scores"]:
    average = sum(result["scores"][metric] for result in results) / len(results)
    print(f"{metric:10} {average:.3f}")
