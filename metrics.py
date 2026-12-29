from math import log2


def precision(found, right):
    return len(set(found) & set(right)) / len(found) if found else 0


def recall(found, right):
    return len(set(found) & set(right)) / len(right)


def f1(found, right):
    p, r = precision(found, right), recall(found, right)
    return 2 * p * r / (p + r) if p + r else 0


def mrr(found, right):
    for place, post in enumerate(found, start=1):
        if post in right:
            return 1 / place
    return 0


def ndcg(found, right, k=5):
    points = [1 / log2(place + 1) for place in range(1, k + 1)]
    earned = sum(p for p, post in zip(points, found) if post in right)
    return earned / sum(points[: len(right)])
