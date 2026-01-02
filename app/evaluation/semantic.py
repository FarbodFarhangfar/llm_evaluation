import numpy as np


def semantic_score(user_emb: np.ndarray, topic_emb: np.ndarray, weight: int) -> float:
    """cosine similarity"""
    user_norm = np.linalg.norm(user_emb)
    topic_norm = np.linalg.norm(topic_emb)
    if user_norm == 0 or topic_norm == 0:
        return 0.0
    sim = np.dot(user_emb, topic_emb) / (user_norm * topic_norm)
    return max(0.0, min(sim, 1.0))
