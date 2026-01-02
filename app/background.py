from app.state import RedisState
from app.config import TOPICS
from datetime import datetime


async def score_message(session_id, text, evaluator):
    """Background task to evaluate and score a user message  and also output structured metadata"""
    state = RedisState(session_id)

    # Evaluate → numeric per-topic scores
    delta, current_scores = await evaluator.evaluate(text)
    # Update Redis (scores + timestamps)

    state.update_scores(delta, {t: 100 for t, cfg in TOPICS.items()})

    # Read current topic scores and timestamps
    scores = state.scores()
    timestamps = state.timestamps()

    max_total = sum(cfg["weight"] for cfg in TOPICS.values())

    raw_total = sum(
        value / 100 * TOPICS[topic]["weight"] for topic, value in scores.items()
    )

    final_score = round((raw_total / max_total) * 100)

    turn_raw_total = sum(
        value / 100 * TOPICS[topic]["weight"] for topic, value in current_scores.items()
    )
    last_turn_final_score = round((turn_raw_total / max_total) * 100)

    # Structured output
    structured_output = {
        "Combined_score": final_score,
        "current_turn_Combined_score": last_turn_final_score,
        "text": text,
        "topics": {
            topic: {
                "score": score,
                "current_turn_score": current_scores.get(topic, 0),
                "confidence": round(score / TOPICS[topic]["weight"], 2),
                "coverage": (
                    "high" if score > 25 else "medium" if score > 15 else "low"
                ),
                "last_updated": timestamps.get(topic),
            }
            for topic, score in scores.items()
        },
        "last_updated": datetime.utcnow().isoformat(),
    }

    # Store metadata separately
    state.store_metadata(structured_output)

    return structured_output
