from app.config import TOPICS
from .keyword import keyword_score
from .semantic import semantic_score
from ..config import SEMANTIC_THRESHOLD
from ..llm.llm_final_check import llm_validate_relevance_dict

import numpy as np
from datetime import datetime

from fastapi.concurrency import run_in_threadpool
from ..logging import logger


class EvaluationEngine:
    """main evaluation engine class"""

    def __init__(self, embedder):
        self.embedder = embedder
        self.topic_embeddings = {}
        self.topic_state: dict[str, dict] = {}

    async def prepare(self):
        logger.info("Preparing Evaluation Engine topic embeddings...")
        for topic, cfg in TOPICS.items():
            self.topic_embeddings[topic] = (
                await run_in_threadpool(
                    self.embedder.embed,
                    cfg["semantic_examples"],
                    is_query=False,
                )
            )[0]

    async def _sharpen_score(self, score, factor: float = 1.2) -> float:
        """
        Exponentially amplify differences, clamp to [0,1]
        """
        score = max(0.0, min(score, 1.0))
        score = score**factor
        return max(0.0, min(score, 1.0))

    async def evaluate(self, text):
        """
        Evaluate a single user message.
        Returns per-topic numeric scores (0-20) for Redis update.
        """
        text = text.lower()

        # running huggingface embedding in threadpool as async
        user_emb = (
            await run_in_threadpool(self.embedder.embed, [text], is_query=True)
        )[0]

        delta = {}
        turn_values = {}

        topics_list = list(TOPICS.keys())

        # Call LLM once for all topics
        relevance_multipliers = await llm_validate_relevance_dict(text, topics_list)

        logger.info(f"Relevance multipliers: {relevance_multipliers}")
        for topic, cfg in TOPICS.items():
            # Get previous state
            prev_state = self.topic_state.get(topic, {})
            prev_score = prev_state.get("score", 0.0)
            evidence = prev_state.get("evidence", 0)

            # Calculate keyword and semantic scores
            kw_score_val = keyword_score(text, cfg["keywords"], cfg["weight"])

            # Calculate semantic score
            sem_score_val = semantic_score(
                user_emb, self.topic_embeddings[topic], cfg["weight"]
            )

            # Adjust semantic score based on threshold
            if sem_score_val >= SEMANTIC_THRESHOLD:

                sem_score_val = (sem_score_val - SEMANTIC_THRESHOLD) / (
                    1.0 - SEMANTIC_THRESHOLD
                )
            else:
                sem_score_val = sem_score_val * 0.3 / SEMANTIC_THRESHOLD

            # Combine scores with weights and interaction term
            turn_score = sem_score_val * 0.7 + kw_score_val * 0.3
            turn_score += 0.1 * sem_score_val * kw_score_val
            turn_score = min(turn_score, 1.0)

            # Apply relevance multiplier from LLM
            turn_score *= relevance_multipliers.get(topic, 1.0)
            turn_score = min(turn_score, 1.0)

            # Sharpen the turn score to emphasize differences
            turn_score = await self._sharpen_score(turn_score, factor=1.5)

            # Store turn value for output
            turn_values[topic] = round(turn_score * 100)

            # Update overall score with relevance and decay
            relevance = relevance_multipliers.get(topic, 1.0)
            decay = 0.1

            # Calculate updated score
            updated_score = (
                prev_score
                + (turn_score * relevance * (1 - prev_score))
                - (decay * (1 - relevance) * prev_score)
            )

            updated_score = max(0.0, min(updated_score, 1.0))

            # Update evidence count
            if turn_score > 0.3:
                evidence += 1

            self.topic_state[topic] = {
                "score": updated_score,
                "evidence": evidence,
                "last_updated": datetime.utcnow().isoformat(),
            }

            # Convert to 0-100 integer for Redis
            delta[topic] = round(updated_score * 100)
        return delta, turn_values
