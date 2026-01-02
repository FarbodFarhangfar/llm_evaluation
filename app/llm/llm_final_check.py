from openai import OpenAI
from ..api import router


async def llm_validate_relevance_dict(text: str, topics: list[str]) -> dict[str, float]:
    """
    Ask the LLM to evaluate relevance for multiple topics at once.
    Returns a dict: {topic_name: multiplier}, multiplier can <1 or >1.
    """
    topic_list_str = ", ".join(topics)
    prompt = f"""
You are an assistant that evaluates a short user message for multiple topics.
Message: "{text}"
Topics: {topic_list_str}
The output should be a JSON object.

For each topic, provide a multiplier number:
- 1.0 = baseline relevance
- >1.0 = highly relevant, boost score
- <1.0 = not relevant, reduce score

make the numbers bigger for topics that are clearly relevant to the message, and smaller for those that are not relevant.

Return only a JSON object with topic names as keys and multipliers as values.
Example:
{{"...": 1.3, "...": 0.8, "...": 1.0}}
"""
    response = await router.llm.generate(messages=[{"role": "user", "content": prompt}])

    try:
        import json

        val = response.strip()
        multipliers_dict = json.loads(val)
        # clamp multipliers to reasonable range
        return {k: max(0, min(v, 2)) for k, v in multipliers_dict.items()}
    except Exception:
        # fail-safe: all multipliers = 1.0
        return {topic: 1.0 for topic in topics}
