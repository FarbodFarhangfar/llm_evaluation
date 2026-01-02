from functools import lru_cache
from pydoc_data import topics
from annotated_types import T
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Settings configuration for the FastAPI app
    """

    app_name: str = "My FastAPI App"
    debug: bool = False

    openai_api_key: str = ""
    database_url: str = ""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


@lru_cache
def get_settings() -> Settings:
    """
    Cached so settings are loaded once per process
    """
    return Settings()


SEMANTIC_THRESHOLD = 0.25

# Define evaluation topics
TOPICS = {
    "fruits_vegetables": {
        "weight": 20,
        "keywords": ["fruit", "vegetable", "fiber", "vitamin"],
        "semantic_examples": [
            "eating fruits and vegetables daily",
            "getting fiber from vegetables",
        ],
    },
    "hydration": {
        "weight": 20,
        "keywords": ["water", "hydration", "drink"],
        "semantic_examples": ["drinking enough water", "staying hydrated all day"],
    },
    "balanced_meals": {
        "weight": 20,
        "keywords": ["protein", "carbs", "fats", "balanced"],
        "semantic_examples": [
            "balancing protein carbs and fats",
            "eating balanced meals",
            "including protein in meals",
        ],
    },
    "processed_foods": {
        "weight": 20,
        "keywords": ["processed", "junk food", "sugar", "fast food"],
        "semantic_examples": [
            "avoiding processed foods",
            "reducing sugar intake",
            "fast food is not healthy",
        ],
    },
    "meal_timing": {
        "weight": 20,
        "keywords": ["breakfast", "lunch", "dinner", "snack"],
        "semantic_examples": [
            "time of a meal",
            "eating meals regularly",
            "not skipping meals",
        ],
    },
}

# Prompts
GREETING_PROMPT = f"""
You are a friendly assistant starting a conversation about {TOPICS}
Your goal is to greet the user and naturally encourage them to talk about:
{', '.join(TOPICS.keys())}
Provide a friendly 2-3 sentence greeting.
act as role playing and make sure to ask open ended questions to engage the user in a conversation about these topics.


"""


GENERAL_PROMPT = f"""
you are a friendly and engaging conversational AI assistant. Your goal is to have natural and flowing conversations with users about {TOPICS}.:
Encourage the user to share their thoughts and experiences related to these topics by asking open-ended questions. Provide informative and supportive responses to keep the conversation going around these topics {', '.join(TOPICS.keys())}.
and always be sure to relate your responses back to these topics. but if the user asks something outside of these topics, answer very shortly and politely steer the conversation back .
do not ask many questions at once, keep it back and forth.
"""
