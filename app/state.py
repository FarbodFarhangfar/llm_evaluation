import json
import redis
from typing import Dict, List
from datetime import datetime


redis_client = redis.Redis(host="redis", port=6379, decode_responses=True)


class RedisState:
    """initialize Redis state for a session"""

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.ttl = 3600  # 1 hour
        self.key_scores = f"session:{self.session_id}:scores"
        self.key_timestamps = f"session:{self.session_id}:scores_updated"

    def append(self, role: str, content: str):
        redis_client.rpush(
            f"session:{self.session_id}:history",
            json.dumps({"role": role, "content": content}),
        )

    def history(self) -> List[Dict]:
        """history of messages as list of dicts"""
        return [
            json.loads(x)
            for x in redis_client.lrange(f"session:{self.session_id}:history", 0, -1)
        ]

    def update_scores(self, delta: Dict[str, int], caps: Dict[str, int]):
        """
        Safely update Redis scores and timestamps, enforcing caps.
        """
        now = datetime.utcnow().isoformat()
        pipe = redis_client.pipeline(transaction=True)

        # Increment scores and update timestamps
        for topic, value in delta.items():

            if topic not in caps:

                continue
            pipe.hset(self.key_scores, topic, value)
            pipe.hset(self.key_timestamps, topic, now)
        pipe.execute()

        # Enforce caps
        pipe = redis_client.pipeline(transaction=True)
        for topic, cap in caps.items():
            current = int(redis_client.hget(self.key_scores, topic) or 0)
            if current > cap:
                pipe.hset(self.key_scores, topic, cap)
        pipe.execute()

        # Set TTLs
        redis_client.expire(self.key_scores, self.ttl)
        redis_client.expire(self.key_timestamps, self.ttl)

    def scores(self) -> Dict[str, int]:
        """get current scores as dict"""
        raw = redis_client.hgetall(self.key_scores)
        return {topic: int(score) for topic, score in raw.items()}

    def timestamps(self) -> Dict[str, str]:
        return redis_client.hgetall(self.key_timestamps)

    def store_metadata(self, metadata: dict):
        """set metadata as a JSON blob in Redis"""
        key = f"session:{self.session_id}:evaluation"
        json_data = json.dumps(metadata)
        redis_client.set(key, json_data, ex=self.ttl)

    def get_metadata(self):
        """get metadata JSON blob from Redis"""
        raw = redis_client.get(f"session:{self.session_id}:evaluation")
        return json.loads(raw) if raw else None
