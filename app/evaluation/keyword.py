def keyword_score(text: str, keywords: list[str], weight: int) -> float:
    """keyword matching score"""
    count = sum(1 for k in keywords if k in text.lower())
    return min(1.0, count / len(keywords))  # returns 0..1 proportional
