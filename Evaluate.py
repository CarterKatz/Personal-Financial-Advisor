from typing import Any


def _get_field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _response_text(response: Any) -> str:
    message = _get_field(response, "message")
    if message is not None:
        content = _get_field(message, "content")
        if isinstance(content, str):
            return content

    choices = _get_field(response, "choices")
    if isinstance(choices, list) and choices:
        choice_message = _get_field(choices[0], "message")
        content = _get_field(choice_message, "content", "")
        if isinstance(content, str):
            return content

    content = _get_field(response, "content", "")
    return content if isinstance(content, str) else ""


def _count_tokens_from_usage(response: Any) -> tuple[int, int, int]:
    usage = _get_field(response, "usage")
    if usage is None:
        usage = _get_field(response, "usage_metadata")
    if usage is None:
        return 0, 0, 0

    prompt = _get_field(usage, "prompt_tokens")
    if prompt is None:
        prompt = _get_field(usage, "input_tokens", 0)

    completion = _get_field(usage, "completion_tokens")
    if completion is None:
        completion = _get_field(usage, "output_tokens", 0)

    total = _get_field(usage, "total_tokens")
    if total is None:
        total = (prompt or 0) + (completion or 0)

    return int(prompt or 0), int(completion or 0), int(total or 0)


def Efficiency(
    response: Any,
    elapsed_seconds: float | None = None,
) -> dict[str, int | float]:
    """Return token usage, generation time, and response length."""
    responses = list(response) if isinstance(response, (list, tuple)) else [response]

    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    generation_seconds = 0.0
    response_parts: list[str] = []

    for item in responses:
        if item is None:
            continue

        prompt, completion, total = _count_tokens_from_usage(item)
        ollama_prompt = _get_field(item, "prompt_eval_count")
        ollama_completion = _get_field(item, "eval_count")
        if ollama_prompt is not None or ollama_completion is not None:
            prompt += int(ollama_prompt or 0)
            completion += int(ollama_completion or 0)
            total = prompt + completion

        prompt_tokens += prompt
        completion_tokens += completion
        total_tokens += total

        eval_duration = _get_field(item, "eval_duration")
        if isinstance(eval_duration, (int, float)) and eval_duration > 0:
            generation_seconds += eval_duration / 1_000_000_000
        else:
            total_duration = _get_field(item, "total_duration")
            if isinstance(total_duration, (int, float)) and total_duration > 0:
                generation_seconds += total_duration / 1_000_000_000

        text = _response_text(item)
        if text:
            response_parts.append(text)

    if elapsed_seconds is not None and generation_seconds == 0:
        generation_seconds = float(elapsed_seconds)

    combined_response = "\n".join(response_parts)
    words = combined_response.split()
    characters = len(combined_response)

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "generation_time_seconds": round(generation_seconds, 6),
        "response_length_words": len(words),
        "response_length_characters": characters,
    }


def Insight_recall() -> dict[str, str]:
    """Return the planted insights used during evaluation."""
    return {
        "forgotten_subscription": "FitPulse Gym charges $49.99 on the 14th every month.",
        "weekend_delivery_spikes": "Most food-delivery orders occur Friday through Sunday.",
        "coffee_trend": "Coffee spending and visit frequency increase over time.",
        "paycheck_crypto_spending": "Exactly 30% of each paycheck goes to CoinBridge Exchange.",
        "electric_bill_jump": "The electric bill rises and remains elevated.",
        "duplicate_charge": "Ace Auto Parts is charged twice on August 19.",
        "overdraft_fees": "Three $35 overdraft fees occur during cash-flow gaps.",
    }


def Hallucination_rate() -> float:
    """Placeholder for hallucination evaluation."""
    return 0.0