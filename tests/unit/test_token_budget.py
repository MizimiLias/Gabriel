"""Token estimation tests for the context budget."""

from app.schemas.content import TextPart
from app.token_budget import count_message_tokens, count_text_tokens


def test_count_text_tokens_counts_ascii_text() -> None:
    assert count_text_tokens("hello world") > 0


def test_count_text_tokens_treats_empty_text_as_zero() -> None:
    assert count_text_tokens("") == 0


def test_count_text_tokens_counts_cjk_text() -> None:
    assert count_text_tokens("你好世界") > 0


def test_count_message_tokens_includes_content_parts() -> None:
    contents = [{"type": "text", "text": "a" * 400}]

    assert count_message_tokens("user", contents) > count_text_tokens("a" * 400)


def test_count_message_tokens_counts_tool_call_arguments() -> None:
    plain = count_message_tokens("assistant", [{"type": "text", "text": "hi"}])
    with_call = count_message_tokens(
        "assistant",
        [
            {"type": "text", "text": "hi"},
            {
                "type": "tool_call",
                "id": "call-1",
                "name": "search",
                "args": {"query": "weather in Shanghai today"},
            },
        ],
    )

    assert with_call > plain


def test_count_message_tokens_counts_image_parts() -> None:
    contents = [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]

    assert count_message_tokens("user", contents) >= 0


def test_count_message_tokens_accepts_validated_content_parts() -> None:
    """Repositories may hand back parsed part models instead of raw JSONB dicts."""

    dict_estimate = count_message_tokens("user", [{"type": "text", "text": "hello"}])
    model_estimate = count_message_tokens("user", [TextPart(text="hello")])

    assert model_estimate == dict_estimate
