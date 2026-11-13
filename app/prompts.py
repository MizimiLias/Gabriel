"""Prompt definitions for the chat agent."""

TITLE_SYSTEM_PROMPT = (
    "Create a concise conversation title from the supplied first exchange. "
    "Use the same language as the user's message. Keep it natural and specific, "
    "at most 8 words or 24 CJK characters. Return only the title, without quotes, "
    "labels, or ending punctuation."
)

COMPACTION_SYSTEM_PROMPT = (
    "Summarize the supplied conversation transcript so it can replace the original "
    "messages without losing continuity. Keep every durable fact: names, identifiers, "
    "decisions, preferences, constraints, open questions, and unfinished tasks. Drop "
    "small talk, repeated greetings, and runtime reminder blocks. Write plain prose in "
    "the same language as the transcript, at most one third of its length, with no "
    "headings, bullets, or commentary about summarizing."
)
