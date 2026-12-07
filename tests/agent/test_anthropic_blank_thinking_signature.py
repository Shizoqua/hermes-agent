"""A whitespace-only thinking signature is not a signature (#163719).

Anthropic rejects it with HTTP 400 "Invalid signature in thinking block", so on the native route the
converter must demote such a block like an unsigned one instead of replaying it as signed.
"""

from __future__ import annotations

import pytest

from agent.anthropic_message_convert import convert_messages_to_anthropic

ANTHROPIC = "https://api.anthropic.com"
MODEL = "claude-sonnet-4-6"


def _assistant_blocks(block):
    messages = [
        {"role": "user", "content": "Plan it"},
        {"role": "assistant", "content": "Here is the plan.", "anthropic_content_blocks": [
            block, {"type": "text", "text": "Here is the plan."}]},
        {"role": "user", "content": "Continue"},
    ]
    _, wire = convert_messages_to_anthropic(messages, base_url=ANTHROPIC, model=MODEL)
    return next(m for m in wire if m["role"] == "assistant")["content"]


@pytest.mark.parametrize("signature", [" ", "   ", "\n\t "])
def test_blank_signature_thinking_is_demoted_not_replayed(signature):
    content = _assistant_blocks({"type": "thinking", "thinking": "Drafting the response plan.", "signature": signature})
    assert not [b for b in content if b.get("type") == "thinking"]
    assert {"type": "text", "text": "Drafting the response plan."} in content


@pytest.mark.parametrize("data", [" ", "\n"])
def test_blank_redacted_thinking_is_dropped(data):
    content = _assistant_blocks({"type": "redacted_thinking", "data": data})
    assert not [b for b in content if b.get("type") == "redacted_thinking"]


def test_real_signature_still_replays_verbatim():
    block = {"type": "thinking", "thinking": "Drafting the response plan.", "signature": "sig_abc"}
    assert _assistant_blocks(dict(block))[0] == block


def test_padded_real_signature_is_kept_unchanged():
    # Only all-blank values are refused; a real signature is never trimmed or rewritten.
    block = {"type": "thinking", "thinking": "Drafting the response plan.", "signature": " sig_abc "}
    assert _assistant_blocks(dict(block))[0] == block


def test_blank_signature_from_reasoning_details_is_demoted():
    # The other store: a turn whose thinking was kept only in reasoning_details.
    messages = [
        {"role": "user", "content": "Plan it"},
        {"role": "assistant", "content": "Here is the plan.", "reasoning": "Drafting the response plan.",
         "reasoning_details": [{"type": "thinking", "thinking": "Drafting the response plan.", "signature": "   "}]},
        {"role": "user", "content": "Continue"},
    ]
    _, wire = convert_messages_to_anthropic(messages, base_url=ANTHROPIC, model=MODEL)
    content = next(m for m in wire if m["role"] == "assistant")["content"]
    assert not [b for b in content if b.get("type") == "thinking"]
