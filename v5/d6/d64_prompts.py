#!/usr/bin/env python3
"""Frozen D6.4 prompt builders for Direct, Structured Answer, and Structured Execution."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from run_chartqapro_eval import prompt_for as qpro_official_prompt_for  # noqa: E402

DIRECT_NATIVE_SUFFIX = "Answer the question using the chart."
P2_PATH = ROOT / "v4/prompts/v3/P2.txt"
P2_TEMPLATE = P2_PATH.read_text()
assert "{question}" in P2_TEMPLATE


def build_chartqa_direct_prompt(record):
    return f"{record['question']}\n{DIRECT_NATIVE_SUFFIX}"


def build_chartqa_p2_prompt(record):
    return P2_TEMPLATE.replace("{question}", str(record["question"]))


def qpro_structured_context(record):
    parts = []
    paragraph = str(record.get("paragraph") or "").strip()
    if paragraph:
        parts.append(paragraph)
    qtype = record.get("question_type")
    questions = list(record.get("questions") or [])
    answers = list(record.get("answers") or [])
    if qtype == "Conversational" and len(questions) > 1:
        history = []
        for q, a in zip(questions[:-1], answers[:-1]):
            history.append(f"Q: {q}\nA: {a}")
        if history:
            parts.append("Conversation:\n" + "\n".join(history))
    final_q = questions[-1] if questions else record.get("question", "")
    parts.append(str(final_q))
    return "\n\n".join(parts)


def build_qpro_direct_prompt(record):
    return qpro_official_prompt_for(record["question_type"], record["questions"], record["answers"])


def build_qpro_p2_prompt(record):
    return P2_TEMPLATE.replace("{question}", qpro_structured_context(record))


def qpro_paragraph_extra(record):
    return str(record.get("paragraph") or "").strip()
