"""Task 5: RAG with citations (the open-book answer).

Level 1: extract_citations      -> find "[S1]", "[S2]" in the answer
Level 2: build_messages + check_citations -> the prompt, and catching fake citations
Level 3: refusal behaviour, see task5 (questions the notes can't answer)
"""
from __future__ import annotations

import re

from tutor import llm

NOT_FOUND = "I couldn't find this in my notes."

SYSTEM_PROMPT = f"""You are a tutor for data structures and algorithms.
Answer the student's question using ONLY the numbered sources below.
Rules:
- After every sentence that uses a source, cite it like [S1] or [S2][S3].
- Only cite sources from the list. Never invent a source number.
- If the sources do not contain the answer, reply exactly: "{NOT_FOUND}"
- Be clear and short. Use simple words; the student is a beginner."""


# ----------------------------------------------------------------------------
# Level 1
# ----------------------------------------------------------------------------
def extract_citations(answer: str) -> list[int]:
    """Extract unique citation numbers in order of appearance."""
    citations = []

    for match in re.finditer(r"\[\s*[sS]\s*(\d+)\s*\]", answer):
        number = int(match.group(1))
        if number not in citations:
            citations.append(number)

    return citations

def format_sources(chunks) -> str:
    """Format retrieved chunks as numbered sources."""
    formatted = []

    for i, chunk in enumerate(chunks, start=1):
        if chunk.section:
            where = f"{chunk.title} > {chunk.section}"
        else:
            where = chunk.title

        formatted.append(
            f"[S{i}] ({chunk.doc} | {where})\n{chunk.text}"
        )

    return "\n\n".join(formatted)

def build_messages(question: str, chunks) -> list[dict]:
    """Build system and user messages for grounded RAG answering."""
    user_content = (
        "Sources:\n\n"
        + format_sources(chunks)
        + "\n\nQuestion: "
        + question
    )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content}
    ]

def check_citations(answer: str, num_sources: int) -> dict:
    """Check whether citations refer to valid retrieved sources."""
    cited = extract_citations(answer)

    invalid = [
        number for number in cited
        if number < 1 or number > num_sources
    ]

    return {
        "cited": cited,
        "invalid": invalid,
        "has_citation": bool(cited),
        "said_not_found": "NOT_FOUND" in answer.upper() or str(NOT_FOUND).upper() in answer.upper()
    }

def answer_with_rag(question: str, retriever, k: int = 5) -> dict:
    results = retriever.search(question, k=k)
    chunks = [c for c, _ in results]
    answer = llm.chat(build_messages(question, chunks))
    return {"question": question, "answer": answer,
            "sources": [{"n": i + 1, "id": c.id, "doc": c.doc, "section": c.section}
                        for i, c in enumerate(chunks)],
            "check": check_citations(answer, len(chunks))}


def answer_without_rag(question: str) -> dict:
    """The plain-LLM baseline: same question, no sources."""
    return {"question": question, "answer": llm.ask(question)}
