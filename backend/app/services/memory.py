"""Long-term memory: what the app keeps about the user between sessions.

Two kinds, and neither is ever evidence for what a book says:

- Entries: short notes about the user (background, how they like answers),
  app-wide. Written by the user, or proposed by the model when the user asks
  it to remember something and stored only once the user confirms.
- Study record, per notebook: for each section, the quiz questions answered
  wrong and not yet corrected (read from ``review_items``) and how many
  questions had an answer that cited it (``chapter_activity``).

Memory shapes how an answer is written. It never changes what is retrieved.
"""

from __future__ import annotations

import re
import uuid

from ..db import session

MAX_BLOCK_WORDS = 300
MISTAKES_SHOWN = 3  # per section, the newest: the wording of each question the user got wrong
SEPARATOR = " > "

# Words that mark a request to remember something. Only a message containing
# one is passed to the model for a proposal; nothing is inferred from other chat.
_REMEMBER_RE = re.compile(
    r"remember|from now on|in future|in the future|going forward|记住|记下|以后|今后|从现在", re.IGNORECASE
)
_LABEL_RE = re.compile(r"[SW][0-9]+")

PROPOSE_PROMPT = (
    "The user's message may ask you to remember something lasting about them: their background, "
    "or how they want answers written. If it does, reply with only that, as one short sentence "
    "starting with 'The user', in the language of the message. If the message asks nothing of the "
    "kind (for example it only asks about the content of a book), reply with the single word NONE."
)


def _conn():
    return session.get_connection()


# ── Entries ──

def list_entries() -> list[dict]:
    rows = _conn().execute("SELECT id, text, created_at FROM memory_entries ORDER BY created_at, rowid")
    return [dict(r) for r in rows.fetchall()]


def save_entry(text: str, entry_id: str = "") -> dict:
    """Add an entry, or replace the text of an existing one."""
    text = " ".join(text.split())[:500]
    entry_id = entry_id or str(uuid.uuid4())
    conn = _conn()
    conn.execute(
        "INSERT INTO memory_entries (id, text) VALUES (?, ?) ON CONFLICT(id) DO UPDATE SET text = excluded.text",
        (entry_id, text),
    )
    conn.commit()
    return {"id": entry_id, "text": text}


def delete_entry(entry_id: str) -> None:
    conn = _conn()
    conn.execute("DELETE FROM memory_entries WHERE id = ?", (entry_id,))
    conn.commit()


def clear_entries() -> None:
    conn = _conn()
    conn.execute("DELETE FROM memory_entries")
    conn.commit()


def propose_entry(llm, query: str) -> str:
    """The note the user asks to have remembered, or "" when they ask for none."""
    if not _REMEMBER_RE.search(query):
        return ""
    reply = llm.complete_chat(
        messages=[{"role": "system", "content": PROPOSE_PROMPT}, {"role": "user", "content": query[:1000]}],
        max_tokens=80,
    )
    reply = " ".join((reply or "").split()).strip("\"'")
    return "" if not reply or reply.upper().startswith("NONE") else reply[:300]


# ── Study record ──

def same_section(a: str, b: str) -> bool:
    """True when the two section paths are the same section or one contains the other."""
    a, b = a.strip(), b.strip()
    if not a or not b:
        return False
    return a == b or a.startswith(b + SEPARATOR) or b.startswith(a + SEPARATOR)


def open_mistakes(notebook_id: str) -> list[dict]:
    """Uncorrected quiz mistakes per section, the newest questions first:
    {document_id, section_path, mistakes, questions: [{prompt, picked, correct}]}."""
    rows = _conn().execute(
        """SELECT source_document_id AS document_id, section_path, prompt,
                  last_user_answer AS picked, answer AS correct
           FROM review_items
           WHERE notebook_id = ? AND is_mistake = 1 AND is_corrected = 0 AND section_path != ''
           ORDER BY updated_at DESC, rowid DESC""",
        (notebook_id,),
    ).fetchall()
    sections: dict[tuple[str, str], dict] = {}
    for r in rows:
        section = sections.setdefault(
            (r["document_id"], r["section_path"]),
            {"document_id": r["document_id"], "section_path": r["section_path"], "mistakes": 0, "questions": []},
        )
        section["mistakes"] += 1
        section["questions"].append({"prompt": r["prompt"], "picked": r["picked"], "correct": r["correct"]})
    return list(sections.values())


def mistakes_in(notebook_id: str, places: list[tuple[str, str]]) -> list[dict]:
    """The sections with uncorrected mistakes that any of ``places``
    (document_id, section_path) falls in."""
    return [
        m for m in open_mistakes(notebook_id)
        if any(doc == m["document_id"] and same_section(path, m["section_path"]) for doc, path in places)
    ]


def cited(answer: str, citations: list) -> list:
    """The citations whose label the answer text actually uses."""
    used = set(_LABEL_RE.findall(answer))
    return [c for c in citations if c.ref_label in used]


def record_asked(notebook_id: str, places: list[tuple[str, str]]) -> None:
    """Count one question toward each distinct section its answer cited."""
    conn = _conn()
    for doc, path in {(d, p) for d, p in places if d and p}:
        conn.execute(
            """INSERT INTO chapter_activity (notebook_id, document_id, section_path, ask_count)
               VALUES (?, ?, ?, 1)
               ON CONFLICT(notebook_id, document_id, section_path) DO UPDATE SET
                 ask_count = ask_count + 1, last_asked_at = datetime('now')""",
            (notebook_id, doc, path),
        )
    conn.commit()


def study_record(notebook_id: str) -> list[dict]:
    """One row per section with mistakes or questions; most in need of review
    first: more mistakes, then longest since last asked about."""
    rows: dict[tuple[str, str], dict] = {}
    for r in _conn().execute(
        "SELECT document_id, section_path, ask_count, last_asked_at FROM chapter_activity WHERE notebook_id = ?",
        (notebook_id,),
    ).fetchall():
        rows[(r["document_id"], r["section_path"])] = {**dict(r), "mistakes": 0}
    for m in open_mistakes(notebook_id):
        row = rows.setdefault(
            (m["document_id"], m["section_path"]),
            {"document_id": m["document_id"], "section_path": m["section_path"], "ask_count": 0, "last_asked_at": ""},
        )
        row["mistakes"] = m["mistakes"]
    return sorted(rows.values(), key=lambda r: (-r["mistakes"], r["last_asked_at"]))


def forget_section(notebook_id: str, document_id: str, section_path: str) -> None:
    conn = _conn()
    conn.execute(
        "DELETE FROM chapter_activity WHERE notebook_id = ? AND document_id = ? AND section_path = ?",
        (notebook_id, document_id, section_path),
    )
    conn.commit()


def clear_study_record(notebook_id: str) -> None:
    """Forget the question counts. Mistakes belong to Review and stay there."""
    conn = _conn()
    conn.execute("DELETE FROM chapter_activity WHERE notebook_id = ?", (notebook_id,))
    conn.commit()


# ── Prompt ──

def _clip(text: str, limit: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def prompt_block(notebook_id: str, places: list[tuple[str, str]]) -> str:
    """What the answer model is told: the entries, and the mistakes in the
    sections of the passages it is about to read. "" when there is nothing."""
    lines = []
    for m in mistakes_in(notebook_id, places):
        lines.append(
            f"- The user answered {m['mistakes']} quiz question(s) wrong in \"{m['section_path']}\" and has not "
            "corrected them. Only if the user's question is about the very point a question below tests, "
            "make the misunderstanding clear in your explanation. If the question is about anything else, "
            "answer it as usual and do not mention the quiz or these questions at all."
        )
        for q in m["questions"][:MISTAKES_SHOWN]:
            lines.append(
                f"  - Question: {_clip(q['prompt'], 240)} | The user chose: {_clip(q['picked'], 120) or 'unknown'}"
                f" | Correct: {_clip(q['correct'], 120) or 'unknown'}"
            )
    lines += [f"- {e['text']}" for e in list_entries()]
    if not lines:
        return ""
    kept, words = [], 0
    for line in lines:  # whole lines, this question's mistakes first, until the budget is spent
        words += len(line.split())
        if words > MAX_BLOCK_WORDS:
            break
        kept.append(line)
    body = "\n".join(kept)
    return (
        "Study record (notes about the user, not book content; never cite it or use it as evidence, "
        "and it does not override grounding, citation, or refusal rules):\n"
        f"{body}\n\n"
    )
