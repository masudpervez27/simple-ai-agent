"""Memory: the model itself remembers nothing between calls. We do the remembering.

Short-term memory = the list of messages we send again on every call.
Long-term memory  = notes saved to a file, so they survive a restart.
Context window    = how much of all that fits into one call.
"""
import json
from pathlib import Path

NOTES_FILE = Path(__file__).with_name("notes.json")


# ---------- long-term memory ----------

def load_notes():
    if NOTES_FILE.exists():
        return json.loads(NOTES_FILE.read_text(encoding="utf-8"))
    return []


def save_note(note):
    notes = load_notes()
    if note not in notes:
        notes.append(note)
        NOTES_FILE.write_text(json.dumps(notes, indent=2), encoding="utf-8")
    return f"Saved: {note}"


def clear_notes():
    NOTES_FILE.unlink(missing_ok=True)


SAVE_NOTE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "save_note",
        "description": "Save an important fact about the user or their research "
                       "so you still know it later.",
        "parameters": {
            "type": "object",
            "properties": {"note": {"type": "string", "description": "One short fact"}},
            "required": ["note"],
        },
    },
}


# ---------- context window ----------

def count_tokens(messages):
    """Rough estimate: 1 token is about 4 characters of English."""
    return sum(len(json.dumps(m)) for m in messages) // 4


def split_into_turns(history):
    """A turn = one user message plus everything that happened because of it."""
    turns = []
    for message in history:
        if message["role"] == "user" or not turns:
            turns.append([])
        turns[-1].append(message)
    return turns


def fit_to_window(history, limit):
    """Keep the newest turns that fit. Return (kept, dropped).

    We drop whole turns, so a tool result is never separated from its tool call.
    The newest turn is always kept.
    """
    turns = split_into_turns(history)
    kept, used = [], 0
    while turns:
        size = count_tokens(turns[-1])
        if kept and used + size > limit:
            break
        kept = turns.pop() + kept
        used += size
    dropped = [message for turn in turns for message in turn]
    return kept, dropped
