"""Experiment: tell the model one fact, bury it in chatter, then ask for it.

Two different things can go wrong:
  Overflow   - the fact no longer fits in the window, so the model never sees it.
  Context rot- the fact IS there, but so much similar noise surrounds it that the
               model may pick the wrong one. Small models do this more often.
"""
import re

import llm
import memory

ANSWER = "ZEBRA-42"
FACT = f"Please remember: my hotel booking reference is {ANSWER}."
QUESTION = "What is my hotel booking reference? Reply with the reference only."

NAMES = ["Anna", "Erik", "Sara", "Johan", "Maria", "Ali", "Lena", "Omar"]
ANIMALS = ["ZEBRA", "ZEBU", "COBRA", "ZIBRA", "ZEBRA"]


def noise(count):
    """Other people's booking references: similar enough to be confusing."""
    messages = []
    for i in range(count):
        name = NAMES[i % len(NAMES)]
        code = f"{ANIMALS[i % len(ANIMALS)]}-{(i * 7 + 13) % 100:02d}"
        if code == ANSWER:
            code = "ZEBRA-24"
        messages += [
            {"role": "user", "content": f"By the way, {name}'s hotel booking "
                                        f"reference is {code}. They arrive on Friday."},
            {"role": "assistant", "content": f"Noted, {name} has {code}."},
        ]
    return messages


def contains_answer(text):
    """Models sometimes write fancy hyphens, so treat them all as a normal one."""
    return ANSWER in re.sub("[\u2010-\u2015\u2212]", "-", text)


def run_experiment(noise_count, window, **model):
    history = [{"role": "user", "content": FACT},
               {"role": "assistant", "content": "Got it."},
               *noise(noise_count),
               {"role": "user", "content": QUESTION}]
    kept, dropped = memory.fit_to_window(history, window)
    reply, input_tokens = llm.chat(kept, **model)
    return {
        "noise messages": noise_count,
        "tokens sent": input_tokens,
        "fact still in context": any(ANSWER in m["content"] for m in kept),
        "model answer": reply["content"].strip()[:80],
        "correct": contains_answer(reply["content"]),
    }
