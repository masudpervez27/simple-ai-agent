"""The agent: a model + tools + memory, running in a loop.

    think -> need a tool? -> run it -> show the model the result -> think again
                  no? -> give the answer
"""
import json
from datetime import date

import llm
import memory
import tools

SYSTEM_PROMPT = """You are a friendly research assistant.
Keep answers short and easy to understand."""

TOOL_RULES = """
Use search_wikipedia and read_article to check facts before you answer.
Use calculator for math. Name the article you used.
One search and one article are usually enough. Then answer."""

MAX_STEPS = 6  # safety stop, so the agent can never loop forever


def build_system_prompt(use_tools, use_notes, summary):
    prompt = f"{SYSTEM_PROMPT}\nToday is {date.today()}."
    if use_tools:
        prompt += TOOL_RULES
    else:
        prompt += "\nYou have no research tools. Answer from what you already know."
    if use_notes:
        prompt += "\nWhen the user tells you something about themselves, call save_note."
        notes = memory.load_notes()
        if notes:
            prompt += "\n\nYour saved notes:\n" + "\n".join(f"- {n}" for n in notes)
    if summary:
        prompt += "\n\nSummary of the earlier conversation:\n" + summary
    return {"role": "system", "content": prompt}


def summarize(old_messages, previous_summary, **model):
    """Compaction: squeeze old messages into a few lines."""
    text = "\n".join(f"{m['role']}: {m.get('content', '')}" for m in old_messages)
    request = ("Below is the old part of a chat. Write a memory note of at most 120 words.\n"
               "First line: anything the user asked you to remember, copied exactly.\n"
               "Then the other facts, grouped briefly. Keep names, numbers and codes exact.\n\n"
               f"Earlier note:\n{previous_summary}\n\nChat:\n{text[-30000:]}")
    reply, _ = llm.chat([{"role": "user", "content": request}], **model)
    return reply["content"]


def run(question, state, window=4000, use_tools=True, use_notes=True,
        compact=False, **model):
    """Answer one question. Yields (event_name, data) so a UI can show each step.

    state = {"history": [...], "summary": "..."} is the agent's short-term memory.
    """
    state["history"].append({"role": "user", "content": question})

    available = list(tools.SCHEMAS) if use_tools else []
    functions = dict(tools.FUNCTIONS) if use_tools else {}
    if use_notes:
        available.append(memory.SAVE_NOTE_SCHEMA)
        functions["save_note"] = memory.save_note

    for step in range(1, MAX_STEPS + 1):
        # 1. Decide what the model gets to see this time.
        kept, dropped = memory.fit_to_window(state["history"], window)
        if dropped and compact:
            summary = summarize(dropped, state["summary"], **model)
            if summary:  # never throw messages away if the summary came back empty
                state["summary"] = summary
                state["history"] = list(kept)
                yield "compacted", summary
        system = build_system_prompt(use_tools, use_notes, state["summary"])
        if step == MAX_STEPS:
            system["content"] += "\nDo not call any more tools. Answer with what you have."
        messages = [system] + kept

        # 2. Think.
        offered = available if step < MAX_STEPS else None  # last step: must answer
        reply, input_tokens = llm.chat(messages, offered, **model)
        state["history"].append(reply)
        yield "context", {"step": step, "messages": messages,
                          "dropped": len(state["history"]) - 1 - len(kept),
                          "input_tokens": input_tokens}

        # 3. No tool requested means we are done.
        if not reply.get("tool_calls"):
            yield "answer", reply["content"]
            return

        # 4. Act, then remember the result and go around again.
        for call in reply["tool_calls"]:
            name = call["function"]["name"]
            try:
                arguments = json.loads(call["function"]["arguments"])
                yield "tool_call", (name, arguments)
                result = functions[name](**arguments)
            except Exception as error:  # let the model see the error and retry
                result = f"Tool error: {error!r}"
            state["history"].append(
                {"role": "tool", "tool_call_id": call["id"], "content": result})
            yield "tool_result", (name, result)
