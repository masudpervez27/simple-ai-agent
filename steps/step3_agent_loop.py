"""Step 3: an agent = step 2 inside a loop. The model decides what to do next."""
import json

import llm
import tools

messages = [{"role": "user", "content":
             "Using Wikipedia, find the year the Eiffel Tower was finished, "
             "then calculate how many years ago that was from 2026."}]

for step in range(6):
    reply, _ = llm.chat(messages, tools.SCHEMAS)
    messages.append(reply)

    if not reply.get("tool_calls"):  # no tool needed: the agent is done
        print(f"\nAnswer: {reply['content']}")
        break

    for call in reply["tool_calls"]:
        name = call["function"]["name"]
        arguments = json.loads(call["function"]["arguments"])
        print(f"Step {step + 1}: {name}({arguments})")
        result = tools.FUNCTIONS[name](**arguments)
        messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
else:
    print("Stopped: too many steps.")
