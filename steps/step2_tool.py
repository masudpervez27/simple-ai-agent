"""Step 2: one tool call, done by hand so you can see each part."""
import json

import llm
import tools

messages = [{"role": "user", "content": "What is 4738 * 9217? Use the calculator."}]

# 1. We send the question AND a description of the tools.
reply, _ = llm.chat(messages, tools.SCHEMAS)
messages.append(reply)
if not reply.get("tool_calls"):
    raise SystemExit(f"The model answered without a tool: {reply['content']}")

# 2. The model does not run anything. It only asks us to.
call = reply["tool_calls"][0]
name = call["function"]["name"]
arguments = json.loads(call["function"]["arguments"])
print(f"Model asks for: {name}({arguments})")

# 3. OUR code runs the function.
result = tools.FUNCTIONS[name](**arguments)
print(f"Our code got:   {result}")

# 4. We give the result back, and the model writes the answer.
messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
reply, _ = llm.chat(messages, tools.SCHEMAS)
print(f"Model answers:  {reply['content']}")
