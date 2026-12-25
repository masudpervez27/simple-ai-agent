"""The "brain": send messages to a language model, get a reply back.

This is the only file that knows which model provider we use.
The rest of the project just calls chat().
"""
import json
import os
import time

import requests
from dotenv import load_dotenv

load_dotenv()  # read keys from the .env file, if there is one

PROVIDER = os.getenv("LLM_PROVIDER", "groq")  # "groq", "openrouter" or "ollama"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODELS = {
    "groq": "openai/gpt-oss-120b",       # hosted and very fast, has a free tier
    "openrouter": "nvidia/nemotron-3.5-lightning:free",  # one key, many models
    "ollama": "llama3.2:3b",             # free, runs on your computer
}
# Groq and OpenRouter speak the same "language", only the address and key differ.
HOSTED = {
    "groq": ("https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY"),
}


def chat(messages, tools=None, provider=PROVIDER, model=None):
    """Return (reply_message, number_of_input_tokens)."""
    model = model or os.getenv("LLM_MODEL") or DEFAULT_MODELS[provider]
    if provider in HOSTED:
        return _hosted(messages, tools, model, *HOSTED[provider])
    return _ollama(messages, tools, model)


def _hosted(messages, tools, model, url, key_name):
    key = os.getenv(key_name)
    if not key:
        raise RuntimeError(f"Set the {key_name} environment variable first.")
    body = {"model": model, "messages": messages, "temperature": 0}  # 0 = less random
    if tools:
        body["tools"] = tools
    for attempt in range(4):
        response = requests.post(url, json=body, timeout=120,
                                 headers={"Authorization": f"Bearer {key}"})
        # Sometimes the model writes a reply the server cannot read. Asking again works.
        garbled = response.status_code == 400 and (
            "output_parse_failed" in response.text or "tool_use_failed" in response.text)
        # 429 = too many requests per minute (common on free tiers): wait and retry.
        if not (garbled or response.status_code == 429) or attempt == 3:
            break
        wait = 1 if garbled else float(response.headers.get("retry-after", 10))
        if wait > 60:  # a daily limit: waiting here would look like a frozen app
            break
        time.sleep(wait)
    if not response.ok:
        raise RuntimeError(f"API error {response.status_code}: {response.text}")

    data = response.json()
    if "choices" not in data:  # OpenRouter can report an error inside a 200 reply
        raise RuntimeError(f"API error: {data.get('error', data)}")
    message = data["choices"][0]["message"]
    reply = {"role": "assistant", "content": message.get("content") or ""}
    if message.get("tool_calls"):
        reply["tool_calls"] = message["tool_calls"]
    return reply, data["usage"]["prompt_tokens"]


def _ollama(messages, tools, model):
    body = {
        "model": model,
        "messages": [_to_ollama(m) for m in messages],
        "stream": False,
        "think": False,  # faster answers, easier to follow on screen
        # Ollama silently cuts off text that does not fit in num_ctx, so set it high.
        "options": {"num_ctx": 16384, "temperature": 0},
    }
    if tools:
        body["tools"] = tools
    response = requests.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=600)
    if not response.ok:
        raise RuntimeError(f"Ollama error {response.status_code}: {response.text}")
    data = response.json()

    message = data["message"]
    reply = {"role": "assistant", "content": message.get("content", "")}
    if message.get("tool_calls"):
        # Convert to the same shape the hosted APIs use, so the rest of the code sees one format.
        reply["tool_calls"] = [
            {
                "id": f"call_{len(messages)}_{i}",
                "type": "function",
                "function": {
                    "name": call["function"]["name"],
                    "arguments": json.dumps(call["function"]["arguments"]),
                },
            }
            for i, call in enumerate(message["tool_calls"])
        ]
    return reply, data.get("prompt_eval_count", 0)


def _to_ollama(message):
    """Ollama wants tool arguments as a dictionary, the others want a JSON string."""
    if not message.get("tool_calls"):
        return message
    calls = [
        {"function": {"name": c["function"]["name"],
                      "arguments": json.loads(c["function"]["arguments"])}}
        for c in message["tool_calls"]
    ]
    return {**message, "tool_calls": calls}
