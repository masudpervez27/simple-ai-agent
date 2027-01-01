"""Fast checks that need no API key and no internet."""
import pytest

import agent
import context_rot
import llm
import memory
import tools


def test_calculator():
    assert tools.calculator("4738 * 9217") == "43670146"


def test_calculator_rejects_code():
    with pytest.raises(ValueError):
        tools.calculator("__import__('os')")


def test_calculator_allows_a_leading_plus():
    assert tools.calculator("+5") == "5"


@pytest.mark.parametrize("expression", ["7 // 2", "~5"])
def test_calculator_rejects_other_operators(expression):
    with pytest.raises(ValueError, match="Only numbers"):
        tools.calculator(expression)


def test_calculator_remainder():
    assert tools.calculator("7 % 2") == "1"


def test_window_drops_oldest_turns_but_keeps_the_newest():
    history = [{"role": "user", "content": "old " * 500}, {"role": "user", "content": "new"}]
    kept, dropped = memory.fit_to_window(history, limit=100)
    assert kept == history[1:]
    assert dropped == history[:1]


def test_noise_never_repeats_the_real_answer():
    assert all(context_rot.ANSWER not in m["content"] for m in context_rot.noise(200))


def test_agent_loop_runs_a_tool_then_answers(monkeypatch):
    call = {"id": "1", "type": "function",
            "function": {"name": "calculator", "arguments": '{"expression": "2 + 3"}'}}
    replies = iter([{"role": "assistant", "content": "", "tool_calls": [call]},
                    {"role": "assistant", "content": "5"}])
    monkeypatch.setattr(llm, "chat", lambda *args, **kwargs: (next(replies), 1))

    state = {"history": [], "summary": ""}
    events = list(agent.run("2 + 3?", state, use_notes=False))

    assert ("tool_result", ("calculator", "5")) in events
    assert events[-1] == ("answer", "5")


def test_prompt_does_not_mention_tools_when_they_are_off():
    assert "search_wikipedia" not in agent.build_system_prompt(False, False, "")["content"]


def test_hosted_call_retries_a_garbled_reply(monkeypatch):
    class Response:
        def __init__(self, status, text, data=None):
            self.status_code, self.text, self.data, self.headers = status, text, data, {}
            self.ok = status == 200

        def json(self):
            return self.data

    good = {"choices": [{"message": {"content": "hi"}}], "usage": {"prompt_tokens": 3}}
    replies = iter([Response(400, "output_parse_failed"), Response(200, "", good)])
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setattr(llm.requests, "post", lambda *args, **kwargs: next(replies))
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)

    assert llm.chat([], provider="groq") == ({"role": "assistant", "content": "hi"}, 3)


def test_answer_check_accepts_fancy_hyphens():
    assert context_rot.contains_answer("It is ZEBRA\u201142.")
