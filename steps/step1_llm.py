"""Step 1: a plain language model. No tools, no memory."""
import llm


def ask(question):
    reply, _ = llm.chat([{"role": "user", "content": question}])
    print(f"You:   {question}\nModel: {reply['content']}\n")


ask("Hi! My name is Sam.")
ask("What is my name?")  # it has no idea: every call starts from zero
