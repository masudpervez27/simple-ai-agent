"""Step 4: memory = we keep the messages and send them all again."""
import llm

history = []


def ask(question):
    history.append({"role": "user", "content": question})
    reply, tokens = llm.chat(history)  # the WHOLE conversation, every time
    history.append(reply)
    print(f"You:   {question}\nModel: {reply['content']}\n       ({tokens} tokens sent)\n")


ask("Hi! My name is Sam.")
ask("What is my name?")           # now it works
ask("Tell me a fun fact.")        # watch the token count keep growing
