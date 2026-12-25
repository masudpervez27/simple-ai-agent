"""Streamlit UI.  Run with:  streamlit run app.py"""
import streamlit as st

import agent
import context_rot
import llm
import memory

st.set_page_config(page_title="Simple Research Agent", page_icon="🔎", layout="wide")


def reset_chat():
    st.session_state.state = {"history": [], "summary": ""}
    st.session_state.chat = []      # what we show on screen
    st.session_state.last = None    # what the model saw on its last call


if "state" not in st.session_state:
    reset_chat()

# ---------- sidebar ----------
with st.sidebar:
    st.header("⚙️ Model")
    providers = list(llm.DEFAULT_MODELS)
    provider = st.selectbox("Provider", providers, index=providers.index(llm.PROVIDER))
    model = st.text_input("Model", llm.DEFAULT_MODELS[provider])

    st.header("🧩 Agent parts")
    use_tools = st.toggle("Tools", True)
    use_notes = st.toggle("Long-term memory (notes)", True)
    compact = st.toggle("Compaction (summarize old turns)", False)
    window = st.slider("Context window (tokens)", 500, 12000, 4000, 500)

    st.button("🗑️ New chat", on_click=reset_chat, width="stretch",
              help="Clears short-term memory. Notes stay.")
    st.button("🧽 Delete notes", on_click=memory.clear_notes, width="stretch")

settings = {"provider": provider, "model": model}

st.title("🔎 Simple Research Agent")
chat_tab, inside_tab, rot_tab = st.tabs(
    ["💬 Chat", "🧠 What the model sees", "🧪 Context rot lab"])


def show_steps(steps):
    for icon, title, body in steps:
        with st.expander(f"{icon} {title}"):
            st.text(body)


# ---------- chat ----------
with chat_tab:
    conversation = st.container()  # keeps every message above the input box
    for item in st.session_state.chat:
        with conversation.chat_message(item["role"]):
            show_steps(item.get("steps", []))
            st.markdown(item["content"])

    question = st.chat_input("Ask a research question...")
    if question:
        st.session_state.chat.append({"role": "user", "content": question})
        with conversation.chat_message("user"):
            st.markdown(question)

        with conversation.chat_message("assistant"):
            steps, answer = [], ""
            try:
                with st.spinner("Thinking..."):
                    for event, data in agent.run(
                            question, st.session_state.state, window, use_tools,
                            use_notes, compact, **settings):
                        new_step = None
                        if event == "context":
                            st.session_state.last = data
                        elif event == "compacted":
                            new_step = ("🗜️", "Compacted old messages", data)
                        elif event == "tool_call":
                            name, arguments = data
                            new_step = ("🛠️", f"Calling {name}", str(arguments))
                        elif event == "tool_result":
                            name, result = data
                            new_step = ("📄", f"Result from {name}", result)
                        elif event == "answer":
                            answer = data
                        if new_step:
                            steps.append(new_step)
                            show_steps([new_step])
            except Exception as error:
                answer = f"⚠️ Something went wrong: {error}"
            answer = answer or "(The model returned no text. Try asking again.)"
            st.markdown(answer)
        st.session_state.chat.append(
            {"role": "assistant", "content": answer, "steps": steps})

# ---------- inspector ----------
with inside_tab:
    last = st.session_state.last
    if not last:
        st.info("Ask something in the Chat tab first.")
    else:
        estimate = memory.count_tokens(last["messages"])
        a, b, c = st.columns(3)
        a.metric("Input tokens (reported by model)", last["input_tokens"])
        b.metric("Messages sent", len(last["messages"]))
        c.metric("Messages that did not fit", last["dropped"])
        history_tokens = memory.count_tokens(last["messages"][1:])
        st.progress(min(history_tokens / window, 1.0),
                    f"Conversation: about {history_tokens} of {window} tokens "
                    f"(whole request about {estimate})")
        st.caption("The model has no memory of its own. This list is everything it knew "
                   "on its last call.")
        for message in last["messages"]:
            text = message.get("content") or str(message.get("tool_calls", ""))
            with st.expander(f"{message['role']}: {text[:90]}"):
                st.json(message)
    st.subheader("Saved notes (long-term memory)")
    st.write(memory.load_notes() or "No notes yet.")

# ---------- context rot lab ----------
with rot_tab:
    st.markdown(
        "**What is going on here?** A model can only read a limited amount of text at "
        "once. This limit is called the **context window**. Think of it as a small desk.\n\n"
        f"1. We tell the model our hotel booking reference: **`{context_rot.ANSWER}`**.\n"
        "2. We add other people's booking references that look almost the same.\n"
        "3. We ask the model for our reference.\n\n"
        "**Two things can go wrong:**\n\n"
        "- **Overflow** (*fact still in context* is not ticked): the chat grew too big "
        "for the window, so the oldest messages were left out. Our reference was one of "
        "them. The model never saw it, so it cannot answer. *Fix: a bigger window, or "
        "keep a summary of old messages.*\n"
        "- **Context rot** (*fact still in context* is ticked, but *correct* is not): "
        "our reference was sent to the model, but among many look-alikes it picked the "
        "wrong one or missed it. *Fix: send less clutter, only what matters.*\n\n"
        "If both are ticked, the reference fitted and the model found it.")
    lab_window = st.slider("Window for this experiment (tokens)", 500, 12000, 12000, 500)
    sizes = st.multiselect("Amounts of noise to test", [0, 10, 25, 50, 100, 150],
                           [0, 50])
    if st.button("▶️ Run experiment", type="primary"):
        rows, table = [], st.empty()
        try:
            for size in sorted(sizes):
                with st.spinner(f"Testing with {size} noise turns..."):
                    rows.append(context_rot.run_experiment(size, lab_window, **settings))
                table.dataframe(rows, width="stretch")
        except Exception as error:
            st.error(f"Something went wrong: {error}")
    st.caption("Results depend on the model. Run it again, try a smaller window, or "
               "switch models and compare.")
