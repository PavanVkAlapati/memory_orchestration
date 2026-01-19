
import os
import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage

# Load .env in Streamlit process (if python-dotenv installed)
try:
    from dotenv import load_dotenv  # type: ignore
    load_dotenv(override=False)
except Exception:
    pass

from memory_core import build_langgraph_app, run_turn, get_llm_status

st.set_page_config(page_title="Layered Memory Chat", page_icon="🧠", layout="wide")

@st.cache_resource
def get_app():
    return build_langgraph_app()

app = get_app()

st.title("Layered Memory Chat 😁👌")
st.caption("If LLM is enabled, you get full chat. If not, sidebar shows exactly why.")

with st.sidebar:
    st.subheader("LLM status (debug)")
    st.json(get_llm_status())

    st.subheader("Env visibility (this process)")
    st.write("OPENAI_API_KEY set:", "YES" if os.getenv("OPENAI_API_KEY") else "NO")
    st.write("OPENAI_MODEL:", os.getenv("OPENAI_MODEL", "gpt-4o-mini"))

    st.subheader("Connections")
    st.write("QDRANT_URL:", os.getenv("QDRANT_URL", "http://localhost:6333"))
    st.write("Mongo:", os.getenv("MONGO_URI", "mongodb://localhost:27017"))

    st.subheader("Session")
    user_id = st.text_input("user_id", value=st.session_state.get("user_id", "vk"))
    session_id = st.text_input("session_id", value=st.session_state.get("session_id", "sess1"))
    st.session_state["user_id"] = user_id
    st.session_state["session_id"] = session_id

    st.divider()
    st.markdown("**Fix checklist if LLM disabled:**")
    st.code("pip install python-dotenv langchain-openai", language="bash")
    st.markdown("Make sure `.env` includes `OPENAI_API_KEY=...` (exact name). Then restart Streamlit.")

if "chat" not in st.session_state:
    st.session_state.chat = []

for item in st.session_state.chat:
    with st.chat_message(item["role"]):
        st.markdown(item["content"])
        if item["role"] == "assistant" and item.get("labels"):
            with st.expander("Memory labels for this response", expanded=False):
                st.json(item["labels"])

prompt = st.chat_input("Send a message…")

if prompt:
    st.session_state.chat.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    lc_messages = []
    for m in st.session_state.chat:
        if m["role"] == "user":
            lc_messages.append(HumanMessage(content=m["content"]))
        else:
            lc_messages.append(AIMessage(content=m["content"]))

    result = run_turn(app, user_id=user_id, session_id=session_id, messages=lc_messages)

    out_msgs = result.get("messages", [])
    last_ai = next((m for m in reversed(out_msgs) if isinstance(m, AIMessage)), None)
    ai_text = last_ai.content if last_ai else "(no assistant output)"
    labels = result.get("memory_labels", {})

    st.session_state.chat.append({"role": "assistant", "content": ai_text, "labels": labels})

    with st.chat_message("assistant"):
        st.markdown(ai_text)
        with st.expander("Memory labels for this response", expanded=False):
            st.json(labels)
