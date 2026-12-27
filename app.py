"""Phase 5 (req 09): Streamlit chat UI — thin layer over Conversation/Assistant.
Run:  uv run streamlit run app.py
"""
import re
from pathlib import Path

import streamlit as st

from src import ingest
from src.assistant import Assistant
from src.conversation import Conversation
from src.llm import get_llm

st.set_page_config(page_title="Meridian IT Assistant", page_icon="🛠️")

# ---- one assistant + one conversation per browser session ----
if "assistant" not in st.session_state:
    st.session_state.assistant = Assistant(llm=get_llm())
    st.session_state.conversation = Conversation(st.session_state.assistant)
    st.session_state.messages = []
    st.session_state.last_result = None
    st.session_state.last_upload = None

conv = st.session_state.conversation

# ---- sidebar: sources consulted (req 07), conflict note (req 06), reset (req 04), live re-index (req 01) ----
with st.sidebar:
    st.header("Sources consulted")
    res = st.session_state.last_result
    if res is None:
        st.caption("Ask a question to see which passages were used.")
    else:
        mode = "Groq" if st.session_state.assistant.llm else "offline extractive mode"
        st.caption(f"Intent: `{res['intent']}` · {res['elapsed_ms']} ms · {mode}")
        if res.get("conflict"):
            st.warning(res["conflict"]["note"])
        if res["sources"]:
            for s in res["sources"]:
                st.markdown(f"**{s['title']}**  \n"
                            f"{s['section'] or 'passage'} · match `{s['score']:.2f}`")
        else:
            st.info("No relevant result found — referred to the Service Desk.")

    st.divider()
    if st.button("🔄 New topic", use_container_width=True):
        conv.reset()
        st.session_state.messages = []
        st.session_state.last_result = None
        st.rerun()

    up = st.file_uploader("Re-index a changed document", type=["txt", "pdf"])
    if up is not None:
        key = (up.name, up.size)
        if key != st.session_state.last_upload:
            dest = Path(ingest.RAW_DIR) / Path(up.name).name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(up.getbuffer())
            stats = ingest.ingest_file(dest)
            st.session_state.assistant.db = ingest.get_vectorstore()  # see new chunks
            st.session_state.last_upload = key
            st.toast(f"Indexed {up.name}: {stats['chunks']} chunks (replaced {stats['replaced']})")

# ---- chat ----
st.title("🛠️ Meridian IT Service Desk")
st.caption("Answers come only from the approved knowledge base. If evidence is missing, "
           "I'll point you to the Service Desk — helpdesk@meridian.com / ext. 4357.")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if q := st.chat_input("e.g. How do I connect to VPN from home?"):
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        with st.spinner("Searching the knowledge base…"):
            try:
                result = conv.handle(q)
            except Exception:
                # Groq down / rate-limited -> degrade gracefully, never crash
                st.session_state.assistant.llm = None
                result = conv.handle(q)
        answer = re.sub(r"\[(\d+)\]", r"**[\1]**", result["answer"])  # highlight citations
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.session_state.last_result = result
    st.rerun()  # refresh the sidebar with this turn's sources