"""Web page for this project.   streamlit run app.py"""
import re

import streamlit as st

from assistant import EXAMPLES, respond

st.set_page_config(page_title="Healthcare Knowledge Retrieval", layout="centered")
st.title("Healthcare Knowledge Retrieval")
st.caption("Looks up two textbooks. For reference only, not medical advice.")

if "chat" not in st.session_state:
    st.session_state.chat = []

with st.sidebar:
    st.subheader("Try one of these")
    for example in EXAMPLES:
        if st.button(example, width="stretch"):
            st.session_state.next = example
    if st.button("Clear chat", type="primary"):
        st.session_state.chat = []


def lines(text):
    """Keep line breaks and stop $ from being read as a formula."""
    text = re.sub(r"(?m)^((?:- |\d+\. ).*)\n(?!- |\d+\. |\n)", r"\1\n\n", text)      # close a list before normal text
    return text.replace("$", "\\$").replace("\n", "  \n")


question = st.chat_input("Type your question") or st.session_state.pop("next", None)
if question:
    with st.spinner("Looking it up"):
        st.session_state.chat.append(respond(question))

for item in st.session_state.chat:
    with st.chat_message("user"):
        st.write(item["question"])
    with st.chat_message("assistant"):
        st.markdown(lines(item["answer"]))
        if item["sources"]:
            with st.expander("Sources"):
                for s in item["sources"]:
                    st.markdown(f"**[{s['n']}] {s['cite']}**")
                    if s["text"]:
                        st.caption(lines(s["text"][:600]))
