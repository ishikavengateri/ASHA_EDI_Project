"""
app.py
The chat screen for the ASHA assistant. All the answering and safety rules are in
ask.py; this file only shows them on a page.

How to run (in Terminal, inside the ASHA_EDI_FY_Project folder):
    source venv/bin/activate
    streamlit run app.py
"""

import ollama
import streamlit as st

from ask import CHAT_MODEL, REFERRAL, answer_question, open_collection

EXAMPLES = [
    "For how many days should zinc be given?",
    "How do I prepare ORS?",
    "What are the signs of severe dehydration?",
]


def show_result(result):
    """Show one answer, the handbook text behind it, and the referral advice."""
    if result["status"] == "answered":
        st.markdown(result["answer"])
    elif result["status"] == "refer":       # fixed emergency answer
        st.error(result["answer"])
    else:
        st.warning(result["answer"])
    if result["sources"]:
        st.markdown("**Source** (open to check the handbook text)")
        for source, passage in zip(result["sources"], result["passages"]):
            with st.expander(source):
                st.text(passage)
    st.markdown(f"**{REFERRAL}**")      # always shown, even when nothing was found


def get_answer(question):
    """Return the result, or show how to fix the problem and return None."""
    try:
        with st.spinner("Searching the handbooks..."):
            return answer_question(open_collection(), question)
    except SystemExit:      # open_collection() stops the program if there is no database
        st.error("The handbook database has not been built yet. "
                 "In Terminal, run: `python build_database.py`")
    except ollama.ResponseError as error:
        st.error(f"Ollama error: {error}. In Terminal, run: `ollama pull {CHAT_MODEL}` "
                 "and `ollama pull nomic-embed-text`")
    except ConnectionError:
        st.error("Could not reach Ollama. Open the Ollama app, then ask again.")
    return None


st.set_page_config(page_title="ASHA Health Assistant", page_icon="🩺")

# Streamlit reruns this file on every click, so the chat is kept in session_state.
# It lasts until the page is closed or refreshed. Nothing is saved to disk.
if "history" not in st.session_state:
    st.session_state.history = []       # list of (question, result)

st.title("ASHA Health Assistant")
st.write("Answers come only from the ASHA handbooks, with the page number. "
         "Works offline on this laptop.")
st.caption("It does not diagnose patients or choose medicines for them. "
           "Each question is answered separately, so include all the details every time.")

# The input box is read first so that the examples disappear once a question is asked.
question = st.chat_input("Ask a question about the handbooks", max_chars=500)

start_area = st.empty()
if not st.session_state.history and not question:
    with start_area.container():
        st.write("Try one of these:")
        for example in EXAMPLES:
            if st.button(example):
                question = example
if question:
    start_area.empty()

for old_question, old_result in st.session_state.history:
    with st.chat_message("user"):
        st.text(old_question)
    with st.chat_message("assistant"):
        show_result(old_result)

if question and question.strip():
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        result = get_answer(question.strip())
        if result:
            show_result(result)
            st.session_state.history.append((question, result))

if st.session_state.history and st.button("Clear chat"):
    st.session_state.history = []
    st.rerun()
