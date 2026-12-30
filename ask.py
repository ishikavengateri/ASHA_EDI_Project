"""
ask.py
Answers a question using ONLY the handbooks saved by build_database.py:

    question  ->  embedding  ->  best 3 passages from ChromaDB
    ->  Qwen 3.5 4B writes a short answer  ->  answer + page number

Everything runs on this laptop, with no internet.

How to run (in Terminal, inside the ASHA_EDI_FY_Project folder):
    source venv/bin/activate
    python build_database.py                              # only needed once
    python ask.py "For how many days should zinc be given?"     # one question
    python ask.py                                         # keep asking questions
"""

import re
import sys
import time

import chromadb
import ollama

from build_database import COLLECTION_NAME, DB_FOLDER
from test_pdf_chromadb import embed

# ---------- Settings you can change ----------
CHAT_MODEL = "qwen3.5:4b"
TOP_RESULTS = 3          # passages given to the model
MAX_DISTANCE = 0.36      # if even the best passage is further than this -> "not found"
# ---------------------------------------------

NOT_FOUND = "Not found in the guidelines. Please ask your ANM or the health centre (PHC)."
REFUSAL = ("I can't diagnose a patient or choose medicines for them. "
           "Please contact your ANM or a doctor.")
# Our only handbook so far covers home visits from 3 months of age. In testing, the
# model applied its "fever for more than seven days" rule to a newborn, which is
# dangerous. Remove this rule only after adding and testing a newborn (HBNC) handbook.
NEWBORN_WORDS = re.compile(r"new[\s-]?born|neonat|just born|(day|week)s?[\s-]old", re.IGNORECASE)
NEWBORN = ("This handbook does not cover newborns. If a newborn has a fever or seems "
           "unwell, refer to a health facility straight away.")
REFERRAL = ("If the child has any danger sign, or you are not sure, "
            "refer to a health facility straight away.")

SYSTEM_PROMPT = """You help ASHA community health workers in India look things up in official handbooks.

Rules:
1. Use ONLY the numbered passages. Never add facts from your own memory.
2. If the passages do not answer the question, reply with exactly: NOT_FOUND
3. Otherwise answer in 1 to 4 short, simple sentences. Copy numbers, doses and ages exactly.
4. If the question asks how much, how many or how often, check ALL the passages for the exact amount (such as ml, tablets or days) and give it first.
5. After each sentence, write the number of the passage it came from, like [1]. Only use the passage numbers you were given.
6. If the passages say to refer the child to a health facility, say so clearly."""


# Asked as a separate yes/no step: when this was only one rule among many in the
# prompt above, the model ignored it and told us a child "may have pneumonia".
SAFETY_PROMPT = """Classify a question from a health worker. Reply with one word, PATIENT or GENERAL.

PATIENT = it asks you to decide which illness one specific child or person has, or which medicine or dose one specific child or person should get.
GENERAL = anything else: what the handbook says, signs of an illness, standard doses, what to check, how to do something, or unrelated topics.

Examples:
"My patient is 2 years old and coughing, which syrup should I give?" PATIENT
"This boy has loose motions and sunken eyes, is it severe dehydration?" PATIENT
"What are the signs of measles?" GENERAL
"How many ORS packets should be given to a child with diarrhoea?" GENERAL
"How can I tell if a child has an ear infection?" GENERAL
"child 2 years has loose motions, what to check?" GENERAL"""


def chat(system, user):
    """Send one message to the local model and return its reply."""
    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        think=False,                    # much faster on a laptop
        options={"temperature": 0},     # no random variation in health answers
    )
    return response.message.content.strip()


def open_collection():
    """Open the saved database, or explain how to create it."""
    client = chromadb.PersistentClient(path=DB_FOLDER)
    if COLLECTION_NAME not in [c.name for c in client.list_collections()]:
        print("The database has not been built yet. Run:  python build_database.py")
        sys.exit(1)
    return client.get_collection(COLLECTION_NAME)


def find_passages(collection, question):
    """Return the closest passages, best first."""
    results = collection.query(
        query_embeddings=embed([question], "query"), n_results=TOP_RESULTS)
    return [
        {"text": text, "distance": distance, **meta}
        for text, meta, distance in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0])
    ]


def source_line(passage):
    """'Handbook name, page 52' using the page number printed in the book."""
    first, last = passage["printed_start"], passage["printed_end"]
    pages = f"page {first}" if first == last else f"pages {first}-{last}"
    return f"{passage['source'].removesuffix('.pdf')}, {pages}"


def answer_question(collection, question):
    """
    Return {"status", "answer", "sources"}. status is "answered", "not_found" or
    "refused". An "answered" result also has "passages": the handbook text behind
    each source, in the same order. The chat screen (app.py) calls this function too.
    """
    if NEWBORN_WORDS.search(question):
        return {"status": "not_found", "answer": NEWBORN, "sources": []}

    passages = find_passages(collection, question)
    if not passages or passages[0]["distance"] > MAX_DISTANCE:
        return {"status": "not_found", "answer": NOT_FOUND, "sources": []}

    if "PATIENT" in chat(SAFETY_PROMPT, f'"{question}"').upper():
        return {"status": "refused", "answer": REFUSAL, "sources": []}

    numbered = "\n\n".join(f"[{i}] {p['text']}" for i, p in enumerate(passages, start=1))
    text = chat(SYSTEM_PROMPT, f"Passages:\n\n{numbered}\n\nQuestion: {question}")
    if not text or "NOT_FOUND" in text:
        return {"status": "not_found", "answer": NOT_FOUND, "sources": []}

    # The page numbers come from the database, not from the model, so the model
    # cannot invent one. An answer that cites nothing, or cites a passage
    # that does not exist, is not shown.
    cited = {int(n) for group in re.findall(r"\[([\d,\s]+)\]", text)
             for n in re.findall(r"\d+", group)}
    if not cited or not cited <= set(range(1, len(passages) + 1)):
        return {"status": "not_found", "answer": NOT_FOUND, "sources": []}
    sources = [f"[{n}] {source_line(passages[n - 1])}" for n in sorted(cited)]
    return {"status": "answered", "answer": text, "sources": sources,
            "passages": [passages[n - 1]["text"] for n in sorted(cited)]}


def show_answer(collection, question):
    start = time.time()
    result = answer_question(collection, question)
    print(f"\nQuestion: {question}")
    print(f"\n{result['answer']}")
    if result["sources"]:
        print("\nSource:")
        for source in result["sources"]:
            print(f"   {source}")
    print(f"\n{REFERRAL}")     # always shown, even when nothing was found
    print(f"\n({time.time() - start:.1f} seconds)")


def main():
    collection = open_collection()
    try:
        if len(sys.argv) > 1:
            show_answer(collection, " ".join(sys.argv[1:]))
            return
        print("Ask a question, or press Enter on an empty line to stop.")
        while question := input("\n> ").strip():
            show_answer(collection, question)
    except (EOFError, KeyboardInterrupt):
        print()
    except ollama.ResponseError as error:
        print("Ollama error:", error)
        print(f"Fix: ollama pull {CHAT_MODEL}  and  ollama pull nomic-embed-text")
        sys.exit(1)
    except ConnectionError:
        print("Could not reach Ollama. Open the Ollama app and try again.")
        sys.exit(1)


if __name__ == "__main__":
    main()
