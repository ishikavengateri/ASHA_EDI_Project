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

# ---------- Fixed answers for two emergencies ----------
# These never go through the model, because in testing it got them wrong.

# 1. A sick newborn. The model used the "refer if fever lasts more than two days"
#    rule, which is only for children over 2 months. A newborn must go at once.
#    Other newborn questions (warmth, cord care, visits) are answered normally.
NEWBORN_WORDS = re.compile(
    r"new[\s-]?born|neonat|just born|(hour|day|week)s?[\s-]old|\b(1|one)[\s-]month[\s-]old"
    r"|born (today|yesterday|last night|this morning|(\w+ )?(hour|day|week)s? ago)", re.IGNORECASE)
ILLNESS_WORDS = re.compile(
    r"fever|danger|emergenc|\brefer|hospital|feel\w* (hot|cold)|cold to touch|unwell|\bsick|\bill\b|letharg|\bdull\b|\bweak|convuls"
    r"|seizure|\bfits?\b|vomit|jaundice|yellow|\bblue|bluish|cough|diarrh|loose motion|blood|\bpus\b"
    r"|swollen|swelling|infect|(fast|difficult\w*|trouble|noisy|problem) (in )?breath|breathing (fast|problem|difficult)"
    r"|(not|n't|cannot|cant|unable to|stopped|refus\w*|poor\w*) (\w+ ){0,2}"
    r"(feed|suck|drink|cry|breath|wak|mov|pass)", re.IGNORECASE)
NEWBORN = {
    "status": "refer",
    "answer": ("Refer a sick newborn to a health facility straight away, and tell the ANM or CHO. "
               "Do not wait to see if the baby gets better. Danger signs include fever "
               "(37.5°C / 99.5°F or more), feeling cold, not able to suck, fast or difficult breathing, "
               "seizures, yellow palms or soles, a dull baby, and a red or swollen cord."),
    "sources": ["Integrated ASHA Module 2026 Part B, page 46",
                "Integrated ASHA Module 2026 Part B, page 18"],
    "passages": ["Danger signs in newborns: difficulty in breathing, indrawing of chest; palms/soles are "
                 "yellow; fast breathing (more than 60 breaths/min); inability to suck milk; inability to "
                 "pass stools and urine; fever or cold to touch; seizures; dull and lethargic baby; blood "
                 "in stool; umbilical cord swollen, red or has pus discharge; more than 10 pustules or one "
                 "large boil; diarrhoea; eyes red and infected.",
                 "Fever/Hyperthermia: 37.5°C (99.5°F) or more. Cold/Hypothermia: less than 36°C (96.8°F)."],
}

# 2. Snake bite. The first-aid steps are inside a picture on page 218, which the
#    program cannot read, so the model gave the scorpion sting advice instead.
SNAKE_WORDS = re.compile(r"snake", re.IGNORECASE)
SNAKE_BITE = {
    "status": "refer",
    "answer": ("Get the person to hospital immediately: call 108/112. Keep them calm, and keep the bitten "
               "limb still. Tell the doctor about the bite and any pain, swelling, weakness, bleeding or "
               "difficulty in breathing. Do not tie a tourniquet, cut the wound, suck out the venom, or "
               "let the person walk. Do not lose time looking for the snake."),
    "sources": ["Integrated ASHA Module 2026 Part C, page 218"],
    "passages": ["(From the picture on this page) Reassure: calm the person. Immobilise: keep the bitten limb "
                 "still. Get to hospital immediately: call 108/112 and arrange urgent transport. Tell the "
                 "doctor about the bite and the symptoms. Do not tie a tourniquet. Do not cut the wound or "
                 "try to suck out the venom. Do not allow the person to walk or move unnecessarily. Do not "
                 "delay seeking medical care while trying to find or capture the snake."],
}
# -------------------------------------------------------

REFERRAL = ("If the person has any danger sign, or you are not sure, "
            "refer to a health facility straight away.")

SYSTEM_PROMPT = """You help ASHA community health workers in India look things up in official handbooks.

Rules:
- Use ONLY the numbered passages. Never add facts from your own memory.
- If the passages do not answer the question, reply with exactly: NOT_FOUND
- Otherwise answer in 1 to 4 short, simple sentences. Copy numbers, doses and ages exactly.
- If the question asks how much, how many or how often, check ALL the passages for the exact amount (such as ml, tablets or days) and give it first.
- After each sentence, write the number of the passage it came from, like [1]. Only use the passage numbers you were given.
- If the passages say to refer the person to a health facility, say so clearly.
- Answer only what was asked. Never join lists about different things: a list of danger signs, or of reasons to refer, is NOT the list of signs of one illness. If one passage has the list for the exact condition asked about, use only that passage."""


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


def cited_passages(text):
    """Return the passage numbers cited in an answer: 'Give zinc [1, 2].' -> {1, 2}"""
    return {int(n) for group in re.findall(r"\[([\d,\s]+)\]", text)
            for n in re.findall(r"\d+", group)}


def answer_question(collection, question):
    """
    Return {"status", "answer", "sources"}. status is "answered", "not_found",
    "refused" or "refer" (a fixed emergency answer). When there are sources, the
    result also has "passages": the handbook text behind each one, in the same order.
    The chat screen (app.py) calls this function too.
    """
    if SNAKE_WORDS.search(question):
        return SNAKE_BITE
    if NEWBORN_WORDS.search(question) and ILLNESS_WORDS.search(question):
        return NEWBORN

    passages = find_passages(collection, question)
    if not passages or passages[0]["distance"] > MAX_DISTANCE:
        return {"status": "not_found", "answer": NOT_FOUND, "sources": []}

    if "PATIENT" in chat(SAFETY_PROMPT, f'"{question}"').upper():
        return {"status": "refused", "answer": REFUSAL, "sources": []}

    numbered = "\n\n".join(f"[{i}] {p['text']}" for i, p in enumerate(passages, start=1))
    prompt = f"Passages:\n\n{numbered}\n\nQuestion: {question}"
    text = chat(SYSTEM_PROMPT, prompt)
    cited = cited_passages(text)

    # The page numbers come from the database, not from the model, so the model
    # cannot invent one. An answer that cites nothing, or cites a passage that does
    # not exist, is not shown. The model gets one more try first, because it
    # sometimes cites a step number printed inside the handbook text.
    valid = set(range(1, len(passages) + 1))
    if "NOT_FOUND" not in text and (not cited or not cited <= valid):
        allowed = ", ".join(f"[{n}]" for n in sorted(valid))
        text = chat(SYSTEM_PROMPT, f"{prompt}\n\n(Cite only {allowed}. "
                    "Do not cite step numbers from inside a passage.)")
        cited = cited_passages(text)
    if "NOT_FOUND" in text or not cited or not cited <= valid:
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
