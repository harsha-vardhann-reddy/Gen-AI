"""
Experiment 10 - BERT vs DistilGPT-2 vs Flan-T5 behind one FastAPI server.

Run:   python app.py          (or: python -m uvicorn app:app)
Open:  http://127.0.0.1:8000          web page
       http://127.0.0.1:8000/docs     automatic API docs
       http://127.0.0.1:8000/golden   five test questions, scored
"""
import re
import sys
import time
from pathlib import Path

# Import torch first, so that a broken or blocked install gives a clear message.
try:
    import torch  # noqa: F401
except (ImportError, OSError) as error:
    sys.exit(
        f"\nPyTorch could not be imported:\n  {error}\n\n"
        "See the 'Troubleshooting' section of README.md."
    )

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline

BASE_DIR = Path(__file__).resolve().parent
INDEX_FILE = BASE_DIR / "static" / "index.html"

app = FastAPI(title="Exp 10 - BERT vs DistilGPT-2 vs Flan-T5")

# ---- Load each model ONCE when the server starts (not on every request) ----
print("Loading models (the first run downloads them, please wait) ...", flush=True)
try:
    bert = pipeline("fill-mask", model="bert-base-uncased")
    gpt2 = pipeline("text-generation", model="distilgpt2")
    flan_tok = AutoTokenizer.from_pretrained("google/flan-t5-small")
    flan_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
except OSError as error:
    sys.exit(
        f"\nA model could not be loaded:\n  {error}\n\n"
        "The first run needs internet access to huggingface.co."
    )
print("Models ready.", flush=True)

GOLDEN = [
    {"question": "Which data structure uses LIFO order?", "expected": "stack",
     "cloze": "The data structure that uses LIFO order is a [MASK].",
     "stem": "The data structure that uses LIFO order is a"},
    {"question": "Which data structure uses FIFO order?", "expected": "queue",
     "cloze": "The data structure that uses FIFO order is a [MASK].",
     "stem": "The data structure that uses FIFO order is a"},
    {"question": "Which search halves a sorted array at every step?", "expected": "binary",
     "cloze": "The search that halves a sorted array at every step is [MASK] search.",
     "stem": "The search that halves a sorted array at every step is called"},
    {"question": "Which graph traversal uses a queue?", "expected": "breadth",
     "cloze": "The graph traversal that uses a queue is [MASK]-first search.",
     "stem": "The graph traversal that uses a queue is called"},
    {"question": "A function that calls itself is called what?", "expected": "recursive",
     "cloze": "A function that calls itself is called a [MASK] function.",
     "stem": "A function that calls itself is called a"},
]


def timed(fn, *args):
    """Run fn(*args) and return (result, time taken in milliseconds)."""
    start = time.perf_counter()
    out = fn(*args)
    return out, round((time.perf_counter() - start) * 1000)


def run_bert(cloze):
    """Encoder: predict the three most likely words for [MASK]."""
    out = bert(cloze, top_k=3)
    return [{"token": o["token_str"].strip(), "p": round(o["score"], 3)} for o in out]


def run_gpt2(stem, max_new_tokens=25):
    """Decoder: continue the text one token at a time."""
    out = gpt2(stem, max_new_tokens=max_new_tokens, do_sample=False,
               return_full_text=False, pad_token_id=gpt2.tokenizer.eos_token_id)
    return out[0]["generated_text"].strip()


def run_flan(prompt, max_new_tokens=40):
    """Encoder-decoder: encode the prompt, then generate an answer."""
    ids = flan_tok(prompt, return_tensors="pt", truncation=True, max_length=512)
    out = flan_model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False)
    return flan_tok.decode(out[0], skip_special_tokens=True).strip()


def first_word(text):
    words = text.split()
    return words[0].strip(".,!?:;\"'()") if words else ""


class CompareIn(BaseModel):
    bert_text: str = Field("", max_length=500, examples=["A stack follows [MASK] order."])
    text: str = Field(..., max_length=500, examples=["Which data structure uses LIFO order?"])
    context: str | None = Field(None, max_length=1000, examples=[""])


@app.get("/")
def home():
    return FileResponse(INDEX_FILE)


@app.post("/compare")
def compare(body: CompareIn):
    """BERT gets its own [MASK] sentence; GPT-2 and Flan-T5 share one question or sentence start."""
    ctx = (body.context or "").strip()
    text = body.text.strip()
    if not text:
        raise HTTPException(400, "Enter a question or sentence for DistilGPT-2 and Flan-T5.")

    bert_in = f"{ctx} {body.bert_text}".strip()
    bert_in = re.sub(r"\[mask\]", "[MASK]", bert_in, flags=re.IGNORECASE)
    if bert_in.count("[MASK]") > 1:
        raise HTTPException(400, "Use only one [MASK] (check the BERT sentence and the context).")
    if len(bert.tokenizer(bert_in)["input_ids"]) > 512:
        raise HTTPException(400, "The BERT sentence plus context is too long. Please shorten it.")

    if text.endswith("?"):  # a question
        gpt2_in = f"{ctx} Question: {text}\nAnswer:".strip()
        flan_in = f"Context: {ctx}\nQuestion: {text}" if ctx else text
    else:                   # a sentence start or an instruction
        gpt2_in = f"{ctx} {text}".strip()
        flan_in = f"Context: {ctx}\n{text}" if ctx else text

    result = {"inputs": {"bert": bert_in, "gpt2": gpt2_in, "flan": flan_in}}

    if "[MASK]" in bert_in:
        result["bert"], result["bert_ms"] = timed(run_bert, bert_in)
    else:
        result["bert"], result["bert_ms"] = [{"token": "Add [MASK] to the BERT sentence", "p": 0}], 0
    result["gpt2"], result["gpt2_ms"] = timed(run_gpt2, gpt2_in)
    result["flan"], result["flan_ms"] = timed(run_flan, flan_in)
    return result


@app.get("/golden")
def golden():
    """Run the five golden questions and score each model (first answer starts with expected)."""
    rows, score = [], {"bert": 0, "gpt2": 0, "flan": 0}
    for g in GOLDEN:
        answers = {
            "bert": run_bert(g["cloze"])[0]["token"],
            "gpt2": first_word(run_gpt2(g["stem"], 12)),
            "flan": first_word(run_flan(f"Answer the question in one word: {g['question']}", 10)),
        }
        hits = {k: v.lower().startswith(g["expected"]) for k, v in answers.items()}
        for k in score:
            score[k] += int(hits[k])
        rows.append({"question": g["question"], "expected": g["expected"], **answers, "hits": hits})
    return {"rows": rows, "score": score, "total": len(GOLDEN)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
