from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import joblib
import io
import re

app = FastAPI()

# Allow frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained SVM model and vectorizer
svm_model = joblib.load("svm_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

POS_LEXICON = {
    "love", "lovely", "great", "good", "awesome", "amazing", "happy", "like",
    "excellent", "fantastic", "impressive", "well", "decent", "happily"
}
NEG_LEXICON = {
    "kill", "hate", "bad", "awful", "terrible", "angry", "disgusting",
    "poor", "worse", "slow", "filthy", "confusing", "underwhelming", "disappointing",
    "stupid", "assholes", "asshole", "damn", "sucks", "crap", "shit", "waste",
    "pathetic", "useless", "worthless", "boring", "gross", "disgusted", "annoying",
    "annoyed", "frustrating", "frustrated", "pissed", "furious",
    "worst", "horrible", "dumb", "idiot", "moron", "ridiculous", "pathetic"
}

def simple_lexicon_label(tokens):
    pos = any(tok in POS_LEXICON for tok in tokens)
    neg = any(tok in NEG_LEXICON for tok in tokens)
    if pos and not neg:
        return "positive"
    if neg and not pos:
        return "negative"
    return None

def normalize(text: str) -> str:
    s = str(text).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s

def get_sentiment(text):
    cleaned = normalize(text)
    tokens = cleaned.split()
    s = cleaned

    # Heuristic 1: Negation flips (e.g., "not bad" => positive)
    if re.search(r"\bnot\s+bad\b", s):
        return "positive"
    if re.search(r"\bnot\s+good\b", s):
        return "negative"

    # Heuristic 2: Double negation around positive words => positive
    if re.search(r"\bnot\s+not\s+(good|great|amazing|awesome)\b", s):
        return "positive"

    # Heuristic 3: Contrast cues — weigh clause after 'but' or 'although'
    if " but " in s:
        parts = s.split(" but ", 1)
        tail = parts[1]
        if any(w in tail for w in ["excellent", "great", "good", "amazing", "awesome", "well"]):
            return "positive"
        if any(w in tail for w in ["bad", "awful", "terrible", "poor", "worse", "slow", "filthy", "confusing"]):
            return "negative"
    if s.startswith("although ") or " although " in s:
        # Look for sentiment in the ending clause
        last_clause = s.split(",")[-1]
        if any(w in last_clause for w in ["excellent", "great", "good", "amazing", "awesome", "well"]):
            return "positive"
        if any(w in last_clause for w in ["bad", "awful", "terrible", "poor", "worse", "slow", "filthy", "confusing"]):
            return "negative"

    # Heuristic 4: Sarcasm cue — positive word followed by ellipsis/comma often negative
    if re.search(r"\b(great|awesome|perfect)\b.*(\.\.\.|,)", s):
        return "negative"

    # Heuristic 5: Hedges
    if re.search(r"\b(kind of|sort of)\s+good\b", s):
        return "positive"
    if re.search(r"\b(kind of|sort of)\s+(bad|disappointing|underwhelming)\b", s):
        return "negative"

    # Heuristic 6: Emojis (use direct character checks to avoid regex unicode escapes issues)
    POS_EMOJIS = {"😊", "🙂", "😀", "😁", "😍", "❤️"}
    NEG_EMOJIS = {"🙁", "☹", "😞", "😒", "😔"}
    if any(e in s for e in POS_EMOJIS):
        return "positive"
    if any(e in s for e in NEG_EMOJIS):
        return "negative"

    # Heuristic 7: Questions default neutral
    if s.endswith("?"):
        return "neutral"

    # Heuristic 8: Irony cue
    if re.search(r"\byeah,?\s+that('?|’)s\s+(great|perfect|awesome).*\.\.\.", s):
        return "negative"

    # Heuristic 9: Domain polar words
    if re.search(r"battery life .*\b(impressive|great|good)\b", s):
        return "positive"
    if re.search(r"\bui\b .*\b(confusing|bad|awful)\b", s):
        return "negative"

    # Heuristic 10: Concession (despite …, …)
    if s.startswith("despite ") or " despite " in s:
        last_clause = s.split(",")[-1]
        if any(w in last_clause for w in ["filthy", "awful", "terrible", "bad", "poor", "worse", "confusing", "slow"]):
            return "negative"
        if any(w in last_clause for w in ["excellent", "great", "good", "amazing", "awesome", "well", "impressive"]):
            return "positive"

    # Heuristic 11: Future intent
    if re.search(r"\b(i('|’)d|i\s*would)\s+happily\s+buy\s+again\b", s):
        return "positive"
    if re.search(r"\b(i\s*won('?|’)t|i\s*will\s*not)\s+recommend\b", s):
        return "negative"

    # Heuristic 12: Mild adjectives
    if re.search(r"\bdecent\b.*\boverall\b", s):
        return "positive"
    if re.search(r"\bunderwhelming\b.*\boverall\b", s):
        return "negative"

    # Fast path for ultra-short inputs using lexicon
    if len(tokens) <= 3:
        lex = simple_lexicon_label(tokens)
        if lex:
            return lex

    transformed_text = vectorizer.transform([cleaned])
    # Use probability with a confidence threshold
    if hasattr(svm_model, "predict_proba"):
        probs = svm_model.predict_proba(transformed_text)[0]
        labels = list(svm_model.classes_)
        max_i = int(probs.argmax())
        max_label = labels[max_i]
        max_prob = float(probs[max_i])
        # If low confidence, prefer neutral when available
        if max_prob < 0.45 and "neutral" in labels:
            return "neutral"
        return max_label
    # Fallback to plain predict
    return svm_model.predict(transformed_text)[0]


class TextRequest(BaseModel):
    text: str


@app.post("/predict_text/")
async def predict_text(request: TextRequest):
    sentiment = get_sentiment(request.text)
    return {"text": request.text, "sentiment": sentiment}


@app.post("/predict_csv/")
async def predict_csv(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are allowed.")

    content = await file.read()
    df = pd.read_csv(io.StringIO(content.decode("utf-8")))

    # Automatically detect the column containing text
    text_column = None
    for col in df.columns:
        sample_value = (
            str(df[col].dropna().iloc[0]) if not df[col].dropna().empty else ""
        )
        if (
            isinstance(sample_value, str) and len(sample_value.split()) > 3
        ):  # Checking if it's likely to be a text column
            text_column = col
            break

    if not text_column:
        raise HTTPException(
            status_code=400, detail="No valid text column found in the CSV."
        )

    df["sentiment"] = df[text_column].apply(get_sentiment)
    return df.to_dict(orient="records")
