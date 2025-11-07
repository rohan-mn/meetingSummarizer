# meeting_summarizer.py
# End-to-end: Audio -> Transcript -> Summary -> Tasks
# ASR: faster-whisper (CTranslate2). Abstractive summary + tasks via OpenAI (optional).

import os
import re
import json
import shutil
import tempfile
import subprocess
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd

# ---- ASR (Faster-Whisper) ----
from faster_whisper import WhisperModel

# ---- NLP core ----
import nltk
from nltk.tokenize import sent_tokenize
import spacy
from spacy.matcher import Matcher
from spacy.tokens import Doc

# ---- Extractive Summarization (TextRank) ----
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---- Dates ----
import dateparser
from dateparser.search import search_dates

# ---- OpenAI ----
from dotenv import load_dotenv
load_dotenv()  # loads OPENAI_API_KEY if present
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
USE_OPENAI = bool(OPENAI_API_KEY)

try:
    from openai import OpenAI
    _openai_client = OpenAI(api_key=OPENAI_API_KEY) if USE_OPENAI else None
except Exception:
    _openai_client = None


# =========================
# Helpers
# =========================
def _ensure_ffmpeg():
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "FFmpeg not found on PATH. Install it (winget install Gyan.FFmpeg or choco install ffmpeg), "
            "restart your terminal, then verify with: ffmpeg -version"
        )


def _to_wav_16k_mono(in_path: str) -> str:
    """Convert any audio to 16 kHz mono wav in a temp file for predictable ASR."""
    _ensure_ffmpeg()
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    tmp.close()
    cmd = [
        "ffmpeg", "-y", "-i", in_path,
        "-ar", "16000", "-ac", "1",
        tmp.name
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return tmp.name


# =========================
# 1) SPEECH-TO-TEXT (ASR) — Faster-Whisper
# =========================
def transcribe_audio_whisper(
    audio_path: str,
    model_size: str = "base",
    language: str = "en",
    device: str = "cpu",            # "cpu" or "cuda"
    compute_type: str = "int8",     # CPU: "int8" / "int8_float32"; GPU: "float16"
    vad_filter: bool = True,
) -> str:
    """
    Faster-Whisper transcription with options tuned for speed.
    Greedy decoding (beam_size=1), VAD to skip silence, resampled to 16k mono.
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio not found: {audio_path}")

    wav16 = _to_wav_16k_mono(audio_path)

    # Load model
    model = WhisperModel(model_size, device=device, compute_type=compute_type)

    # Greedy & VAD for speed
    segments, _ = model.transcribe(
        wav16,
        language=language,
        beam_size=1,
        best_of=1,
        vad_filter=vad_filter,
        temperature=0.0,
    )

    parts = []
    for seg in segments:
        t = seg.text.strip()
        if t:
            parts.append(t)

    try:
        os.remove(wav16)
    except Exception:
        pass

    return " ".join(parts)


# ======================================
# 2) TEXT PREPROCESSING & SENT SEGMENT
# ======================================
try:
    nltk.data.find("tokenizers/punkt")
except Exception:
    nltk.download("punkt")

def normalize_transcript(text: str) -> str:
    text = text.replace("’", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"\s+", " ", text)
    fillers = r"\b(uh|um|erm|hmm|you know|like)\b"
    text = re.sub(fillers, "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text

def split_into_sentences(text: str) -> List[str]:
    return [s.strip() for s in sent_tokenize(text) if s.strip()]


# ======================================
# 3) EXTRACTIVE SUMMARIZATION (TextRank)
# ======================================
def textrank_summary(
    sentences: List[str],
    max_sentences: int = 5,
    min_chars: int = 30
) -> str:
    if not sentences:
        return ""
    sents = [s for s in sentences if len(s) >= min_chars] or sentences
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    X = vectorizer.fit_transform(sents)
    sim = cosine_similarity(X)
    nx_graph = nx.from_numpy_array(sim)
    scores = nx.pagerank(nx_graph)
    ranked = sorted(((scores[i], s) for i, s in enumerate(sents)), reverse=True)
    top = [s for _, s in ranked[:max_sentences]]
    top_in_order = [s for s in sents if s in top]
    return " ".join(top_in_order)


# ======================================
# 4) OPENAI: Abstractive Summary + Action Items
# ======================================
def _require_openai():
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY not found. Add it to your .env or environment.")
    if _openai_client is None:
        raise RuntimeError("OpenAI client not available. Ensure `openai>=1.40.0` is installed.")

def _chunk(text: str, max_chars: int = 6000) -> List[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text]
    chunks, i = [], 0
    while i < len(text):
        j = min(i + max_chars, len(text))
        cut = text.rfind(". ", i, j)
        if cut == -1 or cut <= i:
            cut = j
        else:
            cut += 1
        chunks.append(text[i:cut].strip())
        i = cut
    return chunks

def abstractive_summary_openai(text: str, model: str = "gpt-4o-mini") -> str:
    _require_openai()
    chunks = _chunk(text, max_chars=6000)
    partials = []
    for ch in chunks:
        resp = _openai_client.chat.completions.create(
            model=model,
            temperature=0.2,
            messages=[
                {"role": "system", "content": "You are a precise meeting summarizer."},
                {"role": "user", "content": (
                    "Summarize the following meeting transcript chunk into 5–8 concise bullet points. "
                    "Focus on decisions, risks, and next steps. Keep it neutral and factual.\n\n"
                    f"---\n{ch}\n---"
                )},
            ],
        )
        partials.append(resp.choices[0].message.content.strip())

    joined = "\n".join(partials)
    final = _openai_client.chat.completions.create(
        model=model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": "You write executive summaries with crisp bullets."},
            {"role": "user", "content": (
                "Combine and refine the following bullet summaries into a single 6–10 bullet executive summary. "
                "Avoid repetition. Be specific but brief.\n\n"
                f"{joined}"
            )},
        ],
    )
    return final.choices[0].message.content.strip()

def extract_tasks_openai(text: str, model: str = "gpt-4o-mini") -> List[Dict[str, Any]]:
    _require_openai()
    chunks = _chunk(text, max_chars=6000)
    all_tasks: List[Dict[str, Any]] = []

    schema_hint = (
        "Return a STRICT JSON array of tasks. "
        "Each item must be an object with keys: "
        "`owner` (string), `action` (string), `deadline` (YYYY-MM-DD or empty string), `sentence` (source text). "
        "If nothing is found, return an empty JSON array []."
    )

    for ch in chunks:
        resp = _openai_client.chat.completions.create(
            model=model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": "You extract structured action items from meetings."},
                {"role": "user", "content": f"{schema_hint}\n\nExtract from the transcript chunk below:\n---\n{ch}\n---"},
            ],
        )
        raw = resp.choices[0].message.content.strip()
        try:
            if raw.startswith("```"):
                raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE|re.DOTALL)
            parsed = json.loads(raw)
        except Exception:
            fix = _openai_client.chat.completions.create(
                model=model,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": "You are a strict JSON reformatter."},
                    {"role": "user", "content": f"Reformat the following into a valid JSON array only:\n{raw}"},
                ],
            )
            txt = fix.choices[0].message.content.strip()
            if txt.startswith("```"):
                txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt.strip(), flags=re.IGNORECASE|re.DOTALL)
            try:
                parsed = json.loads(txt)
            except Exception:
                parsed = []

        if isinstance(parsed, list):
            for t in parsed:
                if isinstance(t, dict):
                    all_tasks.append({
                        "owner": str(t.get("owner", "")).strip(),
                        "action": str(t.get("action", "")).strip(),
                        "deadline": str(t.get("deadline", "")).strip(),
                        "sentence": str(t.get("sentence", "")).strip(),
                    })

    seen, uniq = set(), []
    for t in all_tasks:
        key = t["sentence"].lower()
        if key not in seen:
            seen.add(key)
            uniq.append(t)
    return uniq


# ======================================
# 5) spaCy rules (fallback if OpenAI not used)
# ======================================
def build_spacy():
    nlp = spacy.load("en_core_web_sm")
    matcher = Matcher(nlp.vocab)
    patterns = [
        [{"ENT_TYPE": "PERSON"}, {"LOWER": "will"}, {"POS": "VERB"}],
        [{"ENT_TYPE": "PERSON"}, {"LOWER": "should"}, {"POS": "VERB"}],
        [{"LOWER": {"IN": ["we", "team", "i"]}}, {"LOWER": {"IN": ["will", "should"]}}, {"POS": "VERB"}],
        [{"POS": "VERB"}, {"POS": {"IN": ["DET", "NOUN", "PROPN", "ADJ"]}, "OP": "*"}],
    ]
    matcher.add("TASK_CUES", patterns)
    return nlp, matcher

def find_owner_ner(span: Doc) -> str:
    for ent in span.ents:
        if ent.label_ == "PERSON":
            return ent.text
    for token in span:
        if token.lower_ in ("i", "we", "team", "you"):
            return token.text
    return ""

def sentence_contains_deadline(span: Doc) -> str:
    text = span.text
    try:
        parsed = search_dates(text, settings={"PREFER_DATES_FROM": "future"})
        if parsed:
            _, dt = parsed[-1]
            return dt.strftime("%Y-%m-%d")
    except Exception:
        pass
    return ""

def extract_tasks_spacy(sentences: List[str]) -> List[Dict[str, Any]]:
    nlp, matcher = build_spacy()
    tasks = []
    for s in sentences:
        if len(s.split()) < 3:
            continue
        doc = nlp(s)
        matches = matcher(doc)
        if not matches and not re.search(r"\b(please|kindly)\b", s, re.IGNORECASE):
            continue
        action = ""
        for token in doc:
            if token.dep_ == "ROOT" and token.pos_ == "VERB":
                action = " ".join(t.text for t in token.subtree)
                break
        if not action:
            verbs = [t for t in doc if t.pos_ == "VERB"]
            if verbs:
                head = verbs[0]
                action = " ".join(t.text for t in head.subtree)
        owner = find_owner_ner(doc)
        deadline = sentence_contains_deadline(doc)
        tasks.append({"sentence": s, "owner": owner, "action": action, "deadline": deadline})

    seen, uniq = set(), []
    for t in tasks:
        key = t["sentence"].lower()
        if key not in seen:
            seen.add(key)
            uniq.append(t)
    return uniq


# ======================================
# 6) ORCHESTRATION
# ======================================
def summarize_meeting_text(
    transcript_text: str,
    extractive_k: int = 5,
    use_abstractive_openai: bool = False,
    openai_model: str = "gpt-4o-mini"
) -> Dict[str, Any]:
    cleaned = normalize_transcript(transcript_text)
    sentences = split_into_sentences(cleaned)

    extractive = textrank_summary(sentences, max_sentences=extractive_k)

    if use_abstractive_openai:
        abstractive = abstractive_summary_openai(extractive or cleaned, model=openai_model)
        tasks = extract_tasks_openai(cleaned, model=openai_model)
    else:
        abstractive = ""
        tasks = extract_tasks_spacy(sentences)

    return {
        "summary_extractive": extractive,
        "summary_abstractive": abstractive,
        "tasks": tasks,
        "sentences": sentences
    }


def transcribe_then_summarize(
    audio_path: str,
    model_size: str = "base",
    language: str = "en",
    extractive_k: int = 5,
    use_abstractive_openai: bool = True,
    openai_model: str = "gpt-4o-mini",
    device: str = "cpu",
    compute_type: str = "int8",
) -> Dict[str, Any]:
    transcript = transcribe_audio_whisper(
        audio_path,
        model_size=model_size,
        language=language,
        device=device,
        compute_type=compute_type,
        vad_filter=True,
    )
    result = summarize_meeting_text(
        transcript,
        extractive_k=extractive_k,
        use_abstractive_openai=use_abstractive_openai,
        openai_model=openai_model
    )
    result["transcript"] = transcript
    return result


# ======================================
# 7) CLI (optional)
# ======================================
def pretty_print_report(report: Dict[str, Any]) -> None:
    print("\n=== MEETING SUMMARY (Extractive) ===")
    print(report.get("summary_extractive", "").strip() or "[empty]")

    if report.get("summary_abstractive"):
        print("\n=== MEETING SUMMARY (Abstractive - OpenAI) ===")
        print(report["summary_abstractive"])

    print("\n=== ACTION ITEMS ===")
    tasks = report.get("tasks", [])
    if not tasks:
        print("[No clear tasks found]")
    else:
        df = pd.DataFrame(tasks, columns=["owner", "action", "deadline", "sentence"])
        print(df.to_string(index=False))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Automated Meeting Summarizer & Task Extractor (OpenAI-enabled, faster-whisper ASR)")
    parser.add_argument("--audio", type=str, default="", help="Path to meeting audio (.wav/.mp3)")
    parser.add_argument("--model_size", type=str, default="base", help="faster-whisper size: tiny/base/small/medium/large-v3")
    parser.add_argument("--language", type=str, default="en", help="ASR language hint")
    parser.add_argument("--extractive_k", type=int, default=5, help="# sentences in extractive summary")
    parser.add_argument("--openai", action="store_true", help="Use OpenAI for abstractive summary & tasks")
    parser.add_argument("--openai_model", type=str, default="gpt-4o-mini")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--compute_type", type=str, default="int8", help="ASR compute type (cpu: int8/int8_float32, gpu: float16)")
    parser.add_argument("--transcript", type=str, default="", help="If provided, skip ASR and use this raw text")
    args = parser.parse_args()

    if args.transcript:
        with open(args.transcript, "r", encoding="utf-8") as f:
            txt = f.read()
        report = summarize_meeting_text(
            txt,
            extractive_k=args.extractive_k,
            use_abstractive_openai=args.openai,
            openai_model=args.openai_model
        )
        report["transcript"] = txt
    else:
        assert args.audio, "Provide --audio or --transcript"
        report = transcribe_then_summarize(
            args.audio,
            model_size=args.model_size,
            language=args.language,
            extractive_k=args.extractive_k,
            use_abstractive_openai=args.openai,
            openai_model=args.openai_model,
            device=args.device,
            compute_type=args.compute_type,
        )

    pretty_print_report(report)
    with open("meeting_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("\nSaved: meeting_report.json")
