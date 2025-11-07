# app.py
import os
import io
import json
import tempfile
from datetime import datetime

import streamlit as st
import pandas as pd

from meeting_summarizer import (
    transcribe_then_summarize,
    summarize_meeting_text,
    OPENAI_API_KEY,
)

# Optional mic recorder
try:
    from st_audiorec import st_audiorec
    HAS_RECORDER = True
except Exception:
    HAS_RECORDER = False

st.set_page_config(page_title="Automated Meeting Summarizer", page_icon="🎙️", layout="wide")

CUSTOM_CSS = """
<style>
.block-container { padding-top: 2rem; }
.card { background: rgba(255,255,255,0.6); backdrop-filter: blur(8px); border: 1px solid rgba(128,128,128,0.15);
        border-radius: 16px; padding: 1.25rem 1.25rem 0.5rem 1.25rem; margin-bottom: 1.25rem; }
hr.divider { border: none; border-top: 1px solid rgba(128,128,128,0.2); margin: 1.25rem 0 0.75rem 0; }
.stButton>button, .stDownloadButton>button { border-radius: 12px; padding: 0.6rem 1.1rem; font-weight: 600; }
.metric-lite { padding: 0.8rem 1rem; border-radius: 12px; border: 1px solid rgba(128,128,128,0.2); }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

st.title("🎙️ Automated Meeting Summarizer & Task Extractor")
st.caption("Record or upload your meeting audio and instantly generate a meeting summary with action items.")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    mode = st.radio("Input mode", ["Record Audio", "Upload Audio", "Paste Transcript"], index=1)
    extractive_k = st.slider("Extractive Summary Length (sentences)", 3, 12, 5)

    st.subheader("ASR (faster-whisper)")
    whisper_size = st.selectbox("Model size", ["tiny","base","small","medium","large-v3"], index=1)
    language = st.selectbox("Language (hint)", ["en"], index=0)
    device = st.selectbox("Device", ["cpu", "cuda"], index=0)
    compute_type = st.selectbox("Compute type", ["int8", "int8_float32", "float16", "float32"], index=0,
                                help="CPU: int8/int8_float32; GPU: float16")

    st.markdown("---")
    use_openai = st.toggle("Use OpenAI for Abstractive & Tasks", value=True)
    openai_model = st.selectbox("OpenAI model", ["gpt-4o-mini", "gpt-4o"], index=0)
    if use_openai and not OPENAI_API_KEY:
        st.warning("OPENAI_API_KEY not found. Add it to your .env and restart.", icon="⚠️")

    st.markdown("---")
    st.markdown("**Tip:** For faster demos, try Whisper 'tiny/base' and a 1–2 minute clip.")

summary_col, tasks_col = st.columns([1, 1.2])

def run_pipeline_on_audio_bytes(audio_bytes: bytes, suffix: str = ".wav"):
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name
    try:
        with st.spinner("Transcribing & summarizing..."):
            report = transcribe_then_summarize(
                tmp_path,
                model_size=whisper_size,
                language=language,
                extractive_k=extractive_k,
                use_abstractive_openai=use_openai,
                openai_model=openai_model,
                device=device,
                compute_type=compute_type,
            )
        return report
    finally:
        try: os.remove(tmp_path)
        except Exception: pass

def render_report(report: dict):
    with summary_col:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("📝 Summary (Extractive)")
        st.write(report.get("summary_extractive") or "_No extractive summary produced_")

        if use_openai:
            st.markdown('<hr class="divider">', unsafe_allow_html=True)
            st.subheader("🤖 Summary (Abstractive • OpenAI)")
            st.write(report.get("summary_abstractive") or "_No abstractive summary produced_")

        st.markdown('<hr class="divider">', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="metric-lite">', unsafe_allow_html=True)
            st.metric("Sentences", value=len(report.get("sentences", [])))
            st.markdown("</div>", unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="metric-lite">', unsafe_allow_html=True)
            st.metric("Tasks Found", value=len(report.get("tasks", [])))
            st.markdown("</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with tasks_col:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("✅ Action Items")
        tasks = report.get("tasks", [])
        if tasks:
            df = pd.DataFrame(tasks, columns=["owner", "action", "deadline", "sentence"])
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("No clear action items detected.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🗒️ Transcript")
    st.write(report.get("transcript", "_Transcript not available (used pasted text)._"))
    st.markdown("</div>", unsafe_allow_html=True)

    json_bytes = json.dumps(report, indent=2, ensure_ascii=False).encode("utf-8")
    st.download_button(
        "⬇️ Download JSON Report",
        data=json_bytes,
        file_name=f"meeting_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
        mime="application/json",
        use_container_width=True
    )

# --- Record Audio ---
if mode == "Record Audio":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🎛️ Record your meeting")
    if HAS_RECORDER:
        st.caption("Press **Start Recording** to begin and **Stop** when finished. Play back before analyzing.")
        audio_bytes = st_audiorec()
        if audio_bytes:
            st.audio(audio_bytes, format="audio/wav")
            if st.button("✨ Analyze Recording", use_container_width=True):
                try:
                    report = run_pipeline_on_audio_bytes(audio_bytes, suffix=".wav")
                    render_report(report)
                except Exception as e:
                    st.exception(e)
    else:
        st.warning("Recorder not available. Install it with: `pip install streamlit-audiorec`")
    st.markdown("</div>", unsafe_allow_html=True)

# --- Upload Audio ---
elif mode == "Upload Audio":
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📤 Upload an audio file")
    up = st.file_uploader("Supported formats: .wav, .mp3", type=["wav", "mp3"])
    if up is not None:
        file_ext = os.path.splitext(up.name)[1].lower()
        st.audio(up, format=f"audio/{'mpeg' if file_ext=='.mp3' else 'wav'}")
        if st.button("✨ Analyze Uploaded Audio", use_container_width=True):
            try:
                audio_bytes = up.read()
                report = run_pipeline_on_audio_bytes(audio_bytes, suffix=file_ext if file_ext in [".wav", ".mp3"] else ".wav")
                render_report(report)
            except Exception as e:
                st.exception(e)
    else:
        st.caption("Upload a short sample (≤2 minutes recommended for quick demo).")
    st.markdown("</div>", unsafe_allow_html=True)

# --- Paste Transcript ---
else:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🧾 Paste Transcript")
    txt = st.text_area("Paste your transcript here", height=220, placeholder="Paste meeting transcript text...")
    if st.button("✨ Summarize Text", use_container_width=True):
        if txt.strip():
            try:
                with st.spinner("Summarizing..."):
                    report = summarize_meeting_text(
                        txt,
                        extractive_k=extractive_k,
                        use_abstractive_openai=use_openai,
                        openai_model=openai_model
                    )
                    report["transcript"] = txt
                render_report(report)
            except Exception as e:
                st.exception(e)
        else:
            st.warning("Please paste some text to summarize.")
    st.markdown("</div>", unsafe_allow_html=True)
