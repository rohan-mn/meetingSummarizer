# Automated Meeting Summarizer & Task Extractor

This project provides a Streamlit web app and CLI tool to automatically transcribe meeting audio, summarize the discussion, and extract actionable tasks.

## Features

- **Audio transcription** using OpenAI Whisper (local models)
- **Extractive summarization** (TextRank)
- **Abstractive summarization** (Transformer models, e.g., DistilBART)
- **Action item extraction** (spaCy NER & dependency parsing)
- **Streamlit UI**: Record, upload, or paste meeting transcripts
- **Downloadable JSON reports**

## Quickstart

1. **Install dependencies** (Python 3.9+ recommended):

    ```bash
    pip install -r requirements.txt
    python -m spacy download en_core_web_sm
    python -c "import nltk; nltk.download('punkt')"
    winget install --id Gyan.FFmpeg  -e
    ```

2. **Run the Streamlit app**:

    ```bash
    python -m streamlit run app.py
    ```

3. **Use the CLI** (optional):

    ```bash
    python meeting_summarizer.py --audio path/to/meeting.wav --abstractive
    ```

## Usage

- **Record Audio**: Use the built-in mic recorder (requires `streamlit-audiorec`)
- **Upload Audio**: Supports `.wav` and `.mp3` files
- **Paste Transcript**: Summarize and extract tasks from raw text

## Output

- **Summary (Extractive & Abstractive)**
- **Action Items Table**: Owner, Action, Deadline, Sentence
- **Full Transcript**
- **Download JSON Report**

## Requirements

See [`requirements.txt`](requirements.txt) for all dependencies.

## Core Files

- [`app.py`](app.py): Streamlit web app
- [`meeting_summarizer.py`](meeting_summarizer.py): Summarization and extraction logic



## License

MIT License