# RAG Assistant

A single-file Streamlit chat app that uses Groq-hosted language models. It includes model health checks, an ordered fallback chain, streaming responses, multiple conversations, and optional text context from uploaded documents.

## Requirements

- Python 3.10 or newer
- A Groq API key

## Install

Create and activate a virtual environment, then install the dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install "streamlit>=1.50" groq python-docx pypdf
```

On macOS or Linux, activate the environment with:

```bash
source .venv/bin/activate
```

## Configure the API key

Choose one option:

1. Add the key to `.streamlit/secrets.toml`:

   ```toml
   GROQ_API_KEY = "your-groq-api-key"
   ```

2. Set the `GROQ_API_KEY` environment variable. In PowerShell:

   ```powershell
   $env:GROQ_API_KEY = "your-groq-api-key"
   ```

3. Enter the key in the app's **Settings** panel.

Never commit API keys. `.streamlit/secrets.toml` is excluded by `.gitignore`.

## Run

From the project directory:

```powershell
streamlit run rag.py
```

The app checks available models when it starts. In **Settings**, you can check models again, choose the fallback order, and adjust response settings.

## Attachments

The app extracts text from PDF, DOCX, and supported text-based files (TXT, Markdown, CSV, JSON, LOG, Python, HTML, and XML). Turn on **Use attached files in chat** in Settings to include extracted text in model requests. The document context is limited to 24,000 characters.

Scanned or image-only PDFs do not contain extractable text and are not processed with OCR. The extracted document text is sent to Groq when used as chat context.

## Data storage

Conversations and uploaded-document context are kept in Streamlit session state; this app does not save them to a database.
