# ResumeIQ – AI Resume Intelligence Platform

ResumeIQ is a Streamlit application that compares a resume with a target job description using Groq-hosted LLMs. It extracts text from PDF/DOCX, identifies evidenced and missing skills, produces an indicative match score, recommends resume improvements and generates tailored interview questions.

## Features
- PDF and DOCX resume upload (8 MB limit)
- Resume-to-job-description analysis
- Matched and missing skill lists
- Strengths, improvement areas and learning recommendations
- ATS-friendly bullet rewrites (without fabricated achievements)
- Tailored interview questions
- Groq API integration; no local GPU required

## Run locally

1. Create and activate a virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Configure `GROQ_API_KEY` in your server environment or Streamlit secrets. The app does not expose an API-key input to visitors. For local development, copy `.env.example` to `.env` and export the value into your environment (or use `.streamlit/secrets.toml`).
4. Start:
   ```bash
   streamlit run app.py
   ```

## Deploy on Streamlit Community Cloud
1. Push this repository to GitHub.
2. Create a new app at https://share.streamlit.io and select `app.py`.
3. In app settings, add a secret:
   ```toml
   GROQ_API_KEY = "your_real_key"
   GROQ_MODEL = "llama-3.3-70b-versatile"
   ```
4. Deploy. Never commit your real API key.

## Docker
```bash
docker build -t resumeiq .
docker run -p 8501:8501 -e GROQ_API_KEY="your_key" -e GROQ_MODEL="llama-3.3-70b-versatile" resumeiq
```

## Project structure
```text
ResumeIQ/
├── app.py
├── resume_iq/
│   ├── __init__.py
│   ├── analyzer.py
│   ├── llm.py
│   ├── parser.py
│   └── scoring.py
├── requirements.txt
├── .env.example
├── .gitignore
├── Dockerfile
└── README.md
```

## Important limitations
- The match score is a simple skill-ratio heuristic, not a hiring probability or validated ATS score.
- Scanned/image-only PDFs need OCR; this version extracts embedded PDF text.
- Analysis quality depends on the supplied resume, job description and selected model.
- Uploaded resume text is sent to Groq for analysis. Do not upload confidential or sensitive documents unless you are comfortable with the provider's data handling terms.
- Add authentication, per-user quotas, rate limiting, retention controls and monitoring before offering this as a high-traffic public service.
