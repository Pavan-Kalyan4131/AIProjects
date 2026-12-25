# Autonomous Web Research Agent
Plans searches, gathers web sources, writes a cited report, reflects and searches again if gaps remain, then checks each cited claim.

**Stack:** Python, LangGraph, Groq, DDGS, Streamlit

## Run
1. `pip install -r requirements.txt`
2. Add `GROQ_API_KEY` to `.streamlit/secrets.toml`
3. `streamlit run app.py`

## Limitations
Citation numbers are checked against the source list, and an LLM judges support from short extracts, so it can also be wrong.
It reads search result extracts, not always full pages.
