import os
import time
import streamlit as st
from resume_iq.parser import extract_resume_text
from resume_iq.analyzer import analyze_resume, improve_bullets, apply_bullets, generate_interview_questions, interview_feedback, generate_ideal_answer
from resume_iq.scoring import calculate_match_score, verify_requirements
from resume_iq.ats import ats_check
from resume_iq.report import build_report

st.set_page_config(page_title="ResumeIQ | AI Resume Intelligence", page_icon="📄", layout="wide")
st.markdown("""
<style>
    :root {
        color-scheme: dark;
        --ri-ink: #e8eef8;
        --ri-muted: #a7b7cc;
        --ri-accent: #6ea8ff;
        --ri-border: #2b3d56;
        --ri-surface: #142136;
        --ri-soft: #0b1220;
    }

    .stApp, [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(ellipse at 12% 0%, rgba(59, 130, 246, .15), transparent 38%),
            #0b1220 !important;
        color: #e8eef8 !important;
    }

    .block-container {
        max-width: 1240px;
        padding: 2rem 2.2rem 3.5rem;
    }

    [data-testid="stHeader"] {
        background: rgba(11, 18, 32, .96) !important;
    }

    .ri-hero {
        position: relative;
        overflow: hidden;
        padding: 2.15rem 2.35rem;
        margin: .25rem 0 2rem;
        border: 1px solid rgba(255,255,255,.12);
        border-radius: 18px;
        color: #fff;
        background: linear-gradient(118deg, #101c33 0%, #172d50 58%, #214b79 100%);
        box-shadow: 0 16px 38px rgba(15, 35, 65, .13);
    }

    .ri-hero:after {
        content: "";
        position: absolute;
        width: 300px;
        height: 300px;
        right: -95px;
        top: -165px;
        border: 1px solid rgba(255,255,255,.12);
        border-radius: 50%;
        box-shadow: 0 0 0 35px rgba(255,255,255,.035),
                    0 0 0 72px rgba(255,255,255,.025);
        pointer-events: none;
    }

    .ri-brand {
        display: flex;
        align-items: center;
        gap: 13px;
        position: relative;
        z-index: 1;
    }

    .ri-mark {
        display: grid;
        place-items: center;
        width: 44px;
        height: 44px;
        border-radius: 12px;
        color: #fff;
        font-size: 1.35rem;
        font-weight: 800;
        background: linear-gradient(145deg, #4f8cff, #2563eb);
        box-shadow: 0 7px 18px rgba(37,99,235,.35);
    }

    .ri-hero h1 {
        margin: 0;
        padding: 0;
        color: #fff;
        font-size: 2rem;
        line-height: 1.15;
        letter-spacing: -.045em;
        font-weight: 750;
    }

    .ri-hero p {
        position: relative;
        z-index: 1;
        margin: .8rem 0 0;
        max-width: 680px;
        color: #cbd8ea;
        font-size: 1rem;
        line-height: 1.6;
    }

    .ri-eyebrow {
        margin-bottom: .45rem;
        color: #91baff;
        font-size: .72rem;
        font-weight: 750;
        letter-spacing: .14em;
        text-transform: uppercase;
    }

    h1, h2, h3, h4, p, label,
    [data-testid="stMarkdownContainer"],
    [data-testid="stCaptionContainer"] {
        color: #dce6f4;
    }
    h2, h3 { color: #f4f7fc !important; letter-spacing: -.025em; }

    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: var(--ri-border) !important;
        border-radius: 14px;
        background: #142136 !important;
        color: #e8eef8 !important;
        box-shadow: 0 8px 24px rgba(0, 0, 0, .2);
    }

    div[data-testid="stMetric"] {
        padding: 1.05rem 1.15rem;
        border: 1px solid var(--ri-border);
        border-top: 3px solid #3978e8;
        border-radius: 13px;
        background: #142136 !important;
        color: #f4f7fc !important;
        box-shadow: 0 8px 24px rgba(0, 0, 0, .2);
    }

    div[data-testid="stMetricLabel"] {
        color: #aebdd1 !important;
        font-weight: 600;
    }

    div[data-testid="stMetricValue"] {
        color: #f5f8fd !important;
        font-size: 1.75rem;
        font-weight: 750;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: .35rem;
        padding: .35rem;
        border: 1px solid var(--ri-border);
        border-radius: 12px;
        background: #101b2c !important;
    }

    .stTabs [data-baseweb="tab"] {
        height: 42px;
        padding: 0 1rem;
        border-radius: 8px;
        color: #b8c6d9 !important;
        font-weight: 650;
    }

    .stTabs [aria-selected="true"] {
        color: #e8f1ff !important;
        background: #233b5d !important;
        box-shadow: 0 2px 7px rgba(15, 23, 42, .08);
    }

    .stButton > button, .stDownloadButton > button {
        min-height: 42px;
        padding: .55rem 1.2rem;
        border-radius: 9px;
        font-weight: 650;
        transition: transform .15s ease, box-shadow .15s ease;
    }

    .stButton > button[kind="primary"] {
        border: 1px solid #1d4ed8;
        background: linear-gradient(135deg, #2563eb, #1d4ed8);
        box-shadow: 0 5px 13px rgba(37, 99, 235, .18);
    }

    .stButton > button:hover, .stDownloadButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 7px 16px rgba(15, 23, 42, .11);
    }

    .stTextInput input, .stTextArea textarea, [data-baseweb="select"] > div {
        border-radius: 9px;
        border-color: #354861 !important;
        background: #0e192a !important;
        color: #edf3fb !important;
    }

    [data-testid="stProgress"] > div > div {
        background: #2563eb;
    }

    .ri-section-note {
        color: #a7b7cc !important;
        font-size: .91rem;
        margin-top: -.35rem;
    }

    .ri-footer {
        margin-top: 3rem;
        padding-top: 1.2rem;
        border-top: 1px solid #2b3d56;
        color: #91a2b9;
        font-size: .82rem;
        text-align: center;
    }

    @media (max-width: 700px) {
        .block-container { padding: 1rem 1rem 2rem; }
        .ri-hero { padding: 1.5rem; border-radius: 14px; }
        .ri-hero h1 { font-size: 1.65rem; }
    }

    /* Streamlit dark theme overrides.
       Streamlit versions may attach data-theme to html, body, or the app root. */
    html[data-theme="dark"],
    body[data-theme="dark"],
    [data-testid="stAppViewContainer"][data-theme="dark"],
    .stApp[data-theme="dark"] {
        color-scheme: dark;
        --ri-ink: #e8eef8;
        --ri-muted: #a6b5ca;
        --ri-border: #2b3a50;
        --ri-surface: #152238;
        --ri-soft: #101a2b;
    }

    html[data-theme="dark"] .stApp,
    body[data-theme="dark"] .stApp,
    [data-theme="dark"] .stApp,
    .stApp[data-theme="dark"],
    html[data-theme="dark"] [data-testid="stAppViewContainer"],
    body[data-theme="dark"] [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(ellipse at 12% 0%, rgba(59, 130, 246, .15), transparent 38%),
            #0b1220 !important;
        color: #e7edf7 !important;
    }

    html[data-theme="dark"] [data-testid="stHeader"],
    body[data-theme="dark"] [data-testid="stHeader"],
    [data-theme="dark"] [data-testid="stHeader"] {
        background: rgba(11, 18, 32, .94) !important;
    }

    html[data-theme="dark"] .block-container,
    body[data-theme="dark"] .block-container,
    [data-theme="dark"] .block-container {
        color: #e7edf7;
    }

    html[data-theme="dark"] h1,
    html[data-theme="dark"] h2,
    html[data-theme="dark"] h3,
    html[data-theme="dark"] h4,
    html[data-theme="dark"] p,
    html[data-theme="dark"] label,
    html[data-theme="dark"] [data-testid="stMarkdownContainer"],
    html[data-theme="dark"] [data-testid="stCaptionContainer"],
    body[data-theme="dark"] h1,
    body[data-theme="dark"] h2,
    body[data-theme="dark"] h3,
    body[data-theme="dark"] h4,
    body[data-theme="dark"] p,
    body[data-theme="dark"] label,
    [data-theme="dark"] h1,
    [data-theme="dark"] h2,
    [data-theme="dark"] h3,
    [data-theme="dark"] h4,
    [data-theme="dark"] p,
    [data-theme="dark"] label,
    [data-theme="dark"] [data-testid="stMarkdownContainer"],
    [data-theme="dark"] [data-testid="stCaptionContainer"] {
        color: #dce6f4;
    }

    html[data-theme="dark"] h2,
    html[data-theme="dark"] h3,
    [data-theme="dark"] h2,
    [data-theme="dark"] h3 {
        color: #f4f7fc !important;
    }

    html[data-theme="dark"] [data-testid="stVerticalBlockBorderWrapper"],
    html[data-theme="dark"] div[data-testid="stMetric"],
    [data-theme="dark"] [data-testid="stVerticalBlockBorderWrapper"],
    [data-theme="dark"] div[data-testid="stMetric"] {
        background: #142136 !important;
        border: 1px solid #2b3d56 !important;
        color: #e8eef8 !important;
        box-shadow: 0 8px 24px rgba(0, 0, 0, .2);
    }

    html[data-theme="dark"] div[data-testid="stMetricLabel"],
    [data-theme="dark"] div[data-testid="stMetricLabel"] {
        color: #aebdd1 !important;
    }

    html[data-theme="dark"] div[data-testid="stMetricValue"],
    [data-theme="dark"] div[data-testid="stMetricValue"] {
        color: #f5f8fd !important;
    }

    html[data-theme="dark"] .stTabs [data-baseweb="tab-list"],
    [data-theme="dark"] .stTabs [data-baseweb="tab-list"] {
        background: #101b2c !important;
        border: 1px solid #2b3d56 !important;
    }

    html[data-theme="dark"] .stTabs [data-baseweb="tab"],
    [data-theme="dark"] .stTabs [data-baseweb="tab"] {
        color: #b8c6d9 !important;
    }

    html[data-theme="dark"] .stTabs [aria-selected="true"],
    [data-theme="dark"] .stTabs [aria-selected="true"] {
        color: #e8f1ff !important;
        background: #233b5d !important;
        box-shadow: 0 2px 10px rgba(0, 0, 0, .25);
    }

    html[data-theme="dark"] input,
    html[data-theme="dark"] textarea,
    html[data-theme="dark"] [data-baseweb="select"] > div,
    html[data-theme="dark"] [data-baseweb="input"] > div,
    [data-theme="dark"] input,
    [data-theme="dark"] textarea,
    [data-theme="dark"] [data-baseweb="select"] > div,
    [data-theme="dark"] [data-baseweb="input"] > div {
        color: #edf3fb !important;
        background: #0e192a !important;
        border-color: #354861 !important;
    }

    html[data-theme="dark"] input::placeholder,
    html[data-theme="dark"] textarea::placeholder,
    [data-theme="dark"] input::placeholder,
    [data-theme="dark"] textarea::placeholder {
        color: #91a2b9 !important;
        opacity: 1;
    }

    html[data-theme="dark"] [role="listbox"],
    html[data-theme="dark"] [role="option"],
    html[data-theme="dark"] [data-baseweb="popover"] > div,
    [data-theme="dark"] [role="listbox"],
    [data-theme="dark"] [role="option"],
    [data-theme="dark"] [data-baseweb="popover"] > div {
        color: #e7edf7 !important;
        background: #17263b !important;
    }

    html[data-theme="dark"] .stButton > button:not([kind="primary"]),
    html[data-theme="dark"] .stDownloadButton > button,
    [data-theme="dark"] .stButton > button:not([kind="primary"]),
    [data-theme="dark"] .stDownloadButton > button {
        color: #e7edf7 !important;
        background: #1a2b42 !important;
        border: 1px solid #3b526f !important;
    }

    html[data-theme="dark"] .stButton > button[kind="primary"],
    [data-theme="dark"] .stButton > button[kind="primary"] {
        color: #fff !important;
        background: linear-gradient(135deg, #397ff0, #2459bc) !important;
        border: 1px solid #4a88ef !important;
    }

    html[data-theme="dark"] [data-testid="stAlert"],
    [data-theme="dark"] [data-testid="stAlert"] {
        background: #17263b !important;
        border: 1px solid #354a66 !important;
        color: #e7edf7 !important;
    }

    html[data-theme="dark"] [data-testid="stExpander"],
    [data-theme="dark"] [data-testid="stExpander"] {
        background: #142136 !important;
        border: 1px solid #2b3d56 !important;
        border-radius: 12px;
    }

    html[data-theme="dark"] [data-testid="stFileUploaderDropzone"],
    [data-theme="dark"] [data-testid="stFileUploaderDropzone"] {
        background: #101c2e !important;
        border: 1px dashed #3a506d !important;
    }

    html[data-theme="dark"] [data-testid="stFileUploaderDropzone"] *,
    [data-theme="dark"] [data-testid="stFileUploaderDropzone"] * {
        color: #dce6f4 !important;
    }

    html[data-theme="dark"] hr,
    [data-theme="dark"] hr {
        border-color: #2b3d56 !important;
    }

    html[data-theme="dark"] .ri-section-note,
    [data-theme="dark"] .ri-section-note {
        color: #a7b7cc !important;
    }

    html[data-theme="dark"] .ri-footer,
    [data-theme="dark"] .ri-footer {
        border-top-color: #2b3d56 !important;
        color: #91a2b9 !important;
    }

    html[data-theme="dark"] .ri-hero,
    [data-theme="dark"] .ri-hero {
        background: linear-gradient(118deg, #101b30 0%, #172b4a 58%, #1d426b 100%) !important;
        border-color: rgba(148, 177, 215, .22) !important;
        box-shadow: 0 18px 42px rgba(0, 0, 0, .3);
    }

    html[data-theme="dark"] [data-testid="stDataFrame"],
    [data-theme="dark"] [data-testid="stDataFrame"] {
        background: #142136 !important;
        border-color: #2b3d56 !important;
    }


    /* Explicit dark component palette; independent of Streamlit DOM theme hooks. */
    .stTextInput input, .stTextArea textarea,
    [data-baseweb="select"] > div, [data-baseweb="input"] > div {
        background: #0e192a !important;
        color: #edf3fb !important;
        border-color: #354861 !important;
    }
    input::placeholder, textarea::placeholder { color: #91a2b9 !important; opacity: 1; }
    [data-baseweb="popover"] > div, [role="listbox"], [role="option"] {
        background: #17263b !important;
        color: #e7edf7 !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        background: #101b2c !important;
        border: 1px solid #2b3d56 !important;
    }
    .stTabs [data-baseweb="tab"] { color: #b8c6d9 !important; }
    .stTabs [aria-selected="true"] {
        color: #e8f1ff !important;
        background: #233b5d !important;
    }
    .stButton > button:not([kind="primary"]), .stDownloadButton > button {
        background: #1a2b42 !important;
        color: #e7edf7 !important;
        border: 1px solid #3b526f !important;
    }
    .stButton > button[kind="primary"] {
        color: #fff !important;
        background: linear-gradient(135deg, #397ff0, #2459bc) !important;
        border: 1px solid #4a88ef !important;
    }
    [data-testid="stFileUploaderDropzone"] {
        background: #101c2e !important;
        border: 1px dashed #3a506d !important;
    }
    [data-testid="stFileUploaderDropzone"] * { color: #dce6f4 !important; }
    [data-testid="stAlert"], [data-testid="stExpander"] {
        background: #142136 !important;
        color: #e7edf7 !important;
        border: 1px solid #354a66 !important;
    }
    [data-testid="stDataFrame"] { background: #142136 !important; }
    hr { border-color: #2b3d56 !important; }

        /* Hide Streamlit toolbar (GitHub icon, Deploy, etc.) */
    [data-testid="stToolbar"] {
        display: none !important;
    }

    /* Optional: hide menu + footer */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="ri-hero">'
    '<div class="ri-eyebrow">AI-powered career toolkit</div>'
    '<div class="ri-brand"><div class="ri-mark">R</div><h1>ResumeIQ</h1></div>'
    '<p>Understand your resume. Measure role alignment. Identify skill gaps and prepare with confidence.</p>'
    '</div>',
    unsafe_allow_html=True
)

# API credentials are loaded from the server environment or Streamlit secrets.
# Never ask visitors to enter a provider API key in the UI.
api_key = os.getenv("GROQ_API_KEY", "")
if not api_key:
    try:
        api_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        api_key = ""
MODELS = [
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
]

st.subheader("1. Add your resume and target role")
with st.container(border=True):
    left, right = st.columns(2)
    with left:
        uploaded = st.file_uploader("Upload resume (PDF or DOCX)", type=["pdf","docx"])
    with right:
        job_title = st.text_input("Target job title", placeholder="e.g. AI Engineer")
        model = st.selectbox("AI model", MODELS)
    job_description = st.text_area("Job description", height=220, placeholder="Paste the complete job description here...")
    analyze = st.button("Analyze resume", type="primary")

if analyze:
    if not api_key:
        st.error("ResumeIQ is not configured yet. Please try again later or contact the administrator.")
        st.stop()
    if not uploaded:
        st.error("Please upload a PDF or DOCX resume.")
        st.stop()
    if len(job_description.strip()) < 80:
        st.error("Please paste a more complete job description (at least 80 characters).")
        st.stop()
    try:
        with st.spinner("Reading your resume..."):
            resume_text = extract_resume_text(uploaded)
        if len(resume_text.strip()) < 100:
            st.error("Not enough readable text was found. Try a text-based PDF or DOCX file.")
            st.stop()
        with st.spinner("Comparing your experience with the job requirements..."):
            result = analyze_resume(resume_text, job_description, job_title, api_key, model)
            rejected = verify_requirements(result, resume_text)
            score = calculate_match_score(result)
        st.session_state["resume_text"] = resume_text
        st.session_state["job_description"] = job_description
        st.session_state["result"] = result
        st.session_state["score"] = score
        st.session_state["rejected"] = rejected
        st.session_state["job_title"] = job_title
        for key in ("rescore", "comparison", "chats"):
            st.session_state.pop(key, None)
        st.session_state["model_used"] = model
        st.session_state.pop("bullets", None)
        st.session_state.pop("questions", None)
    except Exception as e:
        st.error(f"Analysis failed: {e}")
        st.stop()

if "result" in st.session_state:
    result = st.session_state["result"]
    score = st.session_state["score"]
    st.divider()
    st.subheader("2. Your resume intelligence report")
    st.caption(f"Analyzed with {st.session_state.get('model_used', model)}")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Match score", f"{score}/100")
    c2.metric("Matched skills", len(result.get("matched_skills", [])))
    c3.metric("Missing skills", len(result.get("missing_skills", [])))
    c4.metric("Experience fit", result.get("experience_fit", "Not assessed"))
    st.progress(score/100)
    st.caption("Must-have requirements count double and partial matches get half credit. This is a guide, not a hiring prediction.")

    ats = ats_check(st.session_state.get("resume_text", ""))
    st.download_button("Download report (Word)",
                       build_report(result, score, ats, st.session_state.get("model_used", model)),
                       "resumeiq_report.docx")
    tab1,tab2,tab3,tab4,tab5,tab6,tab7 = st.tabs(["Overview","Score breakdown","Skills gap","ATS check",
                                                  "Resume improvements","Mock interview","Model comparison"])
    with tab1:
        st.markdown("### Professional summary")
        st.write(result.get("candidate_summary",""))
        st.markdown("### Strengths")
        for x in result.get("strengths",[]): st.success(x)
        st.markdown("### Areas to improve")
        for x in result.get("improvement_areas",[]): st.warning(x)
        st.markdown("### Role alignment")
        st.write(result.get("role_alignment",""))
    with tab2:
        st.dataframe(result.get("requirements", []), hide_index=True)
        st.caption(f"{st.session_state.get('rejected', 0)} quote(s) were not found in the resume, "
                   "so those requirements count as missing. A real quote can still be weak evidence.")
    with tab4:
        st.metric("Checks passed", f"{sum(c['passed'] for c in ats)} of {len(ats)}")
        for c in ats:
            (st.success if c["passed"] else st.warning)(f"{c['check']}. {c['advice']}")
        st.caption("Basic text checks only. Real applicant tracking systems differ.")
    with tab3:
        a,b = st.columns(2)
        with a:
            st.markdown("#### ✅ Matched skills")
            for x in result.get("matched_skills",[]): st.write(f"• {x}")
        with b:
            st.markdown("#### 🎯 Missing / weak skills")
            for x in result.get("missing_skills",[]): st.write(f"• {x}")
        st.markdown("#### Priority learning recommendations")
        for x in result.get("learning_recommendations",[]): st.info(x)
    with tab5:
        st.markdown("#### Suggested resume changes")
        for item in result.get("resume_recommendations",[]):
            st.markdown(f"**{item.get('section','Resume')}**")
            st.write(item.get("recommendation",""))
        if st.button("Generate stronger experience bullets"):
            with st.spinner("Rewriting selected resume bullets..."):
                try:
                    bullets = improve_bullets(st.session_state["resume_text"], api_key, model)
                    st.session_state["bullets"] = bullets
                except Exception as e: st.error(str(e))
        if "bullets" in st.session_state:
            pairs = st.session_state["bullets"]
            if not pairs:
                st.info("No safe rewrites were returned. Try again.")
            for p in pairs:
                before, after = st.columns(2)
                before.caption("Before"); before.write(p["original"])
                after.caption("After"); after.write(p["improved"])
            st.download_button("Download improved bullets",
                               "\n".join("• " + p["improved"] for p in pairs), "resume_bullets.txt")
            if pairs and st.button("Re-score with these bullets"):
                text, applied = apply_bullets(st.session_state["resume_text"], pairs)
                if not applied:
                    st.warning("The original bullets could not be located in the resume text.")
                else:
                    try:
                        with st.spinner("Re-scoring..."):
                            new = analyze_resume(text, st.session_state["job_description"],
                                                 st.session_state["job_title"], api_key,
                                                 st.session_state["model_used"])
                            verify_requirements(new, text)
                            st.session_state["rescore"] = (calculate_match_score(new), applied)
                    except Exception as e: st.error(str(e))
            if "rescore" in st.session_state:
                new_score, applied = st.session_state["rescore"]
                st.metric("Score after rewrite", f"{new_score}/100", new_score - score)
                st.caption(f"{applied} bullet(s) replaced. Each run also varies, so small changes mean little. "
                           "Check every rewrite is true before using it.")
    with tab6:
        st.markdown("### Mock interview studio")
        st.caption("Practice answering questions or study a strong sample answer before you respond.")

        mode_col, level_col = st.columns(2)
        with mode_col:
            interview_mode = st.radio(
                "Interview mode",
                ["Practice mode", "Learning mode"],
                horizontal=True,
                help="Practice mode reviews your answer. Learning mode shows a sample answer you can study."
            )
        with level_col:
            difficulty = st.selectbox(
                "Question difficulty",
                ["Beginner", "Intermediate", "Advanced"],
                index=1
            )

        st.markdown(
            '<div class="ri-section-note">Questions are tailored to the resume assessment and target job description.</div>',
            unsafe_allow_html=True
        )

        if st.button("Generate / refresh interview questions", type="primary"):
            with st.spinner(f"Preparing {difficulty.lower()} interview questions..."):
                try:
                    st.session_state["questions"] = generate_interview_questions(
                        result, st.session_state["job_description"], api_key, model, difficulty
                    )
                    st.session_state["questions_level"] = difficulty
                    st.session_state.pop("chats", None)
                    st.session_state.pop("ideal_answers", None)
                except Exception as e:
                    st.error(str(e))

        questions = st.session_state.get("questions", [])
        if questions:
            if st.session_state.get("questions_level") != difficulty:
                st.info("The current question set was generated at a different difficulty. Select **Generate / refresh interview questions** to apply this level.")

            i = st.selectbox(
                "Choose a question",
                range(len(questions)),
                format_func=lambda n: f"{n + 1}. {questions[n].get('question', '')}"
            )
            q = questions[i]
            question = q.get("question", "")
            st.markdown(f"#### Question {i + 1}")
            st.markdown(f"**{question}**")
            if q.get("what_to_cover"):
                st.caption("What the interviewer is looking for: " + q["what_to_cover"])

            chat = st.session_state.setdefault("chats", {}).setdefault(question, [])
            ideal_answers = st.session_state.setdefault("ideal_answers", {})

            if interview_mode == "Learning mode":
                if st.button("Show sample answer", key=f"ideal_{i}"):
                    try:
                        with st.spinner("Preparing an interview-ready sample answer..."):
                            ideal_answers[question] = generate_ideal_answer(
                                question, q.get("what_to_cover", ""),
                                result, st.session_state["job_description"], api_key, model
                            )
                    except Exception as e:
                        st.error(str(e))
                if question in ideal_answers:
                    with st.container(border=True):
                        st.markdown("**Sample answer**")
                        st.write(ideal_answers[question])
                        st.caption("Use this as a learning reference. Adapt it to your real experience; do not claim skills or projects you have not worked on.")

            if chat:
                st.markdown("### Your practice history")
                for turn_no, turn in enumerate(chat, start=1):
                    with st.expander(f"Attempt {turn_no}", expanded=(turn_no == len(chat))):
                        st.markdown("**Your answer**")
                        st.write(turn["answer"])
                        st.markdown("**AI feedback**")
                        st.write(turn["feedback"])
                        if turn.get("follow_up"):
                            st.markdown(f"**Follow-up question:** {turn['follow_up']}")
                        if turn.get("ideal_answer"):
                            st.markdown("**Suggested answer**")
                            st.write(turn["ideal_answer"])

            if interview_mode == "Practice mode":
                if len(chat) < 3:
                    with st.form(f"answer_{i}_{len(chat)}"):
                        answer = st.text_area(
                            "Your answer",
                            max_chars=3000,
                            height=160,
                            placeholder="Explain your approach, the concepts you used, and a practical example..."
                        )
                        sent = st.form_submit_button("Submit answer for feedback", type="primary")
                    if sent and answer.strip():
                        try:
                            with st.spinner("Evaluating your answer and preparing a stronger sample response..."):
                                out = interview_feedback(
                                    question, chat + [{"answer": answer}], api_key, model
                                )
                                ideal = generate_ideal_answer(
                                    question, q.get("what_to_cover", ""),
                                    result, st.session_state["job_description"], api_key, model
                                )
                            chat.append({
                                "answer": answer,
                                "feedback": str(out.get("feedback", "")),
                                "follow_up": str(out.get("follow_up", "")) if len(chat) < 2 else "",
                                "ideal_answer": ideal
                            })
                            st.rerun()
                        except Exception as e:
                            st.error(str(e))
                else:
                    st.info("You have completed three attempts for this question. Select another question to continue.")
        else:
            st.info("Generate interview questions to begin. Choose a difficulty level first.")

    with tab7:
        st.write("Run all three models on this resume and job description.")
        mine = st.number_input("Your own score for this resume (optional)", 0, 100, value=None)
        if st.button("Compare models"):
            rows = []
            with st.spinner("Comparing models..."):
                for name in MODELS:
                    stats, start = {}, time.time()
                    try:
                        r = analyze_resume(st.session_state["resume_text"], st.session_state["job_description"],
                                           st.session_state["job_title"], api_key, name, stats)
                        seconds = round(time.time() - start, 1)
                        bad = verify_requirements(r, st.session_state["resume_text"])
                        rows.append({"model": name, "score": calculate_match_score(r), "seconds": seconds,
                                     "tokens": stats.get("tokens"), "requirements": len(r["requirements"]),
                                     "rejected quotes": bad, "error": ""})
                    except Exception as e:
                        rows.append({"model": name, "error": str(e)[:200]})
            st.session_state["comparison"] = rows
        if "comparison" in st.session_state:
            rows = [dict(r) for r in st.session_state["comparison"]]
            if mine is not None:
                for r in rows:
                    if "score" in r: r["gap from yours"] = abs(r["score"] - mine)
            st.dataframe(rows, hide_index=True)
            st.caption("One resume is not enough to pick a model. Repeat with many and record the results.")

else:
    st.info("Upload a resume and add a job description to generate your personalized report.")
    st.markdown("**What ResumeIQ can do**")
    x,y,z = st.columns(3)
    x.markdown("**🎯 Job matching**\n\nIdentify relevant skills and role alignment.")
    y.markdown("**🧩 Skills gap**\n\nFind missing capabilities and learning priorities.")
    z.markdown("**🎤 Interview prep**\n\nGenerate questions based on the role and your profile.")

st.markdown('<div class="ri-footer">ResumeIQ &nbsp;·&nbsp; AI-generated guidance. Review all recommendations before use.</div>', unsafe_allow_html=True)
