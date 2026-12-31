import os
import streamlit as st
from groq import Groq
from ddgs import DDGS

from agents import build

st.set_page_config(page_title="AI ResearchPilot", page_icon="🔎")

st.markdown("""
<style>
/* Hide Streamlit toolbar (GitHub icon, Deploy, etc.) */
[data-testid="stToolbar"] {
    display: none !important;
}

/* Optional: hide menu + footer */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

def llm(system, user):
    api_key = st.secrets.get("GROQ_API_KEY") or os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("Set GROQ_API_KEY in Streamlit secrets or as an environment variable.")
    selected_model = st.session_state.get("selected_model", "openai/gpt-oss-120b")
    res = Groq(api_key=api_key).chat.completions.create(
        model=selected_model, temperature=0, max_completion_tokens=4000,
        reasoning_effort="low",
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}])
    return res.choices[0].message.content or ""


def search(query):
    try:
        hits = DDGS().text(query, max_results=3)
    except Exception as e:
        print(e)  # one failed search should not stop the research
        return []
    return [{"title": h["title"], "url": h["href"], "content": h["body"]} for h in hits]


st.title("🔎 AI ResearchPilot")
st.markdown("Enter a topic. The agent plans, searches the web, writes a cited report "
            "and checks its own citations.")
st.caption("AI-generated reports can be wrong. Check the sources.")
MODEL_OPTIONS = [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
]
st.session_state.setdefault("selected_model", "openai/gpt-oss-120b")
st.selectbox(
    "Select AI model",
    options=MODEL_OPTIONS,
    key="selected_model",
    help="Choose which Groq model will power all agent steps for this research run.",
)
st.text_input(
    "Enter a topic",
    max_chars=300,
    key="research_topic",
    placeholder="For example: impact of AI on software testing",
)
NODES = {"plan": "1. Plan\\nchoose searches", "search": "2. Search\\ncollect sources",
         "write": "3. Write\\ndraft the report", "reflect": "4. Reflect\\nfind gaps",
         "verify": "5. Verify\\ncheck citations"}
st.sidebar.header("Agent Workflow")
st.sidebar.caption("🟡 Running   🟢 Completed   ⚪ Waiting")
panel = st.sidebar.empty()


def draw(active=None, done=()):
    dot = ('digraph{rankdir=TB; bgcolor=transparent; nodesep=0.4; ranksep=0.35;'
           'node[shape=box, style="rounded,filled", width=2.2, height=0.6, '
           'fontname="Helvetica", fontsize=12, fontcolor="#14213d"];'
           'edge[color="#7f8ca8", fontcolor="#7f8ca8", fontname="Helvetica", fontsize=10];')
    for key, label in NODES.items():
        fill, border = (("#ffd54f", "#e69500") if key == active else
                        ("#c8e6c9", "#2e7d32") if key in done else ("#f4f6fb", "#b8c2d8"))
        width = 3 if key == active else 1.2
        dot += f'{key}[label="{label}", fillcolor="{fill}", color="{border}", penwidth={width}];'
    dot += ('plan->search->write->reflect; reflect->search[label=" gaps found"];'
            'reflect->verify[label=" done"];}')
    panel.graphviz_chart(dot, use_container_width=True)


def run(topic):
    state, done, active = {"topic": topic}, set(), "plan"
    draw(active)
    for event in build(llm, search).stream(state, stream_mode="updates"):
        for node, update in event.items():  # sent when a node finishes
            state.update(update)
            done.add(node)
            if node == "reflect":
                active = "search" if state["queries"] else "verify"
            else:
                active = {"plan": "search", "search": "write",
                          "write": "reflect", "verify": None}[node]
            draw(active, done)
    return state


topic = st.session_state.research_topic

if st.button("Research", type="primary"):
    if not topic.strip():
        st.warning("Please enter a topic.")
    else:
        st.session_state.pop("result", None)
        try:
            with st.spinner("Researching..."):
                st.session_state.result = run(topic)
        except Exception as e:
            print(e)
            st.error("Research failed. Please try again in a minute.")

result = st.session_state.get("result")
draw(done=NODES if result else ())
if result:
    with st.expander("What the agent did"):
        for step in result["log"]:
            st.write(step)
    sources = "\n".join(f"{i}. {x['url']}" for i, x in enumerate(result["sources"], 1))
    report = f"{result['report']}\n\n## Sources\n{sources}"
    st.header("Research Report")
    st.markdown(report)
    st.subheader("Citation check")
    checks = result["checks"]
    if checks:
        good = sum(c["verdict"] == "supported" for c in checks)
        st.metric("Claims judged supported", f"{good} of {len(checks)}")
        st.dataframe(checks, hide_index=True)
        st.caption("An AI judges each claim against the search extract, so check important ones.")
    else:
        st.warning("No cited claims were found in the report.")
    st.download_button("Download report", report, "research_report.md")
