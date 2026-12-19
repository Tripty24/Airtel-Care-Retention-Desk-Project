import html
import json

import streamlit as st

import rag
from guards import guard
from mock_llm import FALLBACK, REFUSAL

st.set_page_config(page_title="Airtel Care Desk", page_icon="📡", layout="wide")

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }
.stApp { background: radial-gradient(circle at 15% 0%, #2a1030 0%, #0b0f1a 45%); }
#MainMenu, footer, header { visibility: hidden; }

.hero { padding: 28px 32px; border-radius: 22px; margin-bottom: 18px;
        background: linear-gradient(120deg, #ff4757 0%, #c0187a 55%, #5b2cff 100%);
        box-shadow: 0 12px 40px rgba(255, 71, 87, .25); }
.hero h1 { margin: 0; font-size: 2.1rem; font-weight: 700; color: #fff; }
.hero p { margin: 6px 0 0; color: #ffe9ee; font-size: 1rem; }

.pill-row { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 18px; }
.pill { background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.12);
        padding: 8px 16px; border-radius: 999px; font-size: .82rem; color: #cfd6ea; }
.pill b { color: #fff; }

.section-title { font-weight: 600; font-size: 1.05rem; margin: 18px 0 8px; color: #fff; }

div[data-testid="stTextInput"] input { background: #141a2b; border: 1px solid #2c3556;
        border-radius: 14px; padding: 14px 16px; font-size: 1rem; }
div[data-testid="stTextInput"] input:focus { border-color: #ff4757; box-shadow: 0 0 0 2px rgba(255,71,87,.25); }

.stButton > button { border-radius: 999px; border: 1px solid #2c3556; background: #141a2b;
        color: #e8ecf5; padding: 6px 18px; transition: all .15s ease; }
.stButton > button:hover { border-color: #ff4757; color: #fff; transform: translateY(-2px); }
.stButton > button[kind="primary"] { background: linear-gradient(90deg, #ff4757, #c0187a);
        border: none; font-weight: 600; }

div[data-testid="stAlert"] { border-radius: 18px; padding: 8px 10px; border: 1px solid rgba(255,255,255,.1);
        box-shadow: 0 8px 24px rgba(0,0,0,.35); }

.meta { font-size: .8rem; color: #9aa6c7; margin: 8px 4px 0; }
.bar { height: 8px; border-radius: 99px; background: #1d2540; margin-top: 6px; overflow: hidden; }
.bar > span { display: block; height: 100%; background: linear-gradient(90deg, #00d4a0, #5b2cff); }

.chat { margin: 10px 0; }
.bubble-q { background: #22294a; padding: 10px 14px; border-radius: 16px 16px 4px 16px;
            margin-left: 22px; font-size: .88rem; }
.bubble-a { background: #1a1f35; border-left: 3px solid #ff4757; padding: 10px 14px;
            border-radius: 16px 16px 16px 4px; margin: 6px 22px 0 0; font-size: .88rem; color: #cfd6ea; }
.empty { color: #7f8ab0; font-size: .9rem; padding: 14px; border: 1px dashed #2c3556; border-radius: 14px; }
</style>
"""

EXAMPLES = ["What is the early closure fee on a two year contract?",
            "I lost my SIM. What does a replacement cost?",
            "What are your customer support timings?",
            "My internet was down for two days. Do I get any credit?"]


@st.cache_resource  # build once, reuse on every click
def load_store():
    with open("outputs/rag_choice.json") as f:
        choice = json.load(f)
    return rag, choice


store, choice = load_store()
if "history" not in st.session_state:
    st.session_state.history = []
if "latest" not in st.session_state:
    st.session_state.latest = None


def submit(question):
    decision = guard(question)
    if decision != "allow":
        outcome, kind, source, match = f"Blocked: {decision}", "warning", "", 0.0
    else:
        outcome = store.answer(question, choice["strategy"], choice["k"], choice["threshold"])
        (article_id, _), match = store.retrieve(question, choice["strategy"])[0]
        kind = "error" if outcome in (FALLBACK, REFUSAL) else "success"
        source = article_id if kind == "success" else ""
    st.session_state.latest = {"kind": kind, "text": outcome, "source": source, "match": match}
    st.session_state.history.append((question, outcome))


def ask_clicked():
    submit(st.session_state.question)


def chip_clicked(text):
    st.session_state.question = text
    submit(text)


st.markdown(STYLE, unsafe_allow_html=True)
st.markdown("""
<div class="hero">
  <h1>📡 Airtel Care Desk</h1>
  <p>Instant answers from our help articles. If we don't know, we say so.</p>
</div>
""", unsafe_allow_html=True)

st.markdown(f"""
<div class="pill-row">
  <span class="pill">📚 <b>{len(store.KB)}</b> help articles</span>
  <span class="pill">🔎 Search: <b>{choice['strategy']}</b>, top <b>{choice['k']}</b></span>
  <span class="pill">🛡️ Confidence cut-off: <b>{choice['threshold']}</b></span>
</div>
""", unsafe_allow_html=True)

left, right = st.columns([3, 2], gap="large")

with left:
    st.markdown('<div class="section-title">Ask a question</div>', unsafe_allow_html=True)
    st.text_input("Ask the care desk", key="question", label_visibility="collapsed",
                  placeholder="Type your question, e.g. How do I port my number?")
    st.button("Ask", key="ask", type="primary", on_click=ask_clicked)

    st.markdown('<div class="section-title">Try one of these</div>', unsafe_allow_html=True)
    for i, example in enumerate(EXAMPLES):
        st.button(example, key=f"chip_{i}", on_click=chip_clicked, args=(example,))

    latest = st.session_state.latest
    if latest:
        st.markdown('<div class="section-title">Answer</div>', unsafe_allow_html=True)
        {"success": st.success, "error": st.error, "warning": st.warning}[latest["kind"]](latest["text"])
        if latest["kind"] == "success":
            width = min(int(latest["match"] * 100), 100)
            st.markdown(f'<div class="meta">Source: <b>{html.escape(str(latest["source"]))}</b> · '
                        f'match strength {latest["match"]:.2f}</div>'
                        f'<div class="bar"><span style="width:{width}%"></span></div>',
                        unsafe_allow_html=True)

with right:
    st.markdown('<div class="section-title">Conversation history</div>', unsafe_allow_html=True)
    if not st.session_state.history:
        st.markdown('<div class="empty">No questions yet. Ask something to begin.</div>',
                    unsafe_allow_html=True)
    for asked, reply in reversed(st.session_state.history):
        st.markdown(f'<div class="chat"><div class="bubble-q">{html.escape(asked)}</div>'
                    f'<div class="bubble-a">{html.escape(reply)}</div></div>',
                    unsafe_allow_html=True)