from pathlib import Path

import html

import joblib
import streamlit as st
import trafilatura

MODEL_PATH = Path(__file__).parent / "fake_news_model.joblib"

st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="wide",
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def read_article(url):
    """Download a page and return (headline, article text)."""
    page = trafilatura.fetch_url(url)
    if not page:
        return "", ""

    metadata = trafilatura.extract_metadata(page)
    headline = (metadata.title if metadata else "") or ""
    article_text = trafilatura.extract(page, include_comments=False) or ""
    return headline, article_text


def analyze_content(headline, body):
    """Run the classifier and save the result for display."""
    content = f"{headline.strip()} {body.strip()}".strip()

    if len(content.split()) < 40:
        st.info("The text is quite short — the prediction may be less reliable.")

    probabilities = model.predict_proba([content])[0]
    fake, real = float(probabilities[0]), float(probabilities[1])

    is_real = real > fake
    st.session_state.result = {
        "verdict": "REAL" if is_real else "FAKE",
        "score": real if is_real else fake,
        "fake": fake,
        "real": real,
    }
    st.session_state.extracted = {
        "headline": headline.strip(),
        "text": body.strip(),
    }


# Styling

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .stApp { background-color: #f7f4eb !important; }
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 2rem !important;
        max-width: 1100px !important;
    }
    #MainMenu, footer, header { visibility: hidden; }
    .stDeployButton { display: none; }

    .top-label {
        display: flex; align-items: center; gap: 8px;
        font-size: .72rem; font-weight: 600; letter-spacing: .08em;
        color: #1a1a1a; margin-bottom: .6rem;
    }
    .top-label .dot {
        width: 10px; height: 10px; background: #c8e03a;
        border-radius: 2px;
    }
    .main-title {
        font-size: clamp(2.4rem, 5vw, 3.4rem); font-weight: 800;
        color: #111; letter-spacing: -.03em; line-height: 1.05;
        margin: 0 0 .5rem 0;
    }
    .subtitle {
        font-size: 1.05rem; color: #444;
        margin-bottom: 1.8rem; max-width: 520px;
    }
    .badge-top {
        background: #f0ede4; border: 1px solid #ddd8cc;
        border-radius: 8px; padding: .7rem 1rem; text-align: center;
        font-size: .7rem; font-weight: 600; letter-spacing: .06em;
        color: #333; line-height: 1.4;
    }
    .badge-top span {
        display: block; font-size: .9rem; font-weight: 700;
        letter-spacing: 0; margin-top: 2px;
    }

    .card-left {
        background: #fff; border-radius: 16px;
        padding: 1.8rem 1.8rem 1.6rem;
        box-shadow: 0 4px 24px rgba(0,0,0,.04);
        border: 1px solid #ebe6da;
    }
    .card-right {
        background: #1a2e1a; border-radius: 16px;
        padding: 1.6rem 1.5rem; color: #e8f0e8;
        min-height: 420px; height: 100%;
    }
    .section-label {
        font-size: .68rem; font-weight: 600; letter-spacing: .1em;
        color: #888; margin-bottom: .4rem;
    }
    .section-title {
        font-size: 1.55rem; font-weight: 700; color: #111;
        margin: 0 0 .35rem 0; letter-spacing: -.02em;
    }
    .section-desc { font-size: .92rem; color: #666; margin-bottom: 1.4rem; }
    .field-label { font-size: .82rem; font-weight: 600; color: #333; margin-bottom: .35rem; }
    .or-divider {
        display: flex; align-items: center; gap: 12px;
        margin: 1.1rem 0; color: #aaa; font-size: .78rem; font-weight: 500;
    }
    .or-divider::before, .or-divider::after {
        content: ""; flex: 1; height: 1px; background: #e5e0d4;
    }

    .stTextInput input, .stTextArea textarea {
        background: #f9f7f1 !important; border: 1px solid #e5e0d4 !important;
        border-radius: 10px !important; padding: .7rem 1rem !important;
        font-size: .95rem !important; color: #222 !important;
    }
    .stTextInput input:focus, .stTextArea textarea:focus {
        border-color: #c8e03a !important;
        box-shadow: 0 0 0 3px rgba(200,224,58,.25) !important;
    }
    .stButton > button {
        width: 100% !important; background: #c8e03a !important;
        color: #111 !important; border: none !important;
        border-radius: 10px !important; padding: .85rem 1.4rem !important;
        font-weight: 700 !important; font-size: 1rem !important;
        letter-spacing: -.01em !important; box-shadow: none !important;
        transition: all .15s ease !important;
    }
    .stButton > button:hover {
        background: #b8d02e !important; transform: translateY(-1px) !important;
        box-shadow: 0 4px 12px rgba(200,224,58,.35) !important;
    }

    .right-label {
        font-size: .68rem; font-weight: 600; letter-spacing: .1em;
        color: #8fbc8f; margin-bottom: .35rem;
    }
    .right-title { font-size: 1.45rem; font-weight: 700; color: #f0f7f0; margin: 0 0 .3rem 0; }
    .right-desc { font-size: .88rem; color: #a8c5a8; margin-bottom: 1.3rem; }
    .stamp-card {
        background: #243824; border-radius: 12px; padding: 1rem 1.1rem;
        margin-bottom: .7rem; display: flex; align-items: center; gap: 1rem;
        border: 1px solid #2e462e;
    }
    .stamp {
        font-weight: 800; font-size: 1.15rem; letter-spacing: .04em;
        padding: .35rem .7rem; border: 3px solid; border-radius: 4px;
        transform: rotate(-6deg); flex-shrink: 0;
    }
    .stamp-real { color: #7dffa0; border-color: #7dffa0; }
    .stamp-fake { color: #ff7a7a; border-color: #ff7a7a; }
    .stamp-info { flex: 1; }
    .stamp-info strong { display: block; font-size: .95rem; color: #e8f0e8; margin-bottom: 2px; }
    .stamp-info span { font-size: .8rem; color: #9bb89b; }

    .result-stamp-wrap { text-align: center; margin: 1.5rem 0 1.2rem; }
    .result-stamp {
        display: inline-block; font-weight: 800; font-size: 2.1rem;
        letter-spacing: .06em; padding: .55rem 1.4rem;
        border: 5px solid; border-radius: 6px; transform: rotate(-5deg);
        background: transparent;
    }
    .result-stamp.real { color: #7dffa0; border-color: #7dffa0; }
    .result-stamp.fake { color: #ff7a7a; border-color: #ff7a7a; }
    .confidence { text-align: center; font-size: .95rem; color: #a8c5a8; margin-top: .8rem; }
    .confidence strong { color: #e8f0e8; font-size: 1.15rem; }
    .score-row { display: flex; gap: 10px; margin-top: 1.4rem; }
    .score-box {
        flex: 1; background: #243824; border-radius: 10px;
        padding: .9rem; text-align: center; border: 1px solid #2e462e;
    }
    .score-box .label { font-size: .72rem; font-weight: 600; letter-spacing: .06em; margin-bottom: .25rem; }
    .score-box .value { font-size: 1.4rem; font-weight: 700; }
    .score-box.fake .label { color: #ff9a9a; }
    .score-box.fake .value { color: #ff7a7a; }
    .score-box.real .label { color: #9dffb8; }
    .score-box.real .value { color: #7dffa0; }
    .limited-note {
        margin-top: 1.4rem; padding-top: 1rem;
        border-top: 1px solid #2e462e; font-size: .82rem; color: #8fbc8f;
    }
    .limited-note strong {
        display: block; font-size: .7rem; letter-spacing: .08em;
        color: #c8e03a; margin-bottom: .3rem;
    }
    .footer {
        display: flex; justify-content: space-between; align-items: center;
        gap: 1rem; flex-wrap: wrap; margin-top: 2rem; padding-top: 1.2rem;
        border-top: 1px solid #e5e0d4; font-size: .75rem; color: #999;
    }
    @media (max-width: 700px) {
        .card-left, .card-right { padding: 1.2rem; }
        .footer { display: block; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# Session state and model

if "result" not in st.session_state:
    st.session_state.result = None
if "extracted" not in st.session_state:
    st.session_state.extracted = None

if not MODEL_PATH.exists():
    st.error("Put fake_news_model.joblib in the same folder as app.py.")
    st.stop()

model = load_model()


# Header

col_h1, col_h2 = st.columns([3.2, 1])

with col_h1:
    st.markdown(
        """
        <div class="top-label"><div class="dot"></div>THE VERIFICATION DESK</div>
        <h1 class="main-title">Fake news detector</h1>
        <p class="subtitle">Paste a news link or an excerpt to check whether the claim holds up.</p>
        """,
        unsafe_allow_html=True,
    )

with col_h2:
    st.markdown(
        """
        <div style="padding-top: 1.8rem;">
            <div class="badge-top">BEFORE YOU SHARE<span>Check the claim first.</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# Main two-column layout

left, right = st.columns([1.15, 1], gap="large")

with left:
    st.markdown(
        """
        <div class="card-left">
            <div class="section-label">01 / SUBMIT A STORY</div>
            <h2 class="section-title">What are you checking?</h2>
            <p class="section-desc">Enter either a link or text from the story.</p>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="field-label">News URL</div>', unsafe_allow_html=True)
    url = st.text_input(
        "News URL",
        placeholder="https://example.com/news-story",
        label_visibility="collapsed",
        key="url_input",
    )

    st.markdown('<div class="or-divider">OR</div>', unsafe_allow_html=True)
    st.markdown('<div class="field-label">News text</div>', unsafe_allow_html=True)
    text_input = st.text_area(
        "News text",
        placeholder="Paste a headline, article, or excerpt...",
        height=160,
        label_visibility="collapsed",
        key="text_input",
    )
    check = st.button("Check story  →", use_container_width=True)

    st.markdown("</div>", unsafe_allow_html=True)

    if check:
        url = (url or "").strip()
        text_input = (text_input or "").strip()

        if url:
            if not url.startswith(("http://", "https://")):
                st.warning("Enter a full URL starting with http:// or https://.")
            else:
                with st.spinner("Reading the article..."):
                    headline, body = read_article(url)

                if not body.strip():
                    st.error("Couldn't extract the article from that URL. Try pasting the text instead.")
                else:
                    analyze_content(headline, body)
                    st.rerun()
        elif text_input:
            analyze_content("", text_input)
            st.rerun()
        else:
            st.warning("Please enter a URL or some news text.")


# Right: verdict panel

with right:
    result = st.session_state.result

    if result is None:
        st.markdown(
            """
            <div class="card-right">
                <div class="right-label">READ THE VERDICT</div>
                <h2 class="right-title">Verdict stamps</h2>
                <p class="right-desc">The result explains what the evidence supports.</p>

                <div class="stamp-card">
                    <div class="stamp stamp-real">REAL</div>
                    <div class="stamp-info">
                        <strong>Real</strong>
                        <span>ML model predicts it as Real</span>
                    </div>
                </div>

                <div class="stamp-card">
                    <div class="stamp stamp-fake">FAKE</div>
                    <div class="stamp-info">
                        <strong>Fake</strong>
                        <span>ML model predicts it as Fake</span>
                    </div>
                </div>

                <div class="limited-note">
                    <strong>WHEN EVIDENCE IS LIMITED</strong>
                    The prediction may be less reliable for short or incomplete text.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        stamp_class = "real" if result["verdict"] == "REAL" else "fake"
        st.markdown(
            f"""
            <div class="card-right">
                <div class="right-label">READ THE VERDICT</div>
                <h2 class="right-title">Model prediction</h2>
                <p class="right-desc">Based on writing patterns learned by the model.</p>

                <div class="result-stamp-wrap">
                    <div class="result-stamp {stamp_class}">{result["verdict"]}</div>
                    <div class="confidence">
                        <strong>{result["score"]:.1%}</strong> model confidence
                    </div>
                </div>

                <div class="score-row">
                    <div class="score-box fake">
                        <div class="label">FAKE</div>
                        <div class="value">{result["fake"]:.1%}</div>
                    </div>
                    <div class="score-box real">
                        <div class="label">REAL</div>
                        <div class="value">{result["real"]:.1%}</div>
                    </div>
                </div>

                <div class="limited-note">
                    <strong>REMEMBER</strong>
                    A verdict is a starting point. Read the original sources before sharing.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# Submitted / extracted text

if st.session_state.extracted:
    with st.expander("📄 View extracted / submitted text", expanded=False):
        extracted = st.session_state.extracted
        if extracted["headline"]:
            st.markdown(f"**{html.escape(extracted['headline'])}**")
        st.write(extracted["text"])


# Footer
st.markdown(
    """
    <div class="footer">
        <div>FIELDCHECK / VERIFICATION DESK</div>
        <div>A verdict is a starting point. Read the original sources before sharing.</div>
    </div>
    """,
    unsafe_allow_html=True,
)
