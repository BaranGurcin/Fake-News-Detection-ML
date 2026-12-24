from pathlib import Path

import joblib
import streamlit as st
import trafilatura

MODEL_PATH = Path(__file__).parent / "fake_news_model.joblib"

st.set_page_config(page_title="Fake News Detector", page_icon="📰")


@st.cache_resource  # load the model once
def load_model():
    return joblib.load(MODEL_PATH)


def read_article(url):
    """Download a page and return (headline, article text)."""
    page = trafilatura.fetch_url(url)
    if not page:
        return "", ""
    meta = trafilatura.extract_metadata(page)
    headline = (meta.title if meta else "") or ""
    text = trafilatura.extract(page, include_comments=False) or ""
    return headline, text


def show_result(headline, text):
    # Same way of combining text as in the notebook
    content = (headline.strip() + " " + text.strip()).strip()
    if len(content.split()) < 50:
        st.info("This text is short, so the result may be unreliable.")

    probabilities = model.predict_proba([content])[0]  # order: [Fake, Real]
    fake, real = float(probabilities[0]), float(probabilities[1])

    verdict, color, score = (
        ("Likely real", "#08783e", real) if real > fake else ("Likely fake", "#c81e1e", fake)
    )
    st.markdown(
        f'<div class="stamp" style="color:{color}">{verdict}'
        f"<small>{score:.1%} model confidence</small></div>",
        unsafe_allow_html=True,
    )

    fake_col, real_col = st.columns(2)
    fake_col.metric("Fake", f"{fake:.1%}")
    real_col.metric("Real", f"{real:.1%}")


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,500;6..72,800&display=swap');
    .block-container {max-width: 720px;}
    .masthead {text-align: center; border-top: 6px solid #000; border-bottom: 3px double #000;
        padding: 1rem 0; margin-bottom: 1.5rem;}
    .masthead div {font: 800 clamp(2.2rem, 8vw, 3.8rem)/1.05 'Newsreader', Georgia, serif;}
    .masthead p {font: 500 1.1rem 'Newsreader', Georgia, serif; margin: .5rem 0 0;}
    .stButton button {width: 100%; border-radius: 0; background: #000; color: #fff;
        border: 2px solid #000;}
    .stButton button:hover {background: #1537d1; border-color: #1537d1; color: #fff;}
    .stamp {width: fit-content; margin: 1.5rem auto; padding: .6rem 1.8rem; text-align: center;
        border: 6px double currentColor; transform: rotate(-4deg);
        font: 800 2.4rem 'Newsreader', Georgia, serif;}
    .stamp small {display: block; font-size: 1rem;}
    </style>
    <div class="masthead">
        <div>Fake News Detector</div>
        <p>Real or fake? Check the story before you share it.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not MODEL_PATH.exists():
    st.error("Put fake_news_model.joblib in the same folder as app.py.")
    st.stop()

model = load_model()
url_tab, text_tab = st.tabs(["🔗 From URL", "📝 Paste text"])

with url_tab:
    url = st.text_input("Article URL", placeholder="https://...").strip()
    if st.button("Analyze URL", type="primary"):
        if not url.startswith(("http://", "https://")):
            st.warning("Enter a full link starting with http:// or https://")
        else:
            with st.spinner("Reading the article..."):
                headline, text = read_article(url)
            if not text:
                st.error("Couldn't read this page. Use the Paste text tab instead.")
            else:
                show_result(headline, text)
                with st.expander("Check the extracted text"):
                    st.subheader(headline)
                    st.write(text)

with text_tab:
    headline_input = st.text_input("Headline")
    body_input = st.text_area("Article text", height=250)
    if st.button("Analyze text", type="primary"):
        if not (headline_input.strip() or body_input.strip()):
            st.warning("Enter a headline or some article text.")
        else:
            show_result(headline_input, body_input)

st.divider()
st.caption("Educational project. It learns writing patterns and does not check facts.")
