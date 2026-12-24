from pathlib import Path

import joblib
import streamlit as st

MODEL_PATH = Path(__file__).parent / "fake_news_model.joblib"

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")


@st.cache_resource  # load the model once, not on every click
def load_model():
    return joblib.load(MODEL_PATH)


# Page design 
st.markdown(
    """
    <style>
    .block-container {max-width: 720px; padding-top: 3rem;}
    .stButton button {border-radius: 10px; font-weight: 600;}
    textarea, input {border-radius: 10px !important;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📰 Fake News Detector")
st.caption("Paste a news article and see how the model classifies it.")

if not MODEL_PATH.exists():
    st.error("Model not found. Put fake_news_model.joblib in the same folder as this app.")
    st.stop()

model = load_model()

title = st.text_input("Headline", placeholder="Paste the headline")
body = st.text_area("Article text", height=250, placeholder="Paste the full article (English)")

# Prediction 
if st.button("Analyze article", type="primary", use_container_width=True):
    # Combine the text the same way as in the notebook
    content = (title.strip() + " " + body.strip()).strip()

    if not content:
        st.warning("Please enter a headline or some article text.")
        st.stop()

    if len(content.split()) < 50:
        st.info("This text is short, so the result may be unreliable.")

    prediction = int(model.predict([content])[0])
    probabilities = model.predict_proba([content])[0]  # order: [Fake, Real]
    confidence = float(probabilities[prediction])

    if prediction == 1:
        st.success(f"**Likely Real** · {confidence:.1%} model confidence")
    else:
        st.error(f"**Likely Fake** · {confidence:.1%} model confidence")

    fake_col, real_col = st.columns(2)
    fake_col.metric("Fake", f"{probabilities[0]:.1%}")
    fake_col.progress(float(probabilities[0]))
    real_col.metric("Real", f"{probabilities[1]:.1%}")
    real_col.progress(float(probabilities[1]))

st.divider()
st.caption(
    "Educational project. The model learns writing patterns from its training data. "
    "It does not check facts."
)
