"""Streamlit teaching prototype for classifying web requests and logs."""

import logging
from threading import Lock

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError
from transformers import pipeline

PATCH = "v1"
STUDENT_ID = "21328326"
MODEL_ID = "FoldedMoon/web-attack-detection-distilroberta"
MAX_LENGTH = 512
MAX_CHARACTERS = 50_000
LABELS = {0: "BENIGN", 1: "PAYLOAD"}
DISCLAIMER = "This application is a teaching prototype, not a production security control."
LOGGER = logging.getLogger(__name__)


def get_hf_token() -> str | bool:
    """Return the token from Streamlit secrets, or False for public access."""
    try:
        return st.secrets.get("HF_TOKEN") or False
    except (FileNotFoundError, StreamlitSecretNotFoundError):
        return False


@st.cache_resource(show_spinner=False)
def load_classifier():
    """Load the fine-tuned CPU pipeline and return it with an inference lock."""
    classifier = pipeline(
        "text-classification",
        model=MODEL_ID,
        tokenizer=MODEL_ID,
        device="cpu",
        model_kwargs={"low_cpu_mem_usage": False},
        token=get_hf_token(),
        trust_remote_code=False,
    )
    if classifier.model.config.id2label != LABELS:
        raise ValueError("Unexpected model label mapping.")
    return classifier, Lock()


def validate_input(text: str) -> None:
    """Raise ValueError if text is blank or exceeds the character safety limit."""
    if not text.strip():
        raise ValueError("Enter a request, URL path, query string or log entry.")
    if len(text) > MAX_CHARACTERS:
        raise ValueError(f"Input exceeds {MAX_CHARACTERS:,} characters. Please shorten it.")


def classify_text(text: str) -> dict:
    """Return the predicted label, confidence, token count and truncation status for text."""
    validate_input(text)
    classifier, lock = load_classifier()
    with lock:
        # Preserve request syntax, including case, punctuation and whitespace.
        tokens = classifier.tokenizer(
            text, add_special_tokens=True, truncation=False, verbose=False
        )["input_ids"]
        token_count = len(tokens)
        prediction = classifier(text, truncation=True, max_length=MAX_LENGTH)[0]
    label = prediction["label"]
    score = float(prediction["score"])
    if label not in LABELS.values() or not 0.0 <= score <= 1.0:
        raise ValueError("Unexpected model output.")
    return {
        "label": label,
        "confidence": score,
        "token_count": token_count,
        "truncated": token_count > MAX_LENGTH,
    }


def display_result(result: dict) -> None:
    """Display the classification result and limitations for a business user."""
    st.subheader("Classification result")
    if result["truncated"]:
        st.warning(
            f"Input contains {result['token_count']:,} tokens. Only the first "
            f"{MAX_LENGTH} tokens (including special tokens) were available to the model. "
            "Review the omitted content separately; this result covers only the retained portion."
        )
    label = result["label"]
    score = result["confidence"]
    left, right = st.columns(2)
    left.metric("Predicted label", label)
    right.metric("Model confidence", f"{score:.4%}")
    st.progress(score)
    if label == "PAYLOAD":
        st.error("Potential attack detected. Review the request before taking action.")
    else:
        st.success("Request classified as benign. This does not guarantee that it is safe.")
    st.caption("Model confidence is not a calibrated probability of correctness.")
    st.caption(f"Input tokens: {result['token_count']:,} | Limit: {MAX_LENGTH}")


def render_sidebar() -> None:
    """Display the model identity, operating limits and usage guidance."""
    with st.sidebar:
        st.header("Model information")
        st.markdown(f"[Fine-tuned DistilRoBERTa](https://huggingface.co/{MODEL_ID})")
        st.write("Device: CPU")
        st.write(f"Maximum token length: {MAX_LENGTH}")
        st.write("BENIGN: predicted normal request")
        st.write("PAYLOAD: predicted potential attack")
        st.caption("Paste text only. The app does not visit URLs or execute requests.")
        st.caption("Do not include passwords, access tokens or confidential log data.")


def main() -> None:
    """Render the Streamlit app and handle input, inference and user-facing errors."""
    print(f"Patch {PATCH}", flush=True)
    st.set_page_config(page_title="Web Attack Detection", layout="centered")
    st.title("Web Attack Detection")
    st.caption(f"Student ID: {STUDENT_ID}")
    st.info(DISCLAIMER)
    render_sidebar()

    with st.form("request_form"):
        text = st.text_area(
            "Request or log text",
            height=200,
            placeholder="Paste an HTTP request, URL path, query string or log entry.",
        )
        submitted = st.form_submit_button("Analyze request", type="primary")

    if not submitted:
        return

    try:
        validate_input(text)
    except ValueError as error:
        st.warning(str(error))
        return

    try:
        with st.spinner("Loading model and analyzing request..."):
            result = classify_text(text)
    except Exception as error:
        # Log only the exception type to avoid exposing credentials or input text.
        LOGGER.error("Classification failed: %s", type(error).__name__)
        st.error("Model loading or classification failed. Check the model access, dependencies and server logs, then retry.")
        return

    display_result(result)


if __name__ == "__main__":
    main()
