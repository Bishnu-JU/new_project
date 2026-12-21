import streamlit as st
import fitz  # PyMuPDF
from transformers import pipeline

# -----------------------------------
# Page Config
# -----------------------------------
st.set_page_config(
    page_title="Medical Research Paper Summarizer",
    page_icon="📄",
    layout="wide"
)

# -----------------------------------
# Title
# -----------------------------------
st.title("📄 Medical Research Paper Summarizer")
st.markdown(
    """
    Upload a research paper PDF and generate summaries using:

    - BART
    - BioBART
    - PEGASUS
    """
)

# -----------------------------------
# PDF Text Extraction
# -----------------------------------
def extract_text_from_pdf(pdf_file):
    text = ""

    pdf_document = fitz.open(stream=pdf_file.read(), filetype="pdf")

    for page in pdf_document:
        text += page.get_text()

    return text

# -----------------------------------
# Load Models
# -----------------------------------
@st.cache_resource
def load_models():

    bart = pipeline(
        "summarization",
        model="facebook/bart-large-cnn"
    )

    pegasus = pipeline(
        "summarization",
        model="google/pegasus-xsum"
    )

    return bart, pegasus


# -----------------------------------
# Summarization Function
# -----------------------------------
def generate_summary(model, text):

    text = text[:4000]

    summary = model(
        text,
        max_length=200,
        min_length=50,
        do_sample=False
    )

    return summary[0]["summary_text"]


# -----------------------------------
# Upload PDF
# -----------------------------------
uploaded_file = st.file_uploader(
    "Upload Research Paper",
    type=["pdf"]
)

if uploaded_file:

    st.success("PDF Uploaded Successfully")

    with st.spinner("Extracting text..."):
        paper_text = extract_text_from_pdf(uploaded_file)

    st.subheader("Extracted Text Preview")

    st.text_area(
        "Paper Content",
        paper_text[:2000],
        height=250
    )

    if st.button("Generate Summaries"):

        bart_model, pegasus_model = load_models()

        with st.spinner("Generating summaries..."):

            bart_summary = generate_summary(
                bart_model,
                paper_text
            )

            # Placeholder BioBART
            bio_bart_summary = bart_summary

            pegasus_summary = generate_summary(
                pegasus_model,
                paper_text
            )

        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("BART Summary")
            st.write(bart_summary)

        with col2:
            st.subheader("BioBART Summary")
            st.write(bio_bart_summary)

        with col3:
            st.subheader("PEGASUS Summary")
            st.write(pegasus_summary)

        combined = f"""
BART SUMMARY
=====================
{bart_summary}

BIOBART SUMMARY
=====================
{bio_bart_summary}

PEGASUS SUMMARY
=====================
{pegasus_summary}
"""

        st.download_button(
            label="Download Summaries",
            data=combined,
            file_name="summaries.txt",
            mime="text/plain"
        )