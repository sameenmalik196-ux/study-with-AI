"""
AI Study Pack Generator
Streamlit frontend + Groq API + five-stage workflow.py engine.
Run locally: streamlit run app.py
"""

from __future__ import annotations

import io
import os
from typing import Any

import streamlit as st
from docx import Document
from openai import OpenAI
from pypdf import PdfReader

import workflow

APP_TITLE = "AI Study Pack Generator"
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
MAX_SOURCE_CHARS = 75_000

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


def get_groq_api_key() -> str | None:
    key = os.getenv("GROQ_API_KEY")
    if key:
        return key
    try:
        return st.secrets.get("GROQ_API_KEY")
    except Exception:
        return None


def extract_uploaded_file(uploaded_file: Any) -> str:
    if uploaded_file is None:
        return ""
    name = uploaded_file.name.lower()
    raw = uploaded_file.getvalue()

    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw))
        extracted = "\n".join(page.extract_text() or "" for page in reader.pages)
    elif name.endswith(".docx"):
        document = Document(io.BytesIO(raw))
        parts = [p.text for p in document.paragraphs if p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text.strip() for cell in row.cells))
        extracted = "\n".join(parts)
    elif name.endswith(".txt"):
        extracted = raw.decode("utf-8", errors="replace")
    else:
        raise ValueError("Unsupported file. Upload a PDF, DOCX, or TXT file.")

    extracted = extracted.strip()
    if not extracted:
        raise ValueError(
            "No readable text was extracted. Scanned PDFs need OCR; alternatively paste the text."
        )
    return extracted[:MAX_SOURCE_CHARS]


def render_stage_log(stage_log: list[dict[str, str]]) -> None:
    if stage_log:
        st.dataframe(stage_log, use_container_width=True, hide_index=True)


st.title("📚 AI Study Pack Generator")
st.caption(
    "A multi-agent learning assistant: Planning → Content Generation → "
    "Assessment → Review → Refinement."
)

with st.sidebar:
    st.header("Personalize your study pack")
    subject = st.text_input("Subject / course", placeholder="e.g. Pathology")
    topic = st.text_input("Topic / chapter", placeholder="e.g. Lung cancer")
    student_level = st.selectbox(
        "Student level",
        ["High school", "College", "Undergraduate", "Postgraduate", "Professional"],
        index=2,
    )
    difficulty = st.select_slider(
        "Difficulty", options=["Beginner", "Easy", "Medium", "Challenging", "Advanced"],
        value="Medium",
    )
    goal = st.selectbox(
        "Learning goal",
        ["Understand concepts", "Prepare for an exam", "Quick revision",
         "Deep learning", "Assignment preparation"],
    )
    study_time = st.selectbox(
        "Available study time",
        ["Under 1 hour", "1–3 hours", "1 day", "1 week", "Flexible"],
        index=1,
    )
    language = st.selectbox("Output language", ["English", "Urdu", "Simple English"])
    assessment_style = st.selectbox(
        "Assessment style",
        ["Mixed", "University exam", "MCQ-based", "Short and long answers",
         "Conceptual", "Clinical/application-based"],
    )
    model = st.text_input(
        "Groq model ID",
        value=DEFAULT_MODEL,
        help="Use a model ID enabled for your Groq account.",
    )
    st.divider()
    st.subheader("Study pack contents")
    include_flashcards = st.checkbox("Include flashcards", value=True)
    flashcard_count = st.number_input(
        "Flashcards", min_value=0, max_value=30, value=10,
        disabled=not include_flashcards,
    )
    mcq_count = st.number_input("MCQs", min_value=0, max_value=40, value=10)
    short_count = st.number_input("Short questions", min_value=0, max_value=30, value=5)
    long_count = st.number_input("Long questions", min_value=0, max_value=20, value=3)

st.subheader("1. Add your learning material")
st.write("Upload course material, paste lecture notes, or generate a pack from a topic.")
uploaded_file = st.file_uploader(
    "Upload study material", type=["pdf", "docx", "txt"]
)
pasted_text = st.text_area(
    "Paste lecture notes or source text",
    height=200,
    placeholder="Paste your lecture notes, textbook excerpt, or topic information...",
)

with st.expander("How the AI workflow works"):
    st.markdown(
        """
        1. **Planning:** creates learning objectives and a topic outline.
        2. **Content generation:** writes structured notes using the plan.
        3. **Assessment:** creates requested flashcards and exam questions.
        4. **Review:** checks coverage, consistency, question quality, and answer keys.
        5. **Refinement:** applies review feedback and assembles the final pack.

        Each agent receives the relevant earlier outputs through a shared workflow context.
        """
    )

generate = st.button("Generate my study pack", type="primary", use_container_width=True)

if generate:
    if not subject.strip():
        st.error("Enter your subject in the sidebar.")
        st.stop()
    if not topic.strip():
        st.error("Enter your topic or chapter in the sidebar.")
        st.stop()
    if not model.strip():
        st.error("Enter a Groq model ID.")
        st.stop()

    api_key = get_groq_api_key()
    if not api_key:
        st.error('GROQ_API_KEY is missing. Add it in Streamlit → App settings → Secrets.')
        st.code('GROQ_API_KEY = "your_groq_api_key"')
        st.stop()

    try:
        file_text = extract_uploaded_file(uploaded_file) if uploaded_file else ""
    except Exception as exc:
        st.error(f"Could not read uploaded file: {exc}")
        st.stop()

    source_parts = [f"Subject: {subject.strip()}", f"Topic: {topic.strip()}"]
    if pasted_text.strip():
        source_parts.append("Pasted study material:\n" + pasted_text.strip())
    if file_text:
        source_parts.append("Uploaded study material:\n" + file_text)
    if not pasted_text.strip() and not file_text:
        source_parts.append(
            "No lecture notes were provided. Create an educational study pack "
            "about this topic using established knowledge. Clearly label material "
            "that the student should verify against their course sources."
        )
    source_text = "\n\n".join(source_parts)[:MAX_SOURCE_CHARS]

    preferences = {
        "subject": subject.strip(),
        "topic": topic.strip(),
        "student_level": student_level,
        "difficulty": difficulty,
        "goal": goal,
        "available_study_time": study_time,
        "language": language,
        "assessment_style": assessment_style,
        "include_flashcards": include_flashcards,
        "flashcard_count": int(flashcard_count) if include_flashcards else 0,
        "mcq_count": int(mcq_count),
        "short_question_count": int(short_count),
        "long_question_count": int(long_count),
        "model": model.strip(),
    }

    st.subheader("2. AI workflow execution")
    progress = st.progress(0)
    status = st.empty()
    stage_labels = [
        "Planning Agent", "Content Generation Agent", "Assessment Agent",
        "Review Agent", "Refinement Agent",
    ]
    stage_status = st.empty()
    stage_status.markdown("\n".join(f"- ⏳ {label}" for label in stage_labels))

    completed = set()

    def update_progress(number: int, stage_name: str, description: str) -> None:
        if stage_name != "complete":
            completed.add(number)
        progress.progress(min(len(completed) / 5, 0.99))
        status.info(f"**{stage_name.replace('_', ' ').title()}** — {description}")
        stage_status.markdown("\n".join(
            f"- {'✅' if i in completed else ('🔄' if i == number else '⏳')} {label}"
            for i, label in enumerate(stage_labels, start=1)
        ))

    try:
        with st.spinner("The five AI agents are working. This may take a few minutes..."):
            context = workflow.run_study_workflow(
                source_text=source_text,
                preferences=preferences,
                progress_callback=update_progress,
                api_key=api_key,
            )
        progress.progress(1.0)
        status.success("All five workflow stages completed.")
        st.session_state["study_pack_context"] = context
        st.session_state["study_pack_markdown"] = context.final_pack["final_markdown"]
        st.session_state["study_pack_subject"] = subject.strip()
        st.session_state["study_pack_topic"] = topic.strip()
    except Exception as exc:
        status.empty()
        st.error(f"Study pack generation failed: {exc}")
        st.warning(
            "Check your Groq API key, model ID, account limits, internet connection, "
            "and that workflow.py is in the same GitHub repository as app.py."
        )

if st.session_state.get("study_pack_markdown"):
    st.divider()
    st.subheader("3. Your personalized study pack")
    context = st.session_state["study_pack_context"]
    final_markdown = st.session_state["study_pack_markdown"]

    st.download_button(
        "Download study pack (.md)",
        data=final_markdown.encode("utf-8"),
        file_name="AI_Study_Pack.md",
        mime="text/markdown",
        use_container_width=True,
    )

    tabs = st.tabs([
        "Final Study Pack", "Study Plan", "Generated Notes",
        "Assessment", "Quality Review", "Workflow Log",
    ])
    with tabs[0]:
        st.markdown(final_markdown)
    with tabs[1]:
        st.json(context.plan)
    with tabs[2]:
        st.json(context.content)
    with tabs[3]:
        st.json(context.assessment)
    with tabs[4]:
        score = context.review.get("quality_score", "N/A")
        st.metric("AI review score", score if isinstance(score, (int, float)) else str(score))
        st.write("Review status:", context.review.get("overall_status", "Not provided"))
        st.json(context.review)
    with tabs[5]:
        render_stage_log(context.stage_log)

    st.caption(
        "AI-generated educational material can contain errors. Verify important "
        "facts against your course textbook, lecturer's notes, and official references."
    )

st.divider()
st.caption("AI Study Pack Generator | Python · Streamlit · Groq · Multi-stage AI workflow")
