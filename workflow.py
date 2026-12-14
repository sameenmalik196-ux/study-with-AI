"""
workflow.py
Five-stage AI workflow engine for the AI Study Pack Generator.
Groq is accessed through its OpenAI-compatible API.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from openai import OpenAI

DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
MAX_SOURCE_CHARS = 75_000
MAX_RETRIES = 3


@dataclass
class WorkflowContext:
    """Shared memory passed between agents; each stage stores its output here."""
    source_text: str
    preferences: dict[str, Any]
    plan: dict[str, Any] = field(default_factory=dict)
    content: dict[str, Any] = field(default_factory=dict)
    assessment: dict[str, Any] = field(default_factory=dict)
    review: dict[str, Any] = field(default_factory=dict)
    final_pack: dict[str, Any] = field(default_factory=dict)
    stage_log: list[dict[str, str]] = field(default_factory=list)

    def log(self, stage: str, status: str, message: str = "") -> None:
        self.stage_log.append({
            "stage": stage,
            "status": status,
            "message": message,
            "time": time.strftime("%H:%M:%S"),
        })


def create_groq_client(api_key: Optional[str] = None) -> OpenAI:
    key = api_key or os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add it to Streamlit Cloud → Settings → Secrets."
        )
    return OpenAI(
        api_key=key,
        base_url="https://api.groq.com/openai/v1",
        timeout=120.0,
        max_retries=1,
    )


def _call_json_agent(
    client: OpenAI,
    model: str,
    agent_name: str,
    system_prompt: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Call an agent, parse JSON, validate the object, and retry on failure."""
    last_error: Optional[Exception] = None
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                temperature=0.25,
                response_format={"type": "json_object"},
                messages=messages,
            )
            raw = response.choices[0].message.content or ""
            result = json.loads(raw)

            if not isinstance(result, dict) or not result:
                raise ValueError("The agent returned an empty or invalid JSON object.")
            return result
        except Exception as exc:
            last_error = exc
            if attempt < MAX_RETRIES:
                time.sleep(min(attempt * 2, 5))
                messages = messages + [{
                    "role": "user",
                    "content": (
                        "Your previous response could not be parsed or accepted. "
                        "Return one complete, valid, non-empty JSON object only. "
                        f"Previous error: {str(exc)[:500]}"
                    ),
                }]

    raise RuntimeError(
        f"{agent_name} failed after {MAX_RETRIES} attempts. Last error: {last_error}"
    )


def planning_agent(client: OpenAI, model: str, ctx: WorkflowContext) -> dict[str, Any]:
    prompt = """
You are Stage 1: the Planning Agent in a personalized academic study workflow.
Create a learner-specific plan from the supplied material and preferences.
Return ONLY a JSON object with:
title, subject, audience_profile, learning_objectives (array),
topic_outline (array of objects with topic, subtopics, priority),
recommended_study_strategy (array), coverage_notes (array), assumptions (array).
Prioritize the supplied source. Do not claim unsupported details are in the source.
Match the student's level, difficulty, goal, time, language, and assessment style.
"""
    return _call_json_agent(client, model, "Planning Agent", prompt, {
        "learner_preferences": ctx.preferences,
        "source_material": ctx.source_text,
    })


def content_generation_agent(
    client: OpenAI, model: str, ctx: WorkflowContext
) -> dict[str, Any]:
    prompt = """
You are Stage 2: the Content Generation Agent.
Use the original source AND approved study plan to create clear teaching notes.
Return ONLY JSON with:
overview, topic_notes (objects: topic, explanation, key_points array, examples array),
key_terms (objects: term, definition), common_misconceptions (array),
quick_revision (array), source_gaps (array).
Explain at the requested learner level and in the requested language.
Cover the plan's objectives. Do not invent citations or pretend assumptions are facts.
Clearly distinguish general background knowledge from material in the source.
"""
    return _call_json_agent(client, model, "Content Generation Agent", prompt, {
        "learner_preferences": ctx.preferences,
        "source_material": ctx.source_text,
        "approved_study_plan": ctx.plan,
    })


def assessment_agent(client: OpenAI, model: str, ctx: WorkflowContext) -> dict[str, Any]:
    prompt = """
You are Stage 3: the Assessment Agent.
Create assessment questions from the source, plan, and generated notes.
Return ONLY JSON with:
flashcards: [{question, answer, topic}],
mcqs: [{question, options: {A,B,C,D}, correct_option, explanation, topic, difficulty}],
short_questions: [{question, model_answer, topic}],
long_questions: [{question, answer_outline: [], topic}].
Respect all requested counts and whether flashcards are enabled. If a count is zero,
return an empty array. Every MCQ must have four options and exactly one correct answer.
Avoid duplicate questions. Ground answers in the supplied source or clearly labelled
general knowledge; do not invent facts.
"""
    return _call_json_agent(client, model, "Assessment Agent", prompt, {
        "learner_preferences": ctx.preferences,
        "study_plan": ctx.plan,
        "generated_content": ctx.content,
        "source_material": ctx.source_text,
    })


def review_agent(client: OpenAI, model: str, ctx: WorkflowContext) -> dict[str, Any]:
    prompt = """
You are Stage 4: an independent Quality Review Agent.
Audit the plan, notes, and assessment against the original source and preferences.
Return ONLY JSON with:
quality_score (integer 0-100), overall_status ("pass" or "needs_revision"),
findings (array of {severity, area, issue, recommended_fix}),
coverage_check, factuality_check,
mcq_validation (array of {question_index, status, problem}),
revision_instructions (array).
Check factual consistency, coverage, duplicates, ambiguous wording, answer-key accuracy,
learner-level fit, requested counts, and whether content follows the plan.
Be rigorous but do not invent problems. A high score does not mean factual certainty.
"""
    return _call_json_agent(client, model, "Review Agent", prompt, {
        "source_material": ctx.source_text,
        "learner_preferences": ctx.preferences,
        "plan": ctx.plan,
        "content": ctx.content,
        "assessment": ctx.assessment,
    })


def refinement_agent(client: OpenAI, model: str, ctx: WorkflowContext) -> dict[str, Any]:
    prompt = """
You are Stage 5: the Refinement Agent and final editor.
Apply the review findings and assemble the complete final study pack.
Return ONLY JSON with:
final_markdown (a complete Markdown study pack), change_summary (array),
remaining_limitations (array).
Include a title, learner profile, learning objectives, organized notes, key terms,
quick revision, and only the requested assessment components with answers/explanations.
Respect requested counts. Correct actionable critical and major review findings.
Do not introduce unsupported claims. State important source gaps or limitations.
The final_markdown field must contain the actual complete study pack.
"""
    return _call_json_agent(client, model, "Refinement Agent", prompt, {
        "learner_preferences": ctx.preferences,
        "source_material": ctx.source_text,
        "plan": ctx.plan,
        "content": ctx.content,
        "assessment": ctx.assessment,
        "review_report": ctx.review,
    })


def run_study_workflow(
    source_text: str,
    preferences: dict[str, Any],
    progress_callback: Optional[Callable[[int, str, str], None]] = None,
    api_key: Optional[str] = None,
) -> WorkflowContext:
    """Run all five stages in sequence with shared context and stage-level errors."""
    if not source_text or not source_text.strip():
        raise ValueError("Study material is empty.")
    if not preferences or not preferences.get("topic"):
        raise ValueError("A topic is required in learner preferences.")

    ctx = WorkflowContext(
        source_text=source_text.strip()[:MAX_SOURCE_CHARS],
        preferences=preferences,
    )
    model = preferences.get("model") or DEFAULT_MODEL
    client = create_groq_client(api_key)

    stages = [
        ("planning", planning_agent, "Creating a personalized learning plan", "plan"),
        ("content_generation", content_generation_agent, "Generating structured notes", "content"),
        ("assessment", assessment_agent, "Creating practice questions and flashcards", "assessment"),
        ("review", review_agent, "Checking quality, coverage, and answer keys", "review"),
        ("refinement", refinement_agent, "Applying feedback and assembling final pack", "final_pack"),
    ]

    for number, (name, agent, description, field_name) in enumerate(stages, start=1):
        ctx.log(name, "running", description)
        if progress_callback:
            progress_callback(number, name, description)
        try:
            result = agent(client, model, ctx)
            if not isinstance(result, dict) or not result:
                raise ValueError("Stage returned no usable JSON object.")
            if field_name == "final_pack" and not str(result.get("final_markdown", "")).strip():
                raise ValueError("Refinement stage did not return final_markdown.")
            setattr(ctx, field_name, result)
            ctx.log(name, "success", "Stage completed successfully.")
        except Exception as exc:
            ctx.log(name, "failed", str(exc)[:1000])
            raise RuntimeError(f"Workflow stopped at {name}: {exc}") from exc

    if progress_callback:
        progress_callback(5, "complete", "All five stages completed.")
    return ctx
