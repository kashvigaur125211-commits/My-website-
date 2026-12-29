"""BIT — Educational Medical Imaging Assistant powered STRICTLY by Google Gemma 4.

Allowed models ONLY:
  - gemma-4-26b-a4b-it (primary)
  - gemma-4-31b-it     (one-time fallback)

Features:
- Real multimodal (image + text) requests via Google's official `google-genai` SDK
  for approved synthetic/non-identifiable teaching images.
- Metadata-only mode for local clinical research / private uploaded images.
- Bounded exponential-delay retries on HTTP 503 / high-demand overload, followed by
  a one-time fallback to the secondary permitted Gemma 4 model.
- Clear error classification (missing API key, auth error, quota, timeout, 503, etc.).
- Never fabricates AI responses and never logs or exposes GEMINI_API_KEY.
"""
from __future__ import annotations

import os
import time
from typing import Any

import config


class BitError(Exception):
    """Structured error raised by BIT with safe user-facing messages."""

    def __init__(self, code: str, message: str, http_status: int = 502, retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = http_status
        self.retryable = retryable

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": self.message,
            "error_code": self.code,
            "retryable": self.retryable,
        }


def is_api_key_configured() -> bool:
    return bool(os.getenv("GEMINI_API_KEY", "").strip())


def _classify_exception(exc: Exception) -> tuple[str, str, int, bool]:
    """Map Google SDK / HTTP exceptions into clear, distinct error categories."""
    raw = str(exc)
    low = raw.lower()
    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)

    if status_code == 503 or "503" in low or "unavailable" in low or "high demand" in low or "overloaded" in low:
        return (
            "503_UNAVAILABLE",
            "BIT (Gemma 4) is temporarily unavailable due to high demand. Your viewer, slices, and annotations remain fully active.",
            503,
            True,
        )
    if status_code == 429 or "429" in low or "quota" in low or "resource_exhausted" in low or "rate limit" in low:
        return (
            "QUOTA_EXCEEDED",
            "The API rate limit or quota has been reached for your GEMINI_API_KEY. Wait briefly or check your Google AI Studio quota.",
            429,
            True,
        )
    if (
        status_code in (401, 403)
        or "api_key_invalid" in low
        or "api key not valid" in low
        or "permission_denied" in low
        or "unauthorized" in low
    ):
        return (
            "AUTH_ERROR",
            "The configured GEMINI_API_KEY was rejected or lacks permission for Gemma 4. Verify your local .env key (do not share it).",
            401,
            False,
        )
    if "timeout" in low or "timed out" in low or "deadline_exceeded" in low or status_code == 504:
        return (
            "TIMEOUT",
            "The request to Gemma 4 timed out. Please retry in a moment.",
            504,
            True,
        )
    if "connection" in low or "dns" in low or "network" in low or "getaddrinfo" in low:
        return (
            "NETWORK_ERROR",
            "Unable to reach the Google AI API. Check your internet connection and firewall settings.",
            503,
            True,
        )
    if status_code == 400 or "invalid_argument" in low:
        return (
            "BAD_REQUEST",
            "The request could not be processed by Gemma 4. Try shortening your question or switching to a synthetic teaching scan.",
            400,
            False,
        )
    if status_code == 404 or "not found" in low:
        return (
            "MODEL_NOT_FOUND",
            "The requested Gemma 4 model endpoint was not found for this API key/region.",
            404,
            False,
        )
    return (
        "OTHER_ERROR",
        "BIT encountered an unexpected API error while contacting Gemma 4. Non-AI viewer features remain unaffected.",
        502,
        True,
    )


def _build_educational_prompt(
    question: str,
    case_context: dict[str, Any],
    recent_history: list[dict[str, Any]],
    image_included: bool,
) -> str:
    """Construct a structured, grounded educational prompt distinguishing reference facts from AI interpretation."""
    lines = [
        "You are BIT, the friendly, rigorous medical imaging education assistant inside anotBLiss.",
        "Strict rules:",
        "- Educational and research explanations ONLY. Never diagnose a patient, prescribe treatment, or claim clinical accuracy.",
        "- Clearly separate VERIFIED REFERENCE FACTS (provided below) from your AI EDUCATIONAL EXPLANATION.",
        "- Be transparent about uncertainty and missing context (e.g., lack of clinical history, sequence parameters, pathology, or full 3D context).",
        "- Never invent pixel coordinates, lesion counts, or structures not supported by the reference metadata or visible image.",
        "- Keep answers clear, well-structured, concise, and approachable for students and researchers.",
        "",
        "=== ACTIVE CASE REFERENCE METADATA ===",
        f"Case Title: {case_context.get('title', 'Unknown')}",
        f"Organ: {case_context.get('organ', 'Unknown')}",
        f"Modality: {case_context.get('modality', 'Unknown')}",
        f"Dataset Source: {case_context.get('dataset_name', 'Unknown')}",
        f"Data Category: {case_context.get('data_type', 'Unknown')}",
        f"Dimensions: {case_context.get('dimensions', 'Unknown')}",
        f"Image Attached to API Call: {'Yes (approved synthetic/non-identifiable teaching image)' if image_included else 'No (kept local for privacy; answer from verified reference metadata only and state this clearly)'}",
    ]

    if case_context.get("slice_label"):
        lines.append(f"Current Slice / Frame: {case_context['slice_label']}")

    if case_context.get("classification_summary"):
        lines.append(f"Classification (Reference): {case_context['classification_summary']}")

    if case_context.get("segmentation_status"):
        lines.append(f"Segmentation Status: {case_context['segmentation_status']}")

    if case_context.get("present_labels"):
        label_strs = [
            f"- {lbl['name']} (label {lbl['id']}): {lbl.get('pixel_count', '?')} px on current slice"
            for lbl in case_context["present_labels"]
        ]
        lines.append("Verified Labels Visible on Current Slice:\n" + "\n".join(label_strs))

    sel = case_context.get("selected_structure")
    if sel:
        lines.append(
            f"Currently Highlighted Structure: {sel.get('name')} | Location: {sel.get('location', '')} | "
            f"Reference Note: {sel.get('features', '')}"
        )

    manual = case_context.get("manual_annotations") or []
    if manual:
        m_strs = [f"- User manual mark '{m.get('label')}' ({m.get('shape_type')}): {m.get('note', '')}" for m in manual[:8]]
        lines.append("User Manual Marks (UNVERIFIED, created by learner):\n" + "\n".join(m_strs))

    if case_context.get("limitations"):
        lines.append(f"Known Limitations: {case_context['limitations']}")

    if recent_history:
        lines.append("\n=== RECENT CONVERSATION ===")
        for msg in recent_history[-6:]:
            role_label = "Learner" if msg["role"] == "user" else "BIT"
            lines.append(f"{role_label}: {msg['content'][:600]}")

    lines.append(f"\n=== LEARNER QUESTION ===\n{question.strip()}")
    lines.append(
        "\nFormat your answer using short headings or bullet points where helpful, explicitly noting what is a "
        "verified reference fact vs. an educational AI explanation, and include a brief note on what information is missing."
    )
    return "\n".join(lines)


def _extract_response_text(response: Any) -> str:
    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()
    candidates = getattr(response, "candidates", None) or []
    chunks: list[str] = []
    for cand in candidates:
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            t = getattr(part, "text", None)
            if isinstance(t, str) and t.strip():
                chunks.append(t.strip())
    return "\n".join(chunks).strip()


def ask_bit(
    question: str,
    case_context: dict[str, Any],
    recent_history: list[dict[str, Any]] | None = None,
    image_bytes: bytes | None = None,
    image_mime: str = "image/png",
    request_timeout_s: float = 35.0,
) -> dict[str, Any]:
    """Send a grounded educational request to Gemma 4 with 503 retry + one-time fallback."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise BitError(
            "MISSING_API_KEY",
            "GEMINI_API_KEY is not configured on the server. Add it to your local .env file and restart anotBLiss to enable BIT. All viewer and dataset tools still work.",
            http_status=503,
            retryable=False,
        )

    q = (question or "").strip()
    if not q:
        raise BitError("BAD_REQUEST", "Please enter a question for BIT.", http_status=400, retryable=False)
    if len(q) > 2000:
        raise BitError("BAD_REQUEST", "Please keep questions under 2,000 characters.", http_status=400, retryable=False)

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise BitError(
            "SDK_MISSING",
            "The official google-genai Python package is not installed. Run: pip install google-genai",
            http_status=500,
            retryable=False,
        ) from exc

    # Enforce strict permitted model allow-list
    primary_model = config.GEMMA_PRIMARY_MODEL
    fallback_model = config.GEMMA_FALLBACK_MODEL
    for m in (primary_model, fallback_model):
        if m not in config.ALLOWED_GEMMA_MODELS:
            raise BitError("MODEL_NOT_ALLOWED", "Configured AI model is not permitted.", http_status=500, retryable=False)

    image_included = bool(image_bytes)
    prompt_text = _build_educational_prompt(q, case_context, recent_history or [], image_included)

    contents: list[Any] = [prompt_text]
    if image_bytes:
        contents.append(types.Part.from_bytes(data=image_bytes, mime_type=image_mime))

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=int(request_timeout_s * 1000)),
    )

    # Bounded retry plan:
    #   Primary (gemma-4-26b-a4b-it): attempt 1, wait 1.5s, attempt 2, wait 3.0s, attempt 3
    #   One-time fallback (gemma-4-31b-it): attempt 1 (and if 503, wait 2.0s and 1 final retry)
    plan: list[tuple[str, float]] = [
        (primary_model, 0.0),
        (primary_model, 1.5),
        (primary_model, 3.0),
        (fallback_model, 1.0),
        (fallback_model, 2.0),
    ]

    attempts_made = 0
    used_fallback = False
    last_error: tuple[str, str, int, bool] | None = None

    for model_name, delay_s in plan:
        if delay_s > 0:
            time.sleep(delay_s)
        attempts_made += 1
        if model_name == fallback_model:
            used_fallback = True
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=0.35,
                    max_output_tokens=1024,
                ),
            )
            answer = _extract_response_text(response)
            if not answer:
                raise BitError(
                    "EMPTY_RESPONSE",
                    "Gemma 4 returned an empty response. Please try rephrasing your question.",
                    http_status=502,
                    retryable=True,
                )
            return {
                "answer": answer,
                "model_used": model_name,
                "used_fallback": used_fallback,
                "attempts": attempts_made,
                "image_sent": image_included,
            }
        except BitError:
            raise
        except Exception as exc:
            code, msg, http_status, retryable = _classify_exception(exc)
            last_error = (code, msg, http_status, retryable)
            # Only retry on 503 / overload errors; surface auth/quota/key/bad-request immediately
            if code == "503_UNAVAILABLE":
                continue
            raise BitError(code, msg, http_status=http_status, retryable=retryable) from exc

    if last_error:
        code, msg, http_status, retryable = last_error
        raise BitError(
            code,
            f"{msg} (Tried {primary_model} with retries and fallback {fallback_model}.)",
            http_status=http_status,
            retryable=retryable,
        )
    raise BitError(
        "503_UNAVAILABLE",
        "BIT (Gemma 4) is temporarily unavailable. Please try again in a moment.",
        http_status=503,
        retryable=True,
    )
