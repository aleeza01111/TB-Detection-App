"""LLM explanation service reading NVIDIA_API_KEY (or OPENROUTER_API_KEY) with fallback."""

from __future__ import annotations

import logging
import os
from typing import Tuple

from openai import OpenAI

logger = logging.getLogger(__name__)

DISCLAIMER = "Screening aid only, not a medical diagnosis."
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
NVIDIA_NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"


def _fallback_explanation(label: str, confidence: float) -> str:
    """Return safe, plain-language screening guidance when the LLM API is unavailable."""
    pct = f"{confidence * 100:.1f}%"
    if label == "TB":
        return (
            f"Summary: The screening model flagged patterns consistent with possible pulmonary "
            f"tuberculosis (TB) with {pct} confidence. The Grad-CAM heatmap highlights the chest "
            f"X-ray regions that contributed most strongly to this screening result.\n\n"
            f"Next Steps:\n"
            f"- Schedule an evaluation with a licensed clinician or pulmonologist promptly.\n"
            f"- Standard confirmatory testing typically includes sputum AFB smear microscopy, "
            f"a molecular NAAT test (such as GeneXpert MTB/RIF), and a formal radiologist read.\n"
            f"- If you have a persistent cough, fever, night sweats, or weight loss, ask a clinician "
            f"about respiratory precautions while awaiting test results.\n\n"
            f"Note: {DISCLAIMER}"
        )
    return (
        f"Summary: The screening model classified this chest X-ray as Normal with {pct} "
        f"confidence, meaning it did not detect strong visual patterns associated with pulmonary "
        f"tuberculosis. The Grad-CAM map shows the regions given the highest weight during assessment.\n\n"
        f"Next Steps:\n"
        f"- If this scan was part of routine screening and you feel well, share the image with "
        f"your healthcare provider for routine record-keeping.\n"
        f"- If you have symptoms (cough lasting >2 weeks, fever, night sweats, chest pain, or "
        f"unexplained weight loss), still seek a medical evaluation, as automated screening can miss "
        f"subtle or early findings.\n\n"
        f"Note: {DISCLAIMER}"
    )


def _resolve_api_config() -> Tuple[str, str, str]:
    """Resolve (api_key, base_url, model_name) strictly from environment variables."""
    api_key = (
        os.getenv("NVIDIA_API_KEY", "").strip()
        or os.getenv("OPENROUTER_API_KEY", "").strip()
    )
    model_name = (
        os.getenv("NVIDIA_MODEL", "").strip() or "nvidia/nemotron-3.5-lightning:free"
    )
    base_url = os.getenv("LLM_BASE_URL", "").strip()
    if not base_url:
        base_url = (
            NVIDIA_NIM_BASE_URL
            if api_key.startswith("nvapi-")
            else OPENROUTER_BASE_URL
        )
    return api_key, base_url, model_name


def generate_explanation(
    label: str,
    confidence: float,
    tb_probability: float,
) -> Tuple[str, str, str]:
    """Generate a plain-language explanation and next-step advice.

    Returns:
        (explanation_text, source, model_used) where source is 'openrouter',
        'nvidia', or 'fallback'.
    """
    api_key, base_url, model_name = _resolve_api_config()
    placeholder_keys = {
        "your_openrouter_api_key_here",
        "your_nvidia_api_key_here",
        "your_api_key_placeholder",
    }

    if not api_key or api_key in placeholder_keys:
        logger.warning("NVIDIA_API_KEY / OPENROUTER_API_KEY missing; using fallback explanation.")
        return _fallback_explanation(label, confidence), "fallback", model_name

    system_prompt = (
        "You are a cautious clinical communication assistant helping explain an automated "
        "chest X-ray tuberculosis (TB) screening result to a patient or healthcare worker. "
        "Write in clear, calm, plain language (120-180 words). Do not claim a definitive diagnosis "
        "or fabricate radiological findings not provided. Always include: (1) what the screening "
        "result and confidence mean, (2) what the Grad-CAM heatmap represents conceptually, "
        "(3) concrete next steps with a healthcare provider, and (4) a reminder that this is a "
        "screening aid only, not a medical diagnosis."
    )

    user_prompt = (
        f"Automated Chest X-Ray TB Screening Output:\n"
        f"- Predicted Class: {label} ({'Tuberculosis patterns detected' if label == 'TB' else 'No strong TB patterns detected'})\n"
        f"- Model Confidence for Predicted Class: {confidence * 100:.1f}%\n"
        f"- Raw TB Probability Score: {tb_probability * 100:.1f}%\n\n"
        f"Provide a plain-language explanation and clear next-step advice."
    )

    provider_tag = "nvidia" if "nvidia.com" in base_url else "openrouter"

    try:
        client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=25.0,
        )
        headers = {
            "HTTP-Referer": os.getenv("APP_PUBLIC_URL", "http://localhost:5173"),
            "X-Title": "TB Chest X-Ray Screening Aid",
        }
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=0.3,
                max_tokens=700,
                extra_headers=headers,
                extra_body={"reasoning": {"enabled": False}},
            )
        except Exception:
            completion = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=0.3,
                max_tokens=700,
                extra_headers=headers,
            )
        content = (completion.choices[0].message.content or "").strip()
        if not content:
            raise ValueError("Empty completion returned by LLM API.")
        return content, provider_tag, model_name
    except Exception as exc:
        logger.warning("LLM API call failed (%s); returning fallback explanation.", exc)
        return _fallback_explanation(label, confidence), "fallback", model_name
