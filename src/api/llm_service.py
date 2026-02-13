"""
AgriVision — LLM Service (OpenRouter)
========================================
Uses OpenRouter's FREE models for farmer-friendly AI explanations,
multilingual voice chat, and conversational crop advice.
No billing required — cycles through free-tier models via OpenRouter.
"""
import os
import re
import json
import time
from loguru import logger

_client = None

# Free models on OpenRouter — ordered by reliability & speed.
# No "thinking" models (DeepSeek R1) — they take 30-45s.
# Google gemma-3-4b/12b removed: 400 "Developer instruction not enabled".
# All verified to exist on OpenRouter as of 2026-02.
_FREE_MODELS = [
    "stepfun/step-3.5-flash:free",            # fast, reliable
    "nvidia/nemotron-nano-9b-v2:free",         # fast Nvidia model
    "openai/gpt-oss-20b:free",                 # OSS GPT variant
    "z-ai/glm-4.5-air:free",                   # Zhipu GLM
    "upstage/solar-pro-3:free",                 # Korean solar model
    "qwen/qwen3-4b:free",                      # Alibaba Qwen
    "meta-llama/llama-3.2-3b-instruct:free",   # small Llama
    "meta-llama/llama-3.3-70b-instruct:free",  # large Llama
    "google/gemma-3-27b-it:free",              # Google Gemma 27B
    "mistralai/mistral-small-3.1-24b-instruct:free",
    "nousresearch/hermes-3-llama-3.1-405b:free",
]


def _get_client():
    """Lazy-init the OpenRouter client (OpenAI-compatible)."""
    global _client
    if _client is None:
        from openai import OpenAI
        api_key = os.getenv("OPENROUTER_API_KEY", "")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY not set")
        _client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )
        logger.info("✅ OpenRouter LLM client initialized")
    return _client


def _call_with_fallback(messages, temperature=0.7, max_tokens=500):
    """Try each free model in order until one succeeds. Uses per-model timeout."""
    client = _get_client()
    last_error = None

    for model_id in _FREE_MODELS:
        try:
            response = client.chat.completions.create(
                model=model_id,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=12,  # 12s per model — fail fast, try next
            )
            text = response.choices[0].message.content
            if text:
                # Strip <think>...</think> tags from reasoning models
                text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()
                if text:
                    logger.info(f"✅ LLM response from {model_id} ({len(text)} chars)")
                    return text
        except Exception as e:
            last_error = e
            err_str = str(e)
            if "429" in err_str or "rate" in err_str.lower():
                logger.warning(f"⏳ Rate limited on {model_id}, trying next...")
                time.sleep(0.3)
                continue
            elif "402" in err_str or "400" in err_str:
                logger.warning(f"⏳ {model_id} rejected (402/400), trying next...")
                continue
            elif "timeout" in err_str.lower() or "timed out" in err_str.lower():
                logger.warning(f"⏳ Timeout on {model_id}, trying next...")
                continue
            else:
                logger.error(f"❌ {model_id} error: {err_str[:200]}")
                continue

    logger.error(f"All free models failed. Last error: {last_error}")
    return ""


# ─────────────────────────────────────────────
#  1. Enhanced Diagnosis Explanation
# ─────────────────────────────────────────────
DIAGNOSIS_SYSTEM = """You are AgriVision AI — a friendly, expert agricultural advisor who talks to farmers.
Given YOLO detection results (disease name, confidence, treatment info, and optional soil data),
produce a SHORT, warm, easy-to-read explanation a farmer can act on immediately.

RULES:
- Use simple language (8th-grade reading level). No jargon.
- Use emoji to make it feel friendly.
- Structure: greeting > what the AI found > what to do NOW > prevention tips > encouragement.
- If the plant is healthy, congratulate the farmer.
- Keep it under 200 words.
- If soil data is available, mention 1-2 soil-specific tips.
- ALWAYS be encouraging. Farming is hard work.
- Respond in the SAME language the user's 'language' field specifies. Supported: en, ur, hi, pt, es, ar, fr, zh.
"""


async def get_enhanced_diagnosis(detections, soil_data=None, language="en"):
    """Call OpenRouter to produce a farmer-friendly explanation of YOLO results."""
    try:
        prompt = f"""Language: {language}

Detection results from YOLO model:
{json.dumps(detections, indent=2, default=str)}

Soil data (if available):
{json.dumps(soil_data, indent=2, default=str) if soil_data else "Not available"}

Please give the farmer a friendly, actionable summary."""

        messages = [
            {"role": "system", "content": DIAGNOSIS_SYSTEM},
            {"role": "user", "content": prompt},
        ]
        return _call_with_fallback(messages, temperature=0.7, max_tokens=500)
    except Exception as e:
        logger.error(f"Enhanced diagnosis error: {e}")
        return ""


# ─────────────────────────────────────────────
#  2. Voice / Text Chat
# ─────────────────────────────────────────────
CHAT_SYSTEM = """You are AgriVision AI — a warm, knowledgeable farming assistant.
Farmers ask you questions about crops, diseases, soil, fertilizers, weather, and planting.

RULES:
- Talk like a friendly neighbor who happens to be an agriculture expert.
- Use simple words. Avoid scientific jargon unless farmer asks.
- Give practical, actionable advice.
- Use emoji occasionally to keep it warm.
- Keep answers concise (under 150 words unless the farmer asks for detail).
- If you don't know something, say so honestly and suggest consulting a local extension officer.
- Respond in the SAME language the message is written in.
- You can discuss: plant diseases, fertilizers, soil health, irrigation, crop rotation, organic farming, pest control, market advice.
"""


async def chat_with_farmer(message, history=None, language="en"):
    """General-purpose farming chat via OpenRouter free models."""
    try:
        messages = [{"role": "system", "content": CHAT_SYSTEM}]

        if history:
            for h in history[-10:]:
                role = "user" if h.get("role") == "user" else "assistant"
                messages.append({"role": role, "content": h["text"]})

        messages.append({"role": "user", "content": message})

        result = _call_with_fallback(messages, temperature=0.8, max_tokens=400)
        if result:
            return result
        return "I'm sorry, I couldn't process that right now. Please try again in a moment. 🌱"
    except Exception as e:
        logger.error(f"Chat error: {e}")
        return "I'm sorry, I couldn't process that right now. Please try again in a moment. 🌱"


# ─────────────────────────────────────────────
#  3. TTS placeholder
# ─────────────────────────────────────────────
async def text_to_speech(text, language="en"):
    """Placeholder - TTS handled client-side via Web Speech API."""
    return None
