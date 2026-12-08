"""
AgriVision — LLM Service (OpenRouter)
========================================
Uses OpenRouter's FREE models for farmer-friendly AI explanations,
multilingual voice chat, and conversational crop advice.
No billing required — cycles through free-tier models via OpenRouter.
"""
import asyncio
import json
import os
import re
import time

from loguru import logger

_client = None

# OpenRouter's free models change every few months (the whole Feb-2026 list was gone by
# Dec 2026), so the list is read live from OpenRouter and these are only a preference order.
# Checked 2026-12-08: nemotron-3-ultra answers well (also in Urdu); gemma-4 is often
# rate-limited (429); nemotron-3.5-lightning returned empty content.
# Override with OPENROUTER_MODELS="id1,id2,..." in .env.
_PREFERRED_FREE_MODELS = [
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
    "nvidia/nemotron-3.5-super-vl:free",
]
_MAX_MODEL_ATTEMPTS = 4      # then fall back to local Ollama
_PER_MODEL_TIMEOUT = 30      # seconds; a good Urdu answer took ~20 s
_models_cache: tuple[float, list[str]] | None = None


def _free_models() -> list[str]:
    """Free OpenRouter models to try, preferred ones first. Cached for 6 hours."""
    global _models_cache
    override = [m.strip() for m in os.getenv("OPENROUTER_MODELS", "").split(",") if m.strip()]
    if override:
        return override
    now = time.monotonic()
    if _models_cache and now - _models_cache[0] < 6 * 3600:
        return _models_cache[1]
    import requests
    try:
        data = requests.get("https://openrouter.ai/api/v1/models", timeout=10).json()["data"]
        live = {m["id"] for m in data if m["id"].endswith(":free")}
        models = [m for m in _PREFERRED_FREE_MODELS if m in live]
        models += sorted(live - set(models))
    except Exception as e:
        logger.warning(f"Could not list OpenRouter models ({e}); using preferred list")
        return list(_PREFERRED_FREE_MODELS)
    _models_cache = (now, models)
    return models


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
            max_retries=0,  # we move on to the next model ourselves; SDK retries tripled the wait
        )
        logger.info("✅ OpenRouter LLM client initialized")
    return _client


def _call_with_fallback(messages, temperature=0.7, max_tokens=500):
    """Try each free model in order until one succeeds. Uses per-model timeout."""
    client = _get_client()
    last_error = None

    for model_id in _free_models()[:_MAX_MODEL_ATTEMPTS]:
        try:
            response = client.chat.completions.create(
                model=model_id,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=_PER_MODEL_TIMEOUT,
                # Hidden reasoning ate the token budget (an Urdu answer was cut to 42 chars)
                # and took ~44 s vs ~12 s without it. Models that don't reason ignore this.
                extra_body={"reasoning": {"enabled": False}},
            )
            choice = response.choices[0]
            text = choice.message.content
            if text:
                # Strip <think>...</think> tags from reasoning models
                text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()
                if choice.finish_reason == "length" and len(text) < 200:
                    logger.warning(f"⏳ {model_id} ran out of tokens after {len(text)} chars, trying next...")
                    continue
                if text:
                    logger.info(f"✅ LLM response from {model_id} ({len(text)} chars)")
                    return text
        except Exception as e:
            last_error = e
            err_str = str(e)
            if "401" in err_str:
                logger.error("❌ OpenRouter rejected the API key (401) — check OPENROUTER_API_KEY")
                break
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
#  Local fallback: Ollama (no API key, works offline)
# ─────────────────────────────────────────────
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:2b-q4_K_M")
_status_cache: tuple[float, str] | None = None


def _ollama_has_model() -> bool:
    """True if a local Ollama server is up and has OLLAMA_MODEL installed."""
    import requests
    try:
        tags = requests.get(f"{OLLAMA_URL}/api/tags", timeout=1.5).json()
    except Exception:
        return False
    names = {m.get("name") for m in tags.get("models", [])}
    return OLLAMA_MODEL in names or f"{OLLAMA_MODEL}:latest" in names


def llm_status() -> str:
    """Which AI backend answers chat/explanations: 'openrouter', 'ollama' or 'not_configured'.

    Cached for 30 s because the web page polls /health.
    """
    global _status_cache
    now = time.monotonic()
    if _status_cache and now - _status_cache[0] < 30:
        return _status_cache[1]
    if os.getenv("OPENROUTER_API_KEY"):
        status = "openrouter"
    elif _ollama_has_model():
        status = "ollama"
    else:
        status = "not_configured"
    _status_cache = (now, status)
    return status


def _call_ollama(messages, temperature=0.7, max_tokens=500):
    """Ask the local Ollama model. Returns '' if it is unavailable."""
    import requests
    try:
        r = requests.post(f"{OLLAMA_URL}/api/chat", timeout=120, json={
            "model": OLLAMA_MODEL,
            "messages": messages,
            "stream": False,
            "think": False,          # Qwen 3.x "thinking" costs many seconds; not needed here
            "keep_alive": "10m",
            "options": {"temperature": temperature, "top_p": 0.8, "top_k": 20, "num_predict": max_tokens},
        })
        r.raise_for_status()
        text = r.json().get("message", {}).get("content", "")
        text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()
        if text:
            logger.info(f"✅ LLM response from local Ollama {OLLAMA_MODEL} ({len(text)} chars)")
        return text
    except Exception as e:
        logger.warning(f"Local Ollama ({OLLAMA_MODEL}) failed: {e}")
        return ""


def _call_llm(messages, temperature=0.7, max_tokens=500):
    """OpenRouter if a key is set, otherwise (or if every free model fails) local Ollama."""
    if os.getenv("OPENROUTER_API_KEY"):
        text = _call_with_fallback(messages, temperature=temperature, max_tokens=max_tokens)
        if text:
            return text
    return _call_ollama(messages, temperature=temperature, max_tokens=max_tokens)


NOT_CONFIGURED_REPLY = (
    "The AI helper isn't set up on this server yet. Ask the person running AgriVision to add an "
    "OPENROUTER_API_KEY to the .env file, or to start Ollama with the model set in OLLAMA_MODEL. 🌱"
)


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
        # Blocking HTTP calls (up to 12s per model): run in a worker thread so the
        # server keeps answering other requests (e.g. scans) meanwhile.
        return await asyncio.to_thread(_call_llm, messages, temperature=0.7, max_tokens=500)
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

        result = await asyncio.to_thread(_call_llm, messages, temperature=0.8, max_tokens=400)
        if result:
            return result
        if llm_status() == "not_configured":
            return NOT_CONFIGURED_REPLY
        return "I'm sorry, I couldn't process that right now. Please try again in a moment. 🌱"
    except Exception as e:
        logger.error(f"Chat error: {e}")
        return "I'm sorry, I couldn't process that right now. Please try again in a moment. 🌱"


# ─────────────────────────────────────────────
#  3. TTS placeholder
# ─────────────────────────────────────────────
async def text_to_speech(text, language="en"):
    """Placeholder - TTS handled client-side via Web Speech API."""
    return
