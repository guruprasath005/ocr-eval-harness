"""
OCR model client. The endpoint/model/api-type all come from the UI at run time,
so nothing here is hardcoded to a particular server.

Supported api_type values:
  'openai' -> OpenAI-compatible vision chat endpoint
              (works with llama.cpp server, vLLM, LM Studio, Ollama's /v1 compat).
              `endpoint` is the full URL to .../v1/chat/completions
  'ollama' -> native Ollama generate endpoint.
              `endpoint` is the full URL to .../api/generate
"""

import base64
import time
import json
import mimetypes
import requests


# Cap output length so the model can't run away generating tokens up to the
# 65k context window. A page transcription is realistically ~500-700 tokens;
# 2048 gives headroom while bounding any degenerate run.
MAX_TOKENS = 2048

# Anti-repetition. Two failure modes to avoid:
#   - too little penalty -> exact-phrase loops (same sentence repeated forever)
#   - too much penalty    -> the opposite collapse: after normal tokens get
#     penalized, rare tokens win and output becomes random unicode/alphabet soup.
# A MILD repetition_penalty breaks loops without triggering the collapse.
# frequency_penalty is deliberately 0 -- it was the cause of the gibberish.
REPETITION_PENALTY = 1.1
FREQUENCY_PENALTY = 0.0


def _b64_image(image_path):
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def _mime(image_path):
    return mimetypes.guess_type(image_path)[0] or "image/png"


def normalize_endpoint(api_type, endpoint):
    """Be forgiving about what the user pastes. Accept a base URL, a /v1 URL,
    or the full path, and return the correct URL to POST to."""
    e = (endpoint or "").strip().rstrip("/")
    if api_type == "openai":
        if e.endswith("/chat/completions"):
            return e
        if e.endswith("/v1"):
            return e + "/chat/completions"
        return e + "/v1/chat/completions"
    if api_type == "ollama":
        if e.endswith("/api/generate"):
            return e
        if e.endswith("/api"):
            return e + "/generate"
        return e + "/api/generate"
    return e


def test_connection(api_type, endpoint, timeout=10):
    """Ping the server's model-list endpoint. Returns dict with the models it
    reports, so you can confirm reachability AND copy the exact model id."""
    e = (endpoint or "").strip().rstrip("/")
    if api_type == "openai":
        if e.endswith("/chat/completions"):
            base = e[: -len("/chat/completions")]
        elif e.endswith("/v1"):
            base = e
        else:
            base = e + "/v1"
        url = base + "/models"
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        data = r.json()
        models = [m.get("id") for m in data.get("data", [])] if isinstance(data, dict) else []
    else:  # ollama
        if e.endswith("/api/generate"):
            base = e[: -len("/api/generate")]
        elif e.endswith("/api"):
            base = e[: -len("/api")]
        else:
            base = e
        url = base + "/api/tags"
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        data = r.json()
        models = [m.get("name") for m in data.get("models", [])]
    return {"url": url, "status": r.status_code, "models": models}


def run_ocr(api_type, endpoint, model, prompt, image_path, timeout=300):
    """
    Returns (text, latency_ms). Raises on failure with a readable message.
    """
    b64 = _b64_image(image_path)
    endpoint = normalize_endpoint(api_type, endpoint)
    start = time.time()

    if api_type == "ollama":
        payload = {
            "model": model,
            "prompt": prompt,
            "images": [b64],
            "stream": False,
            "options": {"num_predict": MAX_TOKENS, "repeat_penalty": REPETITION_PENALTY},
        }
        resp = requests.post(endpoint, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        text = data.get("response", "")

    elif api_type == "openai":
        data_uri = f"data:{_mime(image_path)};base64,{b64}"
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                }
            ],
            "temperature": 0,
            "max_tokens": MAX_TOKENS,
            "frequency_penalty": FREQUENCY_PENALTY,
            "repetition_penalty": REPETITION_PENALTY,
            "stream": False,
        }
        resp = requests.post(endpoint, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"]

    else:
        raise ValueError(f"Unknown api_type: {api_type!r} (use 'openai' or 'ollama')")

    latency_ms = int((time.time() - start) * 1000)
    return (text or "").strip(), latency_ms


def run_ocr_stream(api_type, endpoint, model, prompt, image_path, timeout=900):
    """Generator yielding text chunks as the model produces them. Lets the UI
    show live progress instead of blocking for minutes on a full-page transcription."""
    b64 = _b64_image(image_path)
    endpoint = normalize_endpoint(api_type, endpoint)

    if api_type == "ollama":
        payload = {"model": model, "prompt": prompt, "images": [b64], "stream": True,
                   "options": {"num_predict": MAX_TOKENS, "repeat_penalty": REPETITION_PENALTY}}
        with requests.post(endpoint, json=payload, stream=True, timeout=timeout) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                obj = json.loads(line.decode("utf-8"))
                piece = obj.get("response")
                if piece:
                    yield piece
                if obj.get("done"):
                    break

    elif api_type == "openai":
        data_uri = f"data:{_mime(image_path)};base64,{b64}"
        payload = {
            "model": model,
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ]},
            ],
            "temperature": 0,
            "max_tokens": MAX_TOKENS,
            "frequency_penalty": FREQUENCY_PENALTY,
            "repetition_penalty": REPETITION_PENALTY,
            "stream": True,
        }
        with requests.post(endpoint, json=payload, stream=True, timeout=timeout) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                line = line.decode("utf-8")
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                delta = obj["choices"][0].get("delta", {}).get("content")
                if delta:
                    yield delta
    else:
        raise ValueError(f"Unknown api_type: {api_type!r}")
