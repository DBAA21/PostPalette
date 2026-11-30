"""Server-side OpenAI image adapter. Never expose credentials to the browser."""

import base64
import binascii
import json
import os
from pathlib import Path
import re
from threading import Lock
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from models import ModelError

_lock = Lock()


def load_environment():
    path = Path(__file__).resolve().parent / ".env"
    if not path.is_file():
        return
    allowed = {"OPENAI_API_KEY", "POSTPALETTE_IMAGE_MODEL", "POSTPALETTE_IMAGE_QUALITY"}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        name, separator, value = line.strip().partition("=")
        if separator and name.strip() in allowed:
            os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


def image_status():
    return {"configured": bool(os.environ.get("OPENAI_API_KEY", "").strip()),
            "model": os.environ.get("POSTPALETTE_IMAGE_MODEL", "gpt-image-1.5"),
            "quality": os.environ.get("POSTPALETTE_IMAGE_QUALITY", "medium")}


def redact(text):
    """Remove the configured key and anything shaped like an OpenAI key from diagnostic text."""
    text = str(text)
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if key:
        text = text.replace(key, "[REDACTED]")
    # OpenAI 401 bodies echo a masked key such as "sk-proj-****abcd"; drop it entirely.
    text = re.sub(r"sk-[A-Za-z0-9_\-*.]+", "sk-[REDACTED]", text)
    return re.sub(r"(?i)bearer\s+\S+", "Bearer [REDACTED]", text)


def provider_detail(error):
    """Summarize an OpenAI HTTP error for the server log only; never sent to the browser."""
    try:
        body = error.read(4096).decode("utf-8", "replace")
    except Exception:
        body = ""
    try:
        info = json.loads(body).get("error") or {}
        summary = f"type={info.get('type')} code={info.get('code')} message={info.get('message')}"
    except (ValueError, AttributeError):
        summary = "body=" + body
    request_id = error.headers.get("x-request-id") if error.headers else None
    return redact(f"OpenAI HTTP {error.code} request_id={request_id} {summary}")[:1000]


def failure(message, log_detail, cause):
    error = ModelError(message)
    error.log_detail = redact(log_detail)[:1000]
    raise error from cause


def generate_api_image(prompt):
    config = image_status()
    if not config["configured"]:
        raise ModelError("OPENAI_API_KEY is not configured. Add it to the project .env and restart the server; never paste the key into the page or a chat.")
    if not config["model"].startswith("gpt-image-") or config["quality"] not in ("low", "medium", "high", "auto"):
        raise ModelError("Check the GPT Image model name and quality settings in .env.")
    payload = {"model": config["model"], "prompt": prompt, "n": 1,
               "size": "1024x1024", "quality": config["quality"], "output_format": "png"}
    request = Request("https://api.openai.com/v1/images/generations",
                      data=json.dumps(payload).encode("utf-8"), method="POST", headers={
                          "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"].strip(),
                          "Content-Type": "application/json"})
    if not _lock.acquire(blocking=False):
        raise ModelError("An image is already being generated. Wait for it to finish and try again.")
    try:
        with urlopen(request, timeout=180) as response:
            content = response.read(32 * 1024 * 1024 + 1)
        if len(content) > 32 * 1024 * 1024:
            raise ValueError("Image response exceeds limit")
        result = json.loads(content)
        image = base64.b64decode(result["data"][0]["b64_json"], validate=True)
        if not image.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Expected PNG")
        return image, config["model"]
    except HTTPError as error:
        messages = {400: "The image request was rejected. Adjust the description or check the model settings.", 401: "The API key is invalid. Check the server .env.",
                    403: "This API project has no access to the image model. Check account permissions or organization verification.",
                    404: "The image model is unavailable. Check the configured model name.", 429: "API quota exhausted or too many requests. Check your quota and try again later."}
        failure(messages.get(error.code, "The OpenAI image service is temporarily unavailable. Please try again later."), provider_detail(error), error)
    except (TimeoutError, URLError) as error:
        failure("The connection to OpenAI timed out or was interrupted. The request may still have been processed; check your API usage before retrying.",
                f"{type(error).__name__}: {error}", error)
    except (ValueError, KeyError, IndexError, TypeError, binascii.Error) as error:
        failure("The image service returned an unreadable image.", f"Unreadable image response: {type(error).__name__}: {error}", error)
    finally:
        _lock.release()
