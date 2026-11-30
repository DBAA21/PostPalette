"""Serve the local workspace and its inference endpoints on loopback."""

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
import json
import logging
import os
from pathlib import Path
from secrets import randbelow
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".model-cache"
os.environ.setdefault("HF_HOME", str(CACHE / "huggingface"))

from models import DOODLE_GENERATORS, LLM, ModelError, generate_image, generate_prompt, rewrite_post, suggest, training_status
from references import find_references
from memes import validate_exclusions
from photo_posts import photo_status, recognize_photo, write_photo_post
from people_analysis import analyze_people, model_status as people_model_status
from activity_posts import recognize_activity, activity_status
from photo_analysis import analyze_photo
from image_api import generate_api_image, image_status, load_environment
from scratch.config import CATEGORIES

load_environment()

DEPENDENCIES = ("accelerate", "numpy", "PIL", "torch", "transformers")
FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/photo.js": ("photo.js", "text/javascript; charset=utf-8"),
}


def missing_dependencies():
    return [package for package in DEPENDENCIES if find_spec(package) is None]


def field(data, name, limit):
    value = data.get(name)
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= limit:
        raise ValueError(f"{name} must be 1–{limit} characters.")
    return value.strip()


class WorkspaceHandler(BaseHTTPRequestHandler):
    def send_bytes(self, content, media_type, status=HTTPStatus.OK, **headers):
        self.send_response(status)
        self.send_header("Content-Type", media_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob: https://i.imgflip.com; frame-ancestors 'none'")
        self.send_header("Referrer-Policy", "no-referrer")
        for name, value in headers.items():
            self.send_header(name, str(value))
        self.end_headers()
        self.wfile.write(content)

    def send_json(self, data, status=HTTPStatus.OK):
        self.send_bytes(json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", status)

    def allowed_request(self):
        port = self.server.server_port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        host = self.headers.get("Host")
        origin = self.headers.get("Origin")
        if host in hosts and (origin is None or origin == f"http://{host}"):
            return True
        self.send_json({"error": "Send requests from the local workspace."}, HTTPStatus.FORBIDDEN)
        return False

    def do_GET(self):
        if not self.allowed_request():
            return
        path = urlsplit(self.path).path
        if path in FILES:
            filename, media_type = FILES[path]
            self.send_bytes((ROOT / "dist" / filename).read_bytes(), media_type)
        elif path == "/api/health":
            self.send_json({
                "missing": missing_dependencies(),
                "models": {"encoder": "scratch EmotionEncoder", "llm": LLM,
                           "generator": "scratch ConditionalVAE", "classifier": "scratch DoodleCNN",
                           "prompt": "scratch GRU attention/copy encoder-decoder",
                           "scene": "external OpenAI GPT Image API"},
                "checkpoints": training_status(),
                "image_api": image_status(),
                "photo_tags": photo_status(),
                "people_models": people_model_status(),
                "daily_activity": activity_status(),
            })
        else:
            self.send_json({"error": "Path not found."}, HTTPStatus.NOT_FOUND)

    def read_payload(self):
        if self.headers.get_content_type() != "application/json":
            raise ValueError("The request must use JSON.")
        size = int(self.headers.get("Content-Length", "0"))
        if not 1 <= size <= 16384:
            raise ValueError("The request size is out of range.")
        try:
            data = json.loads(self.rfile.read(size))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("The request is not valid JSON.") from error
        if not isinstance(data, dict):
            raise ValueError("The request must be a JSON object.")
        return data

    def do_POST(self):
        if not self.allowed_request():
            return
        path = urlsplit(self.path).path
        if path not in ("/api/suggest", "/api/image", "/api/prompt", "/api/gpt-image", "/api/rewrite", "/api/references", "/api/photo-tags", "/api/photo-post", "/api/photo-people", "/api/photo-activity", "/api/photo-analyze"):
            self.send_json({"error": "Path not found."}, HTTPStatus.NOT_FOUND)
            return

        try:
            if path in ("/api/photo-tags", "/api/photo-people", "/api/photo-activity", "/api/photo-analyze"):
                if self.headers.get_content_type() not in ("image/jpeg", "image/png", "image/webp"):
                    raise ValueError("Upload a JPEG, PNG or WebP photo.")
                size = int(self.headers.get("Content-Length", "0"))
                if not 1 <= size <= 8 * 1024 * 1024:
                    raise ValueError("The photo must be 8 MB or smaller.")
                content = self.rfile.read(size)
                if len(content) != size:
                    raise ValueError("The photo upload was incomplete. Please try again.")
                handler={"/api/photo-people":analyze_people,"/api/photo-tags":recognize_photo,"/api/photo-activity":recognize_activity,"/api/photo-analyze":analyze_photo}[path]
                self.send_json(handler(content))
                return
            data = self.read_payload()
            if path == "/api/photo-post":
                self.send_json(write_photo_post(data.get("labels"), data.get("context", ""),
                                               data.get("style", "concise"), data.get("confirmed"),
                                               data.get("activity"),data.get("activity_confirmed",False)))
                return
            if path == "/api/references":
                self.send_json(find_references(field(data, "post", 1000)))
                return
            if path == "/api/rewrite":
                post = field(data, "post", 1000)
                style = data.get("style", "expand")
                if not isinstance(style, str) or style not in ("expand", "humor", "concise"):
                    raise ValueError("Choose a valid rewrite style.")
                self.ensure_dependencies()
                self.send_json(rewrite_post(post, style))
                return
            if path == "/api/prompt":
                post = field(data, "post", 1000)
                self.ensure_dependencies()
                self.send_json(generate_prompt(post))
                return
            if path == "/api/gpt-image":
                prompt = field(data, "prompt", 4000)
                image, model = generate_api_image(prompt)
                self.send_bytes(image, "image/png", **{"X-Image-Model": model})
                return
            if path == "/api/suggest":
                post = field(data, "post", 1000)
                use_sentiment = data.get("use_sentiment", True)
                if type(use_sentiment) is not bool:
                    raise ValueError("use_sentiment must be a boolean.")
                exclude_ids = validate_exclusions(data.get("exclude_ids", []))
                self.ensure_dependencies()
                result = suggest(post, use_sentiment, exclude_ids)
                self.send_json(result)
                return

            category = data.get("category")
            color = data.get("color")
            mode = data.get("mode")
            seed = data.get("seed")
            generator = data.get("generator", "vae")
            if category not in CATEGORIES or color not in ("#5936b8", "#25203c", "#d94f88") or mode not in ("cover", "sticker"):
                raise ValueError("Choose a valid doodle category, color and image type.")
            if generator not in DOODLE_GENERATORS:
                raise ValueError("Choose a valid doodle generator.")
            if seed is None:
                seed = randbelow(2**32)
            if type(seed) is not int or not 0 <= seed < 2**32:
                raise ValueError("The seed must be an integer from 0 to 4294967295.")
            self.ensure_dependencies()
            image, score = generate_image(category, color, mode == "sticker", seed, generator=generator)
            self.send_bytes(image, "image/png", **{"X-Image-Seed": seed, "X-Category-Score": f"{score:.4f}"})
        except (BrokenPipeError, ConnectionResetError):
            return
        except ValueError as error:
            self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
        except ModelError as error:
            # image_api attaches a redacted log_detail (HTTP status and provider error body).
            detail = getattr(error, "log_detail", None) or error.__cause__ or type(error).__name__
            logging.error("Inference failed (%s): %s", path, detail)
            self.send_json({"error": str(error)}, HTTPStatus.SERVICE_UNAVAILABLE)
        except Exception:
            logging.exception("Unexpected inference error (%s)", path)
            self.send_json({"error": "Local inference failed. Check the server terminal."}, HTTPStatus.INTERNAL_SERVER_ERROR)

    @staticmethod
    def ensure_dependencies():
        missing = missing_dependencies()
        if missing:
            raise ModelError("Missing local dependencies: " + ", ".join(missing) + ". Install them as described in the README.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), WorkspaceHandler) as server:
        print(f"PostPalette: http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
