from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
import uuid
from io import BytesIO
from pathlib import Path
from typing import Any

import fitz
from PIL import Image, ImageEnhance, ImageFilter
from flask import Flask, jsonify, request, send_from_directory
from openai import OpenAI


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "data.json"

app = Flask(__name__)
db_lock = threading.Lock()
MAX_SCAN_PAGES = 12
AI_CARD_LIMIT = 140
DEFAULT_DAILY_GOAL = 20


def now_ms() -> int:
    return int(time.time() * 1000)


def days_to_ms(days: int) -> int:
    return days * 24 * 60 * 60 * 1000


def uid() -> str:
    return uuid.uuid4().hex[:10]


def default_db() -> dict[str, Any]:
    return {
        "streak": 0,
        "activity": {},
        "daily_goal": DEFAULT_DAILY_GOAL,
        "decks": [
            {
                "id": uid(),
                "name": "My Deck",
                "cards": [],
            }
        ],
    }


def read_db() -> dict[str, Any]:
    if not DB_PATH.exists():
        data = default_db()
        write_db(data)
        return data
    with DB_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if "decks" not in data or not isinstance(data["decks"], list):
        data = default_db()
    if not data["decks"]:
        data["decks"] = default_db()["decks"]
    data.setdefault("streak", 0)
    data.setdefault("activity", {})
    data["daily_goal"] = normalize_daily_goal(data.get("daily_goal"))
    for deck in data.get("decks", []):
        for card in deck.get("cards", []):
            card["missed_count"] = int(card.get("missed_count", 0))
    return data


def today_key() -> str:
    return time.strftime("%Y-%m-%d", time.localtime())


def normalize_daily_goal(value: Any) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return DEFAULT_DAILY_GOAL
    parsed = max(5, min(500, parsed))
    return (parsed // 5) * 5


def reviewed_today(data: dict[str, Any]) -> int:
    activity = data.get("activity", {})
    if not isinstance(activity, dict):
        return 0
    return int(activity.get(today_key(), 0))


def remaining_reviews_today(data: dict[str, Any]) -> int:
    goal = normalize_daily_goal(data.get("daily_goal"))
    done = reviewed_today(data)
    return max(0, goal - done)


def write_db(data: dict[str, Any]) -> None:
    with DB_PATH.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=True, indent=2)


def get_deck(data: dict[str, Any], deck_id: str) -> dict[str, Any] | None:
    for deck in data["decks"]:
        if deck["id"] == deck_id:
            return deck
    return None


def get_card(deck: dict[str, Any], card_id: str) -> dict[str, Any] | None:
    for card in deck["cards"]:
        if card["id"] == card_id:
            return card
    return None


def due_count(deck: dict[str, Any]) -> int:
    t = now_ms()
    return sum(1 for c in deck["cards"] if c["due"] <= t)


def new_card(front: str, back: str) -> dict[str, Any]:
    return {
        "id": uid(),
        "front": front.strip(),
        "back": back.strip(),
        "interval": 0,
        "ease_factor": 2.5,
        "reps": 0,
        "missed_count": 0,
        "due": now_ms(),
        "last_reviewed": None,
    }


def coerce_card(raw: dict[str, Any]) -> dict[str, Any]:
    front = str(raw.get("front", "")).strip()
    back = str(raw.get("back", "")).strip()
    if not front or not back:
        raise ValueError("front and back are required.")
    interval = max(0, int(raw.get("interval", 0)))
    ease_factor = max(1.3, float(raw.get("ease_factor", 2.5)))
    reps = max(0, int(raw.get("reps", 0)))
    missed_count = max(0, int(raw.get("missed_count", 0)))
    due = int(raw.get("due", now_ms()))
    last_reviewed = raw.get("last_reviewed")
    if last_reviewed is not None:
        last_reviewed = int(last_reviewed)
    return {
        "id": str(raw.get("id") or uid()),
        "front": front,
        "back": back,
        "interval": interval,
        "ease_factor": ease_factor,
        "reps": reps,
        "missed_count": missed_count,
        "due": due,
        "last_reviewed": last_reviewed,
    }


def schedule(card: dict[str, Any], grade: int, streak: int) -> int:
    card["last_reviewed"] = now_ms()
    card["missed_count"] = int(card.get("missed_count", 0))
    if grade < 3:
        card["reps"] = 0
        card["interval"] = 1
        card["due"] = now_ms()
        card["ease_factor"] = max(1.3, card["ease_factor"] - 0.2)
        card["missed_count"] += 1
        return 0
    if grade >= 4 and card["missed_count"] > 0:
        card["missed_count"] -= 1

    if card["reps"] == 0:
        card["interval"] = 1
    elif card["reps"] == 1:
        card["interval"] = 3
    else:
        hard_penalty = 0.82 if grade == 3 else 1.0
        easy_boost = 1.25 if grade == 5 else 1.0
        card["interval"] = max(
            1,
            round(card["interval"] * card["ease_factor"] * hard_penalty * easy_boost),
        )

    card["reps"] += 1
    delta = 0.1 - (5 - grade) * (0.08 + (5 - grade) * 0.02)
    card["ease_factor"] = max(1.3, card["ease_factor"] + delta)
    card["due"] = now_ms() + days_to_ms(card["interval"])
    return streak + 1


def parse_text_to_cards(text: str) -> list[dict[str, str]]:
    clean = [line.strip() for line in text.replace("\r", "").split("\n") if line.strip()]
    pairs: list[dict[str, str]] = []
    for line in clean:
        if ": " in line:
            front, back = line.split(": ", 1)
            if front.strip() and back.strip():
                pairs.append({"front": front.strip(), "back": back.strip()})
                continue
        if " - " in line:
            front, back = line.split(" - ", 1)
            if front.strip() and back.strip():
                pairs.append({"front": front.strip(), "back": back.strip()})
                continue
        if line.endswith("?"):
            pairs.append({"front": line, "back": "Fill from study guide."})

    if not pairs:
        for i in range(0, len(clean) - 1, 2):
            pairs.append({"front": clean[i], "back": clean[i + 1]})

    return pairs[:150]


def _build_data_url(img_bytes: bytes, mime: str = "image/png") -> str:
    encoded = base64.b64encode(img_bytes).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _pdf_to_png_images(pdf_bytes: bytes, max_pages: int = 10) -> list[bytes]:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        pages = min(doc.page_count, max_pages)
        images: list[bytes] = []
        for i in range(pages):
            page = doc.load_page(i)
            pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0), alpha=False)
            images.append(pix.tobytes("png"))
        return images
    finally:
        doc.close()


def _image_to_png(image_bytes: bytes) -> bytes:
    img = Image.open(BytesIO(image_bytes))
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    out = BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


def _enhance_png_for_ocr(png_bytes: bytes) -> bytes:
    img = Image.open(BytesIO(png_bytes))
    if img.mode != "L":
        img = img.convert("L")
    img = ImageEnhance.Contrast(img).enhance(1.7)
    img = img.filter(ImageFilter.SHARPEN)
    out = BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


def _pdf_extract_native_text(pdf_bytes: bytes, max_pages: int = MAX_SCAN_PAGES) -> str:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        pages = min(doc.page_count, max_pages)
        chunks: list[str] = []
        for i in range(pages):
            text = doc.load_page(i).get_text("text")
            if text and text.strip():
                chunks.append(text.strip())
        return "\n\n".join(chunks).strip()
    finally:
        doc.close()


def _chunked(seq: list[bytes], n: int) -> list[list[bytes]]:
    return [seq[i : i + n] for i in range(0, len(seq), n)]


def _get_openai_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set on the backend.")
    return OpenAI(api_key=api_key)


def ai_extract_text_from_images(images: list[bytes], client: OpenAI | None = None) -> str:
    client = client or _get_openai_client()
    all_text: list[str] = []
    for batch in _chunked(images, 3):
        prompt = (
            "You are OCR for study guides. Extract all readable text exactly. "
            "Preserve headings, bullets, formulas, and key terms. "
            "Return plain text only; no markdown and no extra commentary."
        )
        input_parts: list[dict[str, Any]] = [{"type": "input_text", "text": prompt}]
        for img_bytes in batch:
            input_parts.append(
                {"type": "input_image", "image_url": _build_data_url(img_bytes, "image/png")}
            )
        resp = client.responses.create(
            model="gpt-4.1-mini",
            input=[{"role": "user", "content": input_parts}],
            temperature=0,
        )
        text = (resp.output_text or "").strip()
        if text:
            all_text.append(text)
    return "\n\n".join(all_text).strip()


def _extract_json_cards(raw: str) -> list[dict[str, str]]:
    raw = raw.strip()
    if not raw:
        return []

    candidates: list[Any] = []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            candidates = parsed
        elif isinstance(parsed, dict) and isinstance(parsed.get("cards"), list):
            candidates = parsed["cards"]
    except json.JSONDecodeError:
        match = re.search(r"\[[\s\S]*\]", raw)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, list):
                    candidates = parsed
            except json.JSONDecodeError:
                pass

    out: list[dict[str, str]] = []
    for c in candidates:
        if not isinstance(c, dict):
            continue
        front = str(c.get("front", "")).strip()
        back = str(c.get("back", "")).strip()
        if len(front) < 4 or len(back) < 2:
            continue
        if len(front) > 220 or len(back) > 700:
            continue
        out.append({"front": front, "back": back})
    return out


def _chunk_text(text: str, size: int = 8000) -> list[str]:
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        split = text.rfind("\n", start, end)
        if split <= start:
            split = end
        chunks.append(text[start:split].strip())
        start = split
    return [c for c in chunks if c]


def ai_generate_cards_from_text(
    text: str, max_cards: int = AI_CARD_LIMIT, client: OpenAI | None = None
) -> list[dict[str, str]]:
    text = text.strip()
    if not text:
        return []
    client = client or _get_openai_client()

    combined: list[dict[str, str]] = []
    for chunk in _chunk_text(text, size=8000)[:6]:
        remaining = max_cards - len(combined)
        if remaining <= 0:
            break
        prompt = (
            "Create high-quality study flashcards from the source text. "
            "Prioritize definitions, mechanisms, cause/effect, and comparisons. "
            "Use concise question on front and clear answer on back. "
            f"Return ONLY JSON array with up to {min(remaining, 35)} items. "
            "Format: [{\"front\":\"...\",\"back\":\"...\"}]. "
            "No markdown, no extra keys."
        )
        resp = client.responses.create(
            model="gpt-4.1-mini",
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt},
                        {"type": "input_text", "text": chunk},
                    ],
                }
            ],
            temperature=0.2,
        )
        cards = _extract_json_cards(resp.output_text or "")
        combined.extend(cards)

    seen: set[str] = set()
    deduped: list[dict[str, str]] = []
    for c in combined:
        key = (c["front"].lower() + "|" + c["back"].lower()).strip()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(c)
        if len(deduped) >= max_cards:
            break
    return deduped


@app.route("/")
def root() -> Any:
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/api/decks", methods=["GET"])
def list_decks() -> Any:
    with db_lock:
        data = read_db()
        decks = [
            {
                "id": d["id"],
                "name": d["name"],
                "total": len(d["cards"]),
                "due": due_count(d),
            }
            for d in data["decks"]
        ]
        return jsonify(
            {
                "decks": decks,
                "streak": data["streak"],
                "daily_goal": data["daily_goal"],
                "reviewed_today": reviewed_today(data),
            }
        )


@app.route("/api/activity", methods=["GET"])
def get_activity() -> Any:
    with db_lock:
        data = read_db()
        activity = data.get("activity", {})
        if not isinstance(activity, dict):
            activity = {}
        return jsonify({"activity": activity})


@app.route("/api/settings", methods=["GET"])
def get_settings() -> Any:
    with db_lock:
        data = read_db()
        return jsonify(
            {
                "daily_goal": data["daily_goal"],
                "reviewed_today": reviewed_today(data),
                "remaining_today": remaining_reviews_today(data),
            }
        )


@app.route("/api/settings", methods=["PUT"])
def update_settings() -> Any:
    body = request.get_json(silent=True) or {}
    if "daily_goal" not in body:
        return jsonify({"error": "daily_goal is required."}), 400
    goal = normalize_daily_goal(body.get("daily_goal"))

    with db_lock:
        data = read_db()
        data["daily_goal"] = goal
        write_db(data)
        return jsonify(
            {
                "daily_goal": data["daily_goal"],
                "reviewed_today": reviewed_today(data),
                "remaining_today": remaining_reviews_today(data),
            }
        )


@app.route("/api/decks", methods=["POST"])
def create_deck() -> Any:
    body = request.get_json(silent=True) or {}
    name = (body.get("name") or "").strip()
    if not name:
        return jsonify({"error": "Deck name is required."}), 400

    with db_lock:
        data = read_db()
        deck = {"id": uid(), "name": name, "cards": []}
        data["decks"].append(deck)
        write_db(data)
        return jsonify(deck), 201


@app.route("/api/decks/<deck_id>", methods=["DELETE"])
def delete_deck(deck_id: str) -> Any:
    with db_lock:
        data = read_db()
        idx = next((i for i, d in enumerate(data["decks"]) if d["id"] == deck_id), -1)
        if idx < 0:
            return jsonify({"error": "Deck not found."}), 404
        if len(data["decks"]) <= 1:
            return jsonify({"error": "Cannot delete the last remaining deck."}), 400
        removed = data["decks"].pop(idx)
        write_db(data)
        return jsonify({"deleted": removed["id"]})


@app.route("/api/decks/<deck_id>/cards", methods=["GET"])
def list_cards(deck_id: str) -> Any:
    with db_lock:
        data = read_db()
        deck = get_deck(data, deck_id)
        if not deck:
            return jsonify({"error": "Deck not found."}), 404
        cards = sorted(deck["cards"], key=lambda c: c["due"])
        return jsonify({"cards": cards})


@app.route("/api/decks/<deck_id>/struggle", methods=["GET"])
def list_struggle_cards(deck_id: str) -> Any:
    with db_lock:
        data = read_db()
        deck = get_deck(data, deck_id)
        if not deck:
            return jsonify({"error": "Deck not found."}), 404
        cards = [c for c in deck["cards"] if int(c.get("missed_count", 0)) > 0]
        cards.sort(
            key=lambda c: (
                -int(c.get("missed_count", 0)),
                float(c.get("ease_factor", 2.5)),
                int(c.get("due", now_ms())),
            )
        )
        return jsonify({"cards": cards[:100]})


@app.route("/api/decks/<deck_id>/due", methods=["GET"])
def list_due(deck_id: str) -> Any:
    with db_lock:
        data = read_db()
        deck = get_deck(data, deck_id)
        if not deck:
            return jsonify({"error": "Deck not found."}), 404
        t = now_ms()
        due_all = [c for c in deck["cards"] if c["due"] <= t]
        due_all.sort(key=lambda c: c["due"])
        remaining = remaining_reviews_today(data)
        due = due_all[:remaining]
        return jsonify(
            {
                "cards": due,
                "total_due": len(due_all),
                "daily_goal": data["daily_goal"],
                "reviewed_today": reviewed_today(data),
                "remaining_today": remaining,
            }
        )


@app.route("/api/cards", methods=["POST"])
def create_card() -> Any:
    body = request.get_json(silent=True) or {}
    deck_id = body.get("deck_id")
    front = (body.get("front") or "").strip()
    back = (body.get("back") or "").strip()
    if not deck_id or not front or not back:
        return jsonify({"error": "deck_id, front, and back are required."}), 400

    with db_lock:
        data = read_db()
        deck = get_deck(data, deck_id)
        if not deck:
            return jsonify({"error": "Deck not found."}), 404
        card = new_card(front, back)
        deck["cards"].append(card)
        write_db(data)
        return jsonify(card), 201


@app.route("/api/decks/<deck_id>/cards/<card_id>", methods=["DELETE"])
def delete_card(deck_id: str, card_id: str) -> Any:
    with db_lock:
        data = read_db()
        deck = get_deck(data, deck_id)
        if not deck:
            return jsonify({"error": "Deck not found."}), 404

        idx = next((i for i, c in enumerate(deck["cards"]) if c["id"] == card_id), -1)
        if idx < 0:
            return jsonify({"error": "Card not found."}), 404

        removed = deck["cards"].pop(idx)
        write_db(data)
        return jsonify({"deleted": removed["id"], "card": removed})


@app.route("/api/decks/<deck_id>/cards/<card_id>", methods=["PUT"])
def edit_card(deck_id: str, card_id: str) -> Any:
    body = request.get_json(silent=True) or {}
    front = (body.get("front") or "").strip()
    back = (body.get("back") or "").strip()
    if not front or not back:
        return jsonify({"error": "front and back are required."}), 400

    with db_lock:
        data = read_db()
        deck = get_deck(data, deck_id)
        if not deck:
            return jsonify({"error": "Deck not found."}), 404
        card = get_card(deck, card_id)
        if not card:
            return jsonify({"error": "Card not found."}), 404
        card["front"] = front
        card["back"] = back
        write_db(data)
        return jsonify({"card": card})


@app.route("/api/decks/<deck_id>/cards/restore", methods=["POST"])
def restore_card(deck_id: str) -> Any:
    body = request.get_json(silent=True) or {}
    card_raw = body.get("card")
    if not isinstance(card_raw, dict):
        return jsonify({"error": "card object is required."}), 400
    try:
        card = coerce_card(card_raw)
    except (TypeError, ValueError):
        return jsonify({"error": "card is invalid."}), 400

    with db_lock:
        data = read_db()
        deck = get_deck(data, deck_id)
        if not deck:
            return jsonify({"error": "Deck not found."}), 404
        if any(c["id"] == card["id"] for c in deck["cards"]):
            return jsonify({"error": "Card already exists."}), 409
        deck["cards"].append(card)
        write_db(data)
        return jsonify({"card": card}), 201


@app.route("/api/cards/batch", methods=["POST"])
def create_cards_batch() -> Any:
    body = request.get_json(silent=True) or {}
    deck_id = body.get("deck_id")
    cards_in = body.get("cards") or []
    if not deck_id or not isinstance(cards_in, list):
        return jsonify({"error": "deck_id and cards[] are required."}), 400
    if len(cards_in) > 300:
        return jsonify({"error": "Maximum 300 cards per request."}), 400

    with db_lock:
        data = read_db()
        deck = get_deck(data, deck_id)
        if not deck:
            return jsonify({"error": "Deck not found."}), 404
        created = []
        for c in cards_in:
            front = (c.get("front") or "").strip()
            back = (c.get("back") or "").strip()
            if not front or not back:
                continue
            card = new_card(front, back)
            deck["cards"].append(card)
            created.append(card)
        write_db(data)
        return jsonify({"created": created, "count": len(created)})


@app.route("/api/review", methods=["POST"])
def review_card() -> Any:
    body = request.get_json(silent=True) or {}
    deck_id = body.get("deck_id")
    card_id = body.get("card_id")
    grade = body.get("grade")
    if not deck_id or not card_id or grade is None:
        return jsonify({"error": "deck_id, card_id and grade are required."}), 400
    try:
        grade_int = int(grade)
    except (TypeError, ValueError):
        return jsonify({"error": "grade must be an integer."}), 400
    if grade_int < 0 or grade_int > 5:
        return jsonify({"error": "grade must be in range 0..5."}), 400

    with db_lock:
        data = read_db()
        deck = get_deck(data, deck_id)
        if not deck:
            return jsonify({"error": "Deck not found."}), 404
        card = get_card(deck, card_id)
        if not card:
            return jsonify({"error": "Card not found."}), 404
        before = reviewed_today(data)
        data["streak"] = schedule(card, grade_int, data["streak"])
        key = today_key()
        current = int(data.get("activity", {}).get(key, 0))
        data.setdefault("activity", {})[key] = current + 1
        after = current + 1
        goal = data["daily_goal"]
        write_db(data)
        return jsonify(
            {
                "card": card,
                "streak": data["streak"],
                "daily_goal": goal,
                "reviewed_today": after,
                "goal_reached": before < goal <= after,
            }
        )


@app.route("/api/parse-scan", methods=["POST"])
def parse_scan() -> Any:
    body = request.get_json(silent=True) or {}
    text = body.get("text") or ""
    if not isinstance(text, str):
        return jsonify({"error": "text must be a string."}), 400
    if not text.strip():
        return jsonify({"candidates": [], "count": 0})
    candidates = parse_text_to_cards(text)
    return jsonify({"candidates": candidates, "count": len(candidates)})


@app.route("/api/scan-file", methods=["POST"])
def scan_file() -> Any:
    file = request.files.get("file")
    if not file:
        return jsonify({"error": "file is required (multipart/form-data)."}), 400

    content = file.read()
    if not content:
        return jsonify({"error": "Uploaded file is empty."}), 400

    filename = (file.filename or "").lower()
    mimetype = (file.mimetype or "").lower()
    is_pdf = mimetype == "application/pdf" or filename.endswith(".pdf")
    warnings: list[str] = []
    method = "unknown"

    try:
        client = _get_openai_client()
        if is_pdf:
            native_text = _pdf_extract_native_text(content, max_pages=MAX_SCAN_PAGES)
            text = native_text
            method = "pdf_native_text"

            if len(native_text) < 400:
                images = _pdf_to_png_images(content, max_pages=MAX_SCAN_PAGES)
                images = [_enhance_png_for_ocr(img) for img in images]
                ocr_text = ai_extract_text_from_images(images, client=client)
                text = (native_text + "\n\n" + ocr_text).strip() if native_text else ocr_text
                method = "pdf_ai_ocr"
                if not ocr_text:
                    warnings.append("AI OCR did not extract much text from PDF pages.")
        else:
            png_bytes = _image_to_png(content)
            png_bytes = _enhance_png_for_ocr(png_bytes)
            text = ai_extract_text_from_images([png_bytes], client=client)
            method = "ai_image"

        if not text.strip():
            return jsonify(
                {
                    "text": "",
                    "candidates": [],
                    "count": 0,
                    "method": method,
                    "warnings": warnings + ["No readable text found in uploaded file."],
                }
            )

        candidates = ai_generate_cards_from_text(text, max_cards=AI_CARD_LIMIT, client=client)
        if len(candidates) < 8:
            warnings.append("AI returned few cards; heuristic parser was added as fallback.")
            fallback = parse_text_to_cards(text)
            existing = {(c["front"].lower(), c["back"].lower()) for c in candidates}
            for c in fallback:
                key = (c["front"].lower(), c["back"].lower())
                if key in existing:
                    continue
                candidates.append(c)
                existing.add(key)
                if len(candidates) >= AI_CARD_LIMIT:
                    break
    except Exception as exc:
        return jsonify({"error": f"AI scan failed: {exc}"}), 500

    return jsonify(
        {
            "text": text,
            "candidates": candidates,
            "count": len(candidates),
            "method": method,
            "warnings": warnings,
            "text_length": len(text),
        }
    )


if __name__ == "__main__":
    with db_lock:
        if not DB_PATH.exists():
            write_db(default_db())
    app.run(host="127.0.0.1", port=8000, debug=True)
