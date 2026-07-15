"""
OCR Evaluation Harness — Flask backend.

Everything is recorded in SQLite (see db.py). The UI lets you:
  - create a case-sheet document
  - upload each page's image + ground-truth .txt
  - point at any OCR model endpoint and run it on a page
  - see metrics (CER/WER/accuracy) + a visual word diff
  - compare models on a leaderboard

Run:  python app.py   ->  http://127.0.0.1:5000
"""

import os
import uuid
import json
import time
from flask import Flask, request, jsonify, render_template, send_from_directory, Response

import db
import metrics
import ocr_client
from ocr_client import run_ocr

BASE = os.path.dirname(os.path.abspath(__file__))
UPLOADS = os.path.join(BASE, "uploads")
os.makedirs(UPLOADS, exist_ok=True)

DEFAULT_PROMPT = (
    "You are a precise OCR transcription engine. Transcribe every piece of text "
    "visible in this medical case sheet image, exactly as it appears.\n\n"
    "Rules:\n"
    "- Preserve the original reading order, line breaks, and layout (top-to-bottom, "
    "left-to-right; keep columns and sections separate).\n"
    "- Transcribe both printed and handwritten text: headers, field labels, values, "
    "checkboxes, numbers, dates, units, and abbreviations, exactly as written.\n"
    "- Keep medical terms, drug names, dosages, and measurements verbatim. Do not "
    "correct spelling, expand abbreviations, translate, normalize, or reformat.\n"
    "- Do not summarize, interpret, or add anything that is not physically present.\n"
    "- If a word or character is truly illegible, write [illegible] in its place. "
    "Do not guess.\n"
    "- Output ONLY the raw transcribed text. No commentary, no markdown, no code fences."
)

app = Flask(__name__)
# Re-read template files on each request so UI edits show up without a restart.
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.jinja_env.auto_reload = True
db.init_db()


@app.route("/")
def index():
    return render_template("index.html", default_prompt=DEFAULT_PROMPT)


@app.route("/uploads/<path:fn>")
def uploaded_file(fn):
    return send_from_directory(UPLOADS, fn)


@app.route("/api/test_connection", methods=["POST"])
def test_connection():
    cfg = request.json
    try:
        info = ocr_client.test_connection(cfg["api_type"], cfg["endpoint"])
        return jsonify(ok=True, **info)
    except Exception as e:
        return jsonify(ok=False, error=str(e))


# ---------- documents ----------

@app.route("/api/documents", methods=["GET", "POST"])
def documents():
    if request.method == "POST":
        name = (request.json.get("name") or "").strip()
        if not name:
            return jsonify(error="name required"), 400
        try:
            doc_id = db.create_document(name, request.json.get("notes", ""))
        except Exception as e:
            return jsonify(error=str(e)), 400
        return jsonify(id=doc_id)
    return jsonify(documents=db.list_documents())


@app.route("/api/documents/<int:doc_id>", methods=["DELETE"])
def delete_document(doc_id):
    db.delete_document(doc_id)
    return jsonify(ok=True)


@app.route("/api/documents/<int:doc_id>/pages")
def doc_pages(doc_id):
    return jsonify(pages=db.list_pages(doc_id))


@app.route("/api/documents/<int:doc_id>/leaderboard")
def leaderboard(doc_id):
    return jsonify(rows=db.document_leaderboard(doc_id))


# ---------- pages ----------

@app.route("/api/pages", methods=["POST"])
def create_page():
    """Multipart: document_id, page_number, image (file), ground_truth (file or text)."""
    doc_id = int(request.form["document_id"])
    page_number = int(request.form["page_number"])

    image = request.files.get("image")
    if not image or not image.filename:
        return jsonify(error="image file required"), 400
    ext = os.path.splitext(image.filename)[1].lower() or ".png"
    stored = f"doc{doc_id}_p{page_number}_{uuid.uuid4().hex[:8]}{ext}"
    image.save(os.path.join(UPLOADS, stored))

    gt_text = request.form.get("ground_truth_text", "")
    gt_file = request.files.get("ground_truth")
    if gt_file and gt_file.filename:
        gt_text = gt_file.read().decode("utf-8", errors="replace")

    page_id = db.upsert_page(doc_id, page_number, stored, image.filename, gt_text)
    return jsonify(id=page_id)


@app.route("/api/pages/<int:page_id>")
def get_page(page_id):
    page = db.get_page(page_id)
    if not page:
        return jsonify(error="not found"), 404
    page["runs"] = db.list_runs(page_id)
    return jsonify(page=page)


@app.route("/api/pages/<int:page_id>/ground_truth", methods=["PUT"])
def edit_gt(page_id):
    db.update_ground_truth(page_id, request.json.get("text", ""))
    return jsonify(ok=True)


@app.route("/api/pages/<int:page_id>", methods=["DELETE"])
def del_page(page_id):
    db.delete_page(page_id)
    return jsonify(ok=True)


# ---------- run OCR ----------

@app.route("/api/pages/<int:page_id>/run", methods=["POST"])
def run(page_id):
    page = db.get_page(page_id)
    if not page:
        return jsonify(error="page not found"), 404

    cfg = request.json
    api_type = cfg["api_type"]
    endpoint = cfg["endpoint"].strip()
    model = cfg["model"].strip()
    prompt = cfg.get("prompt") or DEFAULT_PROMPT
    image_path = os.path.join(UPLOADS, page["image_filename"])

    run_row = {
        "page_id": page_id, "api_type": api_type, "endpoint": endpoint,
        "model": model, "prompt": prompt,
    }

    try:
        text, latency = run_ocr(api_type, endpoint, model, prompt, image_path)
    except Exception as e:
        run_row.update({
            "ocr_text": "", "status": "error", "error": str(e), "latency_ms": 0,
            "cer": None, "wer": None, "char_accuracy": None, "word_accuracy": None,
            "edit_distance_char": None, "edit_distance_word": None,
            "ref_char_len": None, "ref_word_len": None,
            "hyp_char_len": None, "hyp_word_len": None,
        })
        db.insert_run(run_row)
        return jsonify(error=str(e)), 502

    m = metrics.compute(page["ground_truth_text"], text)
    run_row.update({
        "ocr_text": text, "status": "ok", "error": "", "latency_ms": latency, **m,
    })
    run_id = db.insert_run(run_row)

    return jsonify(
        run_id=run_id,
        ocr_text=text,
        latency_ms=latency,
        metrics=m,
        diff_html=metrics.word_diff_html(page["ground_truth_text"], text),
    )


@app.route("/api/pages/<int:page_id>/run_stream", methods=["POST"])
def run_stream(page_id):
    page = db.get_page(page_id)
    if not page:
        return jsonify(error="page not found"), 404

    cfg = request.json
    api_type = cfg["api_type"]
    endpoint = cfg["endpoint"].strip()
    model = cfg["model"].strip()
    prompt = cfg.get("prompt") or DEFAULT_PROMPT
    image_path = os.path.join(UPLOADS, page["image_filename"])
    gt = page["ground_truth_text"]

    def sse(obj):
        return "data: " + json.dumps(obj) + "\n\n"

    def generate():
        base = {"page_id": page_id, "api_type": api_type, "endpoint": endpoint,
                "model": model, "prompt": prompt}
        collected = []
        start = time.time()
        try:
            for chunk in ocr_client.run_ocr_stream(api_type, endpoint, model, prompt, image_path):
                collected.append(chunk)
                yield sse({"type": "chunk", "text": chunk})
        except Exception as e:
            base.update({"ocr_text": "".join(collected), "status": "error", "error": str(e),
                         "latency_ms": int((time.time() - start) * 1000),
                         "cer": None, "wer": None, "char_accuracy": None, "word_accuracy": None,
                         "edit_distance_char": None, "edit_distance_word": None,
                         "ref_char_len": None, "ref_word_len": None,
                         "hyp_char_len": None, "hyp_word_len": None})
            db.insert_run(base)
            yield sse({"type": "error", "error": str(e)})
            return

        text = "".join(collected).strip()
        latency = int((time.time() - start) * 1000)
        m = metrics.compute(gt, text)
        base.update({"ocr_text": text, "status": "ok", "error": "", "latency_ms": latency, **m})
        run_id = db.insert_run(base)
        yield sse({"type": "done", "run_id": run_id, "latency_ms": latency,
                   "metrics": m, "diff_html": metrics.word_diff_html(gt, text)})

    return Response(generate(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.route("/api/runs/<int:run_id>/diff")
def run_diff(run_id):
    r = db.get_run(run_id)
    if not r:
        return jsonify(error="not found"), 404
    page = db.get_page(r["page_id"])
    return jsonify(diff_html=metrics.word_diff_html(page["ground_truth_text"], r["ocr_text"]))


# ---------- configs ----------

@app.route("/api/configs", methods=["GET", "POST"])
def configs():
    if request.method == "POST":
        c = request.json
        db.save_config(c["name"], c["api_type"], c["endpoint"], c["model"], c.get("prompt", ""))
        return jsonify(ok=True)
    return jsonify(configs=db.list_configs())


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5050"))
    # No debug/reloader: the auto-reloader can leave a wedged process that
    # accepts no connections. This is a local single-user tool, so keep it simple.
    app.run(host="127.0.0.1", port=port, debug=False, use_reloader=False, threaded=True)
