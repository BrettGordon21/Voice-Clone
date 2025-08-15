import os
import uuid
from flask import Flask, request, render_template, send_file
from TTS.api import TTS

import pdfplumber
import docx
from ebooklib import epub

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "outputs"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Load XTTS model once
tts = TTS(model_name="xtts_v2")

# Extract text from supported file types
def extract_text(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".txt":
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    elif ext == ".pdf":
        with pdfplumber.open(file_path) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
    elif ext == ".docx":
        doc = docx.Document(file_path)
        return "\n".join(p.text for p in doc.paragraphs)
    elif ext == ".epub":
        book = epub.read_epub(file_path)
        return "\n".join(i.get_content().decode("utf-8") for i in book.get_items_of_type(9))
    else:
        return ""

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files.get("book")
        raw_text = request.form.get("text")
        voice_file = request.files.get("voice")
        language = request.form.get("language", "en")

        # Require a voice file
        if not voice_file or not voice_file.filename.endswith(".wav"):
            return "❌ You must upload a valid WAV voice file to proceed.", 400

        # Extract text
        text = ""
        if file:
            filename = os.path.join(UPLOAD_FOLDER, f"{uuid.uuid4()}{os.path.splitext(file.filename)[1]}")
            file.save(filename)
            text = extract_text(filename)
        elif raw_text:
            text = raw_text

        if not text.strip():
            return "❌ No valid text found.", 400

        text = text.strip()[:4000]  # Truncate for now

        # Save uploaded voice file
        voice_path = os.path.join(UPLOAD_FOLDER, f"{uuid.uuid4()}.wav")
        voice_file.save(voice_path)

        output_path = os.path.join(OUTPUT_FOLDER, f"narration_{uuid.uuid4()}.wav")

        # Synthesize speech
        tts.tts_to_file(
            text=text,
            speaker_wav=voice_path,
            language=language,
            file_path=output_path
        )

        return render_template("index.html", output_file=output_path)

    return render_template("index.html")

@app.route("/outputs/<filename>")
def serve_output(filename):
    return send_file(os.path.join(OUTPUT_FOLDER, filename), mimetype="audio/wav")

if __name__ == "__main__":
    app.run(debug=True)
