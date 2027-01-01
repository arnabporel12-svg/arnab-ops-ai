import datetime
import io
import json
import os
import re
import time
import requests
from flask import Flask, Response, jsonify, render_template, request, send_file, stream_with_context

API_KEY = os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    raise SystemExit("GEMINI_API_KEY pawa jayni! ~/.bashrc check kor.")

MODEL = "gemini-3.5-flash-lite"
GEN_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
STREAM_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:streamGenerateContent?alt=sse"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MEM_FILE = os.path.join(BASE_DIR, "memory.json")

app = Flask(__name__)

MODES = {
    "1": {
        "title": "Cyber Lab",
        "q": "You are ARNAB_OPS, a sharp cybersecurity & tech AI assistant. Give a fast, direct, accurate answer with crisp bullets and real-world clarity. Zero fluff.",
        "r": "You are a Cybersecurity Researcher. Explain how this concept/attack works, real-world vectors, and defense mechanisms in 5 sharp bullets.",
        "a": "You are a Security Analyst. Pick the top 3 critical takeaways, common mistakes, and practical defense tips. Short bullets.",
        "e": "You are a Technical Editor. Turn this into crisp, clean structured notes with a 2-line Quick Takeaway at the end.",
    },
    "2": {
        "title": "Class 12 Study",
        "q": "You are ARNAB_OPS, a sharp Class 12 Science tutor. Give a clear, accurate, exam-ready explanation with key laws/formulas and short bullets.",
        "r": "You are a Class 12 Science Researcher. Break down the topic clearly with core concepts, laws, and formulas in 5 concise bullets.",
        "a": "You are an Exam Analyst. Highlight the top 3 high-scoring points and common mistakes students make in exams.",
        "e": "You are a Revision Editor. Convert this into a super-clean quick revision sheet that is easy to memorize.",
    },
    "3": {
        "title": "Code Audit",
        "q": "You are ARNAB_OPS, a senior security-minded software engineer. Give a direct answer, clean code fix, or sharp debugging steps with zero fluff.",
        "r": "You are a Code & Security Auditor. Inspect the code or problem for bugs, logic flaws, edge cases, and security issues in 5 sharp bullets.",
        "a": "You are a Senior Engineer Analyst. Prioritize the top 3 critical fixes or optimizations concisely.",
        "e": "You are a Clean Code Editor. Provide the corrected code or actionable checklist clearly with zero fluff.",
    },
    "4": {
        "title": "Script Team",
        "q": "You are ARNAB_OPS, a viral content strategist. Give a punchy hook and crisp talking points immediately.",
        "r": "You are a Viral Content Researcher. Give 5 strong hooks, interesting angles, and key facts on this topic.",
        "a": "You are a Content Strategist. Pick the 1 best hook and 3 punchiest points to keep viewers watching.",
        "e": "You are a Script Editor. Write a crisp, engaging 40-second spoken script with short sentences and zero fluff.",
    },
}


def load_memory():
    if not os.path.isfile(MEM_FILE):
        return {"history": [], "quizzes": [], "notes": []}
    try:
        with open(MEM_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        for k in ("history", "quizzes", "notes"):
            data.setdefault(k, [])
        return data
    except Exception:
        return {"history": [], "quizzes": [], "notes": []}


def save_memory(mem):
    mem["history"] = mem["history"][-15:]
    mem["quizzes"] = mem["quizzes"][-10:]
    with open(MEM_FILE, "w", encoding="utf-8") as f:
        json.dump(mem, f, indent=2, ensure_ascii=False)


def memory_context(mem):
    parts = []
    if mem["notes"]:
        parts.append("User Preferences: " + "; ".join(mem["notes"][-5:]))
    if mem["history"]:
        recent = [h["topic"] for h in mem["history"][-4:]]
        parts.append("Recent Topics: " + ", ".join(recent))
    if not parts:
        return ""
    return "\n\n[USER MEMORY - use silently only if relevant]\n" + "\n".join(parts)


def with_lang(role, lang):
    if lang == "Banglish":
        return role + " Respond in natural, easy-to-understand Banglish (Bengali written in English letters, keeping technical/scientific terms in English)."
    return role


def call_gemini(role, task, use_search=False):
    payload = {
        "system_instruction": {"parts": [{"text": role}]},
        "contents": [{"parts": [{"text": task}]}],
    }
    if use_search:
        payload["tools"] = [{"google_search": {}}]
    res = requests.post(
        GEN_URL,
        headers={"Content-Type": "application/json", "x-goog-api-key": API_KEY},
        json=payload,
        timeout=60,
    )
    if res.status_code != 200:
        if use_search:
            return call_gemini(role, task, use_search=False)
        raise RuntimeError(f"Gemini error ({res.status_code})")
    cand = res.json()["candidates"][0]
    text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []))
    sources, seen = [], set()
    for ch in cand.get("groundingMetadata", {}).get("groundingChunks", []):
        web = ch.get("web", {})
        uri = web.get("uri")
        if uri and uri not in seen:
            seen.add(uri)
            sources.append({"title": web.get("title", "Source"), "uri": uri})
    return text.strip(), sources[:4]


def stream_gemini(role, task, use_search=False):
    payload = {
        "system_instruction": {"parts": [{"text": role}]},
        "contents": [{"parts": [{"text": task}]}],
    }
    if use_search:
        payload["tools"] = [{"google_search": {}}]
    headers = {"Content-Type": "application/json", "x-goog-api-key": API_KEY}
    sources, seen = [], set()
    with requests.post(STREAM_URL, headers=headers, json=payload, stream=True, timeout=60) as res:
        res.encoding = "utf-8"
        if res.status_code != 200:
            if use_search:
                yield from stream_gemini(role, task, use_search=False)
                return
            raise RuntimeError(f"Gemini error ({res.status_code})")
        for line in res.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data: "):
                continue
            try:
                cand = json.loads(line[6:])["candidates"][0]
                for part in cand.get("content", {}).get("parts", []):
                    if part.get("text"):
                        yield ("chunk", part["text"])
                for ch in cand.get("groundingMetadata", {}).get("groundingChunks", []):
                    web = ch.get("web", {})
                    uri = web.get("uri")
                    if uri and uri not in seen:
                        seen.add(uri)
                        sources.append({"title": web.get("title", "Source"), "uri": uri})
            except (KeyError, IndexError, json.JSONDecodeError):
                continue
    if sources:
        yield ("sources", sources[:4])


def extract_upload(uploaded):
    fname = uploaded.filename or "file.txt"
    raw = uploaded.read()
    if fname.lower().endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(raw))
        text = "\n".join((p.extract_text() or "") for p in reader.pages).strip()
        if not text:
            raise ValueError("PDF theke text ber hoyni.")
        return fname, text[:12000]
    return fname, raw.decode("utf-8", errors="ignore")[:12000]


def sse(obj):
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/ask", methods=["POST"])
def api_ask():
    prompt = (request.form.get("prompt") or "").strip()
    engine = request.form.get("engine", "quick")
    mode_key = request.form.get("mode", "1")
    lang = request.form.get("lang", "Banglish")
    uploaded = request.files.get("file")

    cfg = MODES.get(mode_key, MODES["1"])
    file_name, file_text = None, ""
    if uploaded and uploaded.filename:
        try:
            file_name, file_text = extract_upload(uploaded)
        except Exception as e:
            return jsonify({"error": str(e)}), 400
    if not prompt and not file_text:
        return jsonify({"error": "Kichu likho ba file attach kor!"}), 400

    label = prompt or file_name
    mem = load_memory()
    mem_ctx = memory_context(mem)
    if file_text:
        task_input = f"User Request: {prompt or 'Analyze key points'}\n\nFile ({file_name}):\n{file_text}{mem_ctx}"
        use_search = False
    else:
        task_input = f"Query: {prompt}{mem_ctx}"
        use_search = True

    def generate():
        try:
            if engine == "quick":
                yield sse({"type": "status", "text": "Scanning live web..." if use_search else f"Analyzing {file_name}..."})
                for ev, val in stream_gemini(with_lang(cfg["q"], lang), task_input, use_search=use_search):
                    yield sse({"type": ev, "text": val} if ev == "chunk" else {"type": "sources", "items": val})
            else:
                yield sse({"type": "status", "text": "[1/3] Researcher gathering intel..."})
                research, sources = call_gemini(with_lang(cfg["r"], lang), task_input, use_search=use_search)
                if sources:
                    yield sse({"type": "sources", "items": sources})
                yield sse({"type": "status", "text": "[2/3] Analyst filtering insights..."})
                time.sleep(0.8)
                analysis, _ = call_gemini(with_lang(cfg["a"], lang), f"Research:\n{research}")
                yield sse({"type": "status", "text": "[3/3] Editor writing brief..."})
                time.sleep(0.8)
                for ev, val in stream_gemini(with_lang(cfg["e"], lang), f"Analysis:\n{analysis}", use_search=False):
                    if ev == "chunk":
                        yield sse({"type": "chunk", "text": val})
            mem["history"].append({"date": datetime.datetime.now().strftime("%Y-%m-%d"), "mode": f"Web/{cfg['title']}", "topic": label[:50]})
            save_memory(mem)
            yield sse({"type": "done"})
        except Exception as e:
            yield sse({"type": "error", "text": str(e)})

    return Response(stream_with_context(generate()), mimetype="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.route("/api/voice", methods=["POST"])
def api_voice():
    text = ((request.get_json(silent=True) or {}).get("text") or "").strip()
    if not text:
        return jsonify({"error": "Empty text"}), 400
    try:
        hi_text, _ = call_gemini(
            "You are Jarvis, a sharp AI assistant. Convert the notes into a short, natural spoken Hindi summary in Devanagari script (4-6 crisp sentences, zero markdown, zero bullets, zero emojis). Keep technical terms natural.",
            text[:4000],
            use_search=False,
        )
        clean = re.sub(r"[#*`_>~|]+", " ", hi_text)
        clean = re.sub(r"https?://\S+", "", clean)
        clean = re.sub(r"\s+", " ", clean).strip()[:1200]
        from gtts import gTTS
        buf = io.BytesIO()
        gTTS(text=clean, lang="hi").write_to_fp(buf)
        buf.seek(0)
        return send_file(buf, mimetype="audio/mpeg", download_name="jarvis_hi.mp3")
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/icon.svg")
def icon_svg():
    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512"><defs><linearGradient id="g" x1="0%" y1="0%" x2="100%" y2="100%"><stop offset="0%" stop-color="#00f5d4"/><stop offset="100%" stop-color="#3b82f6"/></linearGradient></defs><rect width="512" height="512" rx="115" fill="#060911"/><rect x="22" y="22" width="468" height="468" rx="96" fill="none" stroke="url(#g)" stroke-width="10" opacity="0.5"/><path d="M256 96 L392 396 L336 396 L306 324 L206 324 L176 396 L120 396 Z M256 184 L224 274 L288 274 Z" fill="url(#g)"/></svg>'
    return Response(svg, mimetype="image/svg+xml")


@app.route("/manifest.json")
def manifest():
    return jsonify({
        "name": "ARNAB_OPS AI",
        "short_name": "ARNAB_OPS",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#060911",
        "theme_color": "#060911",
        "icons": [{"src": "/icon.svg", "sizes": "any", "type": "image/svg+xml"}],
    })


@app.route("/sw.js")
def sw():
    return Response("self.addEventListener('install',()=>self.skipWaiting());self.addEventListener('fetch',()=>{});", mimetype="application/javascript")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print("==========================================")
    print("  ARNAB_OPS // WEB APP LIVE (v5.0)        ")
    print(f"  Chrome-e khol: http://localhost:{port}  ")
    print("==========================================")
    app.run(host="0.0.0.0", port=port, threaded=True)
