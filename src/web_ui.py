"""
Kural-Chat 98M: Standalone Modern Browser Web UI
===============================================
Zero external web dependencies (uses standard python http.server).
Features:
- Glassmorphic dark mode with ambient gold accents
- Live Token Streaming via Server-Sent Events (SSE)
- Fast Parameter Controls (Temperature, Top-k, Max Tokens)
- Quick Prompt Starters (Tirukkural, Poetry, Tech, Summary)
- Document QA (RAG) context drawer
- One-click copy, clear, and response metrics
"""

import sys
import json
import urllib.parse
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.inference_engine import KuralInferenceEngine

# Global Engine Instance
ENGINE = None

HTML_PAGE = """<!DOCTYPE html>
<html lang="ta">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>குறள்-LLM | Kural-LLM 92M Studio</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Mukta+Malar:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg: #090d16;
            --surface: #111827;
            --surface-hover: #1f293d;
            --surface-glass: rgba(17, 24, 39, 0.75);
            --primary: #f59e0b;
            --primary-glow: rgba(245, 158, 11, 0.28);
            --primary-light: #fbbf24;
            --secondary: #38bdf8;
            --text: #f8fafc;
            --text-muted: #94a3b8;
            --border: #1e293b;
            --border-highlight: rgba(245, 158, 11, 0.4);
            --user-bubble: linear-gradient(135deg, #2563eb, #1d4ed8);
            --bot-bubble: rgba(17, 24, 39, 0.9);
        }
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            background: var(--bg);
            background-image: 
                radial-gradient(at 0% 0%, rgba(245, 158, 11, 0.08) 0px, transparent 50%),
                radial-gradient(at 100% 100%, rgba(56, 189, 248, 0.06) 0px, transparent 50%);
            color: var(--text);
            font-family: 'Plus Jakarta Sans', 'Mukta Malar', sans-serif;
            display: flex;
            flex-direction: column;
            height: 100vh;
            overflow: hidden;
        }
        
        /* Header */
        header {
            padding: 14px 28px;
            background: var(--surface-glass);
            backdrop-filter: blur(12px);
            border-bottom: 1px solid var(--border);
            display: flex;
            align-items: center;
            justify-content: space-between;
            z-index: 10;
        }
        .logo-wrap {
            display: flex;
            align-items: center;
            gap: 12px;
        }
        .logo-icon {
            width: 36px;
            height: 36px;
            background: linear-gradient(135deg, var(--primary), #d97706);
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.25rem;
            color: #000;
            box-shadow: 0 0 15px var(--primary-glow);
        }
        .logo-title {
            font-weight: 700;
            font-size: 1.15rem;
            letter-spacing: -0.02em;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .badge {
            background: var(--primary-glow);
            border: 1px solid var(--primary);
            padding: 2px 8px;
            border-radius: 12px;
            font-size: 0.72rem;
            font-weight: 600;
            color: var(--primary-light);
        }
        .status-dot {
            width: 8px;
            height: 8px;
            background: #10b981;
            border-radius: 50%;
            box-shadow: 0 0 8px #10b981;
            display: inline-block;
            margin-right: 4px;
        }
        
        .header-controls {
            display: flex;
            align-items: center;
            gap: 12px;
        }
        .pill-btn {
            background: var(--surface-hover);
            color: var(--text-muted);
            border: 1px solid var(--border);
            padding: 7px 14px;
            border-radius: 20px;
            cursor: pointer;
            font-size: 0.82rem;
            font-weight: 600;
            display: flex;
            align-items: center;
            gap: 6px;
            transition: all 0.2s ease;
        }
        .pill-btn:hover {
            color: var(--text);
            border-color: var(--text-muted);
        }
        .pill-btn.active {
            background: linear-gradient(135deg, var(--primary), #d97706);
            color: #000;
            border-color: var(--primary);
            box-shadow: 0 0 12px var(--primary-glow);
        }

        /* Settings Drawer */
        #settings-drawer {
            display: none;
            padding: 16px 28px;
            background: rgba(15, 23, 42, 0.95);
            border-bottom: 1px solid var(--border);
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
        }
        #settings-drawer.show { display: grid; }
        .setting-item { display: flex; flex-direction: column; gap: 6px; }
        .setting-item label { font-size: 0.78rem; color: var(--text-muted); display: flex; justify-content: space-between; }
        .setting-item input[type="range"] { accent-color: var(--primary); }

        /* RAG Drawer */
        #rag-drawer {
            display: none;
            padding: 14px 28px;
            background: #0d1527;
            border-bottom: 1px solid var(--border);
        }
        #rag-drawer.show { display: block; }
        #rag-drawer textarea {
            width: 100%;
            height: 70px;
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 10px;
            color: var(--text);
            padding: 10px 14px;
            font-size: 0.85rem;
            resize: vertical;
            outline: none;
            font-family: inherit;
        }
        #rag-drawer textarea:focus { border-color: var(--primary); }

        /* Chat Area */
        #chat-window {
            flex: 1;
            overflow-y: auto;
            padding: 24px 28px;
            display: flex;
            flex-direction: column;
            gap: 18px;
            scroll-behavior: smooth;
        }
        
        /* Empty Welcome Hero */
        #hero-welcome {
            margin: auto;
            text-align: center;
            max-width: 560px;
            padding: 20px;
        }
        #hero-welcome h2 {
            font-size: 1.8rem;
            font-weight: 700;
            margin-bottom: 8px;
            background: linear-gradient(135deg, var(--text), var(--primary-light));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        #hero-welcome p {
            color: var(--text-muted);
            font-size: 0.92rem;
            line-height: 1.6;
            margin-bottom: 24px;
        }
        .starters-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 10px;
        }
        .starter-card {
            background: var(--surface);
            border: 1px solid var(--border);
            padding: 12px 14px;
            border-radius: 12px;
            text-align: left;
            cursor: pointer;
            transition: all 0.2s;
        }
        .starter-card:hover {
            border-color: var(--primary);
            background: var(--surface-hover);
            transform: translateY(-2px);
        }
        .starter-card h4 { font-size: 0.85rem; color: var(--primary-light); margin-bottom: 4px; }
        .starter-card p { font-size: 0.78rem; color: var(--text-muted); margin: 0; }

        /* Messages */
        .message-row {
            display: flex;
            width: 100%;
        }
        .message-row.user { justify-content: flex-end; }
        .message-row.bot { justify-content: flex-start; }

        .message {
            max-width: 78%;
            padding: 14px 18px;
            border-radius: 16px;
            line-height: 1.65;
            font-size: 0.96rem;
            word-break: break-word;
            position: relative;
        }
        .user-msg {
            background: var(--user-bubble);
            color: #fff;
            border-bottom-right-radius: 4px;
            box-shadow: 0 4px 15px rgba(37, 99, 235, 0.25);
        }
        .bot-msg {
            background: var(--bot-bubble);
            border: 1px solid var(--border);
            border-bottom-left-radius: 4px;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
        }
        .bot-header {
            font-size: 0.72rem;
            font-weight: 700;
            color: var(--primary);
            margin-bottom: 6px;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        .bot-actions {
            margin-top: 8px;
            padding-top: 6px;
            border-top: 1px solid var(--border);
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-size: 0.72rem;
            color: var(--text-muted);
        }
        .copy-btn {
            background: transparent;
            border: none;
            color: var(--text-muted);
            cursor: pointer;
            font-size: 0.75rem;
            display: flex;
            align-items: center;
            gap: 4px;
        }
        .copy-btn:hover { color: var(--primary); }

        /* Input Area */
        footer {
            padding: 16px 28px 20px;
            background: var(--surface-glass);
            backdrop-filter: blur(12px);
            border-top: 1px solid var(--border);
            display: flex;
            flex-direction: column;
            gap: 8px;
        }
        .input-row {
            display: flex;
            gap: 12px;
            align-items: center;
        }
        #input-box {
            flex: 1;
            background: #090e1a;
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 14px 18px;
            color: var(--text);
            font-size: 0.95rem;
            outline: none;
            font-family: inherit;
            transition: all 0.2s;
        }
        #input-box:focus {
            border-color: var(--primary);
            box-shadow: 0 0 0 3px var(--primary-glow);
        }
        #send-btn {
            background: linear-gradient(135deg, var(--primary), #d97706);
            color: #000;
            border: none;
            border-radius: 14px;
            padding: 0 24px;
            height: 48px;
            font-weight: 700;
            font-size: 0.95rem;
            cursor: pointer;
            display: flex;
            align-items: center;
            gap: 6px;
            box-shadow: 0 0 15px var(--primary-glow);
            transition: all 0.2s;
        }
        #send-btn:hover { opacity: 0.95; transform: scale(1.02); }
        #send-btn:disabled { opacity: 0.4; cursor: not-allowed; transform: none; box-shadow: none; }
        
        .footer-note {
            font-size: 0.7rem;
            color: var(--text-muted);
            text-align: center;
            display: flex;
            justify-content: center;
            align-items: center;
            gap: 12px;
        }
        .footer-note a { color: var(--primary-light); text-decoration: none; }
        .footer-note a:hover { text-decoration: underline; }
    </style>
</head>
<body>

    <!-- Header -->
    <header>
        <div class="logo-wrap">
            <div class="logo-icon">📜</div>
            <div class="logo-title">
                Kural-LLM
                <span class="badge"><span class="status-dot"></span>v4 Stage 3 (91.6M)</span>
            </div>
        </div>
        
        <div class="header-controls">
            <button class="pill-btn active" id="btn-factual" onclick="setMode('factual')">🎯 Factual</button>
            <button class="pill-btn" id="btn-creative" onclick="setMode('creative')">✨ Creative</button>
            <button class="pill-btn" id="btn-rag" onclick="toggleRag()">📚 Context RAG</button>
            <button class="pill-btn" onclick="toggleSettings()">⚙️ Settings</button>
            <button class="pill-btn" onclick="clearChat()">🗑️ Clear</button>
        </div>
    </header>

    <!-- Settings Drawer -->
    <div id="settings-drawer">
        <div class="setting-item">
            <label>Temperature <span id="temp-val">0.7</span></label>
            <input type="range" id="param-temp" min="0.1" max="1.5" step="0.05" value="0.7" oninput="document.getElementById('temp-val').innerText=this.value">
        </div>
        <div class="setting-item">
            <label>Top-k <span id="topk-val">40</span></label>
            <input type="range" id="param-topk" min="1" max="100" step="1" value="40" oninput="document.getElementById('topk-val').innerText=this.value">
        </div>
        <div class="setting-item">
            <label>Max New Tokens <span id="tokens-val">150</span></label>
            <input type="range" id="param-tokens" min="20" max="400" step="10" value="150" oninput="document.getElementById('tokens-val').innerText=this.value">
        </div>
    </div>

    <!-- RAG Context Drawer -->
    <div id="rag-drawer">
        <div style="font-size: 0.78rem; color: var(--primary); margin-bottom: 6px; font-weight: 600;">📖 Document Context / Reference Passage (Tamil or English):</div>
        <textarea id="rag-context" placeholder="இங்கே குறிப்பிட்ட ஆவண உரை அல்லது தகவலை ஒட்டவும் (Paste reference text here)..."></textarea>
    </div>

    <!-- Chat Window -->
    <div id="chat-window">
        <div id="hero-welcome">
            <h2>வணக்கம்! குறள்-LLM உங்களை வரவேற்கிறது</h2>
            <p>91.59M அளவிலான இந்த தமிழ் மொழி மாதிரி, 1.48 பில்லியன் டோக்கன்களில் முழுமையாக தமிழ் மொழியில் பயிற்சி பெற்றது.</p>
            <div class="starters-grid">
                <div class="starter-card" onclick="useStarter('தமிழ்நாட்டின் சிறப்பு பற்றி கூறுக.')">
                    <h4>🏛️ பண்பாடு</h4>
                    <p>தமிழ்நாட்டின் சிறப்பு பற்றி கூறுக.</p>
                </div>
                <div class="starter-card" onclick="useStarter('செயற்கை நுண்ணறிவு மனித வாழ்வில் ஏற்படுத்தும் மாற்றங்கள்:')">
                    <h4>🤖 தொழில்நுட்பம்</h4>
                    <p>AI தொழில்நுட்பம் மனித வாழ்வில்...</p>
                </div>
                <div class="starter-card" onclick="useStarter('அறம் என்றால் என்ன? சுருக்கமாக விளக்குக.')">
                    <h4>📜 திருக்குறள் நெறி</h4>
                    <p>அறம் என்றால் என்ன? விளக்குக.</p>
                </div>
                <div class="starter-card" onclick="useStarter('இயற்கை விவசாயத்தின் நன்மைகள்:')">
                    <h4>🌾 விவசாயம்</h4>
                    <p>இயற்கை விவசாயத்தின் நன்மைகள்...</p>
                </div>
            </div>
        </div>
    </div>

    <!-- Input Footer -->
    <footer>
        <div class="input-row">
            <input type="text" id="input-box" placeholder="தமிழில் ஏதேனும் கேட்கவும்... (Ask anything in Tamil)" onkeydown="if(event.key==='Enter') sendMessage()">
            <button id="send-btn" onclick="sendMessage()">
                <span>அனுப்பு</span>
                <span>➤</span>
            </button>
        </div>
        <div class="footer-note">
            <span>Model: Kural-LLM v4 (45,269 Steps)</span>
            <span>•</span>
            <a href="https://huggingface.co/mogesh2004/Kural-LLM" target="_blank">🤗 Hugging Face Weights</a>
            <span>•</span>
            <a href="https://github.com/mogesh-developer/Kural-LLM" target="_blank">💻 GitHub Repository</a>
        </div>
    </footer>

    <script>
        let currentMode = 'factual';
        
        function setMode(mode) {
            currentMode = mode;
            document.getElementById('btn-factual').classList.toggle('active', mode === 'factual');
            document.getElementById('btn-creative').classList.toggle('active', mode === 'creative');
            if (mode === 'factual') {
                document.getElementById('param-temp').value = 0.3;
                document.getElementById('temp-val').innerText = '0.3';
            } else {
                document.getElementById('param-temp').value = 0.85;
                document.getElementById('temp-val').innerText = '0.85';
            }
        }

        function toggleSettings() {
            const drawer = document.getElementById('settings-drawer');
            drawer.classList.toggle('show');
        }

        function toggleRag() {
            const drawer = document.getElementById('rag-drawer');
            const btn = document.getElementById('btn-rag');
            drawer.classList.toggle('show');
            btn.classList.toggle('active');
        }

        function useStarter(text) {
            document.getElementById('input-box').value = text;
            sendMessage();
        }

        function clearChat() {
            document.getElementById('chat-window').innerHTML = `
                <div id="hero-welcome">
                    <h2>வணக்கம்! குறள்-LLM உங்களை வரவேற்கிறது</h2>
                    <p>91.59M அளவிலான இந்த தமிழ் மொழி மாதிரி, 1.48 பில்லியன் டோக்கன்களில் முழுமையாக தமிழ் மொழியில் பயிற்சி பெற்றது.</p>
                </div>
            `;
        }

        async function sendMessage() {
            const input = document.getElementById('input-box');
            const text = input.value.trim();
            if (!text) return;
            
            const hero = document.getElementById('hero-welcome');
            if (hero) hero.remove();

            input.value = '';
            document.getElementById('send-btn').disabled = true;

            const chat = document.getElementById('chat-window');

            // User Message
            const userRow = document.createElement('div');
            userRow.className = 'message-row user';
            userRow.innerHTML = `<div class="message user-msg">${escapeHtml(text)}</div>`;
            chat.appendChild(userRow);

            // Bot Placeholder
            const botRow = document.createElement('div');
            botRow.className = 'message-row bot';
            const botId = 'bot-' + Date.now();
            botRow.innerHTML = `
                <div class="message bot-msg">
                    <div class="bot-header">
                        <span>📜 குறள்-LLM</span>
                        <span class="bot-stats" id="stats-${botId}">Generating...</span>
                    </div>
                    <div id="${botId}"></div>
                    <div class="bot-actions" id="actions-${botId}" style="display:none;">
                        <span id="speed-${botId}"></span>
                        <button class="copy-btn" onclick="copyText('${botId}')">📋 Copy</button>
                    </div>
                </div>
            `;
            chat.appendChild(botRow);
            chat.scrollTop = chat.scrollHeight;

            const botDiv = document.getElementById(botId);
            const ragContext = document.getElementById('rag-context').value.trim();
            const temp = parseFloat(document.getElementById('param-temp').value);
            const topk = parseInt(document.getElementById('param-topk').value);
            const maxTokens = parseInt(document.getElementById('param-tokens').value);

            let promptPayload = text;
            if (ragContext) {
                promptPayload = `ஆவணம்:\n${ragContext}\n\nகேள்வி: ${text}\nவிடை:`;
            }

            const startTime = performance.now();
            let tokenCount = 0;

            try {
                const params = new URLSearchParams({
                    prompt: promptPayload,
                    temperature: temp,
                    top_k: topk,
                    max_new_tokens: maxTokens
                });

                const eventSource = new EventSource('/stream?' + params.toString());

                eventSource.onmessage = function(e) {
                    if (e.data === '[DONE]') {
                        eventSource.close();
                        finishResponse();
                        return;
                    }
                    try {
                        const parsed = JSON.parse(e.data);
                        if (parsed.token) {
                            botDiv.innerText += parsed.token;
                            tokenCount++;
                            chat.scrollTop = chat.scrollHeight;
                        }
                    } catch (err) {
                        botDiv.innerText += e.data;
                    }
                };

                eventSource.onerror = function() {
                    eventSource.close();
                    finishResponse();
                };

                function finishResponse() {
                    document.getElementById('send-btn').disabled = false;
                    const elapsed = ((performance.now() - startTime) / 1000).toFixed(2);
                    const speed = (tokenCount / elapsed).toFixed(1);
                    document.getElementById('stats-' + botId).innerText = `${elapsed}s`;
                    document.getElementById('actions-' + botId).style.display = 'flex';
                    document.getElementById('speed-' + botId).innerText = `⚡ ${speed} tok/s (${tokenCount} tokens)`;
                    input.focus();
                }

            } catch (err) {
                botDiv.innerText = 'Error: ' + err.message;
                document.getElementById('send-btn').disabled = false;
            }
        }

        function copyText(id) {
            const txt = document.getElementById(id).innerText;
            navigator.clipboard.writeText(txt);
            alert('உரை நகலெடுக்கப்பட்டது (Copied to clipboard)!');
        }

        function escapeHtml(string) {
            return String(string).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
        }
    </script>
</body>
</html>
"""

class SimpleWebHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/" or parsed.path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))
            return

        if parsed.path == "/stream":
            query = urllib.parse.parse_qs(parsed.query)
            prompt = query.get("prompt", [""])[0]
            temp = float(query.get("temperature", [0.7])[0])
            top_k = int(query.get("top_k", [40])[0])
            max_new = int(query.get("max_new_tokens", [150])[0])

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()

            if ENGINE is not None and prompt:
                for token_text in ENGINE.stream_generate(prompt, max_new_tokens=max_new, temperature=temp, top_k=top_k):
                    data = json.dumps({"token": token_text}, ensure_ascii=False)
                    self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
                    self.wfile.flush()

            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        self.send_response(404)
        self.end_headers()

def run_server(port=8080):
    global ENGINE
    print("\n" + "=" * 65)
    print(f"🚀 KURAL-LLM 92M MODERN WEB STUDIO STARTING ON PORT {port}")
    print("=" * 65)

    ckpt_candidate = "checkpoints_v4_stage3/best.pt"
    if not Path(ckpt_candidate).exists():
        ckpt_candidate = "checkpoints_v4_stage2/best.pt"

    print(f"📦 Loading inference engine from: {ckpt_candidate}...")
    try:
        ENGINE = KuralInferenceEngine(checkpoint_path=ckpt_candidate)
        print("✅ Kural-LLM Engine loaded successfully!")
    except Exception as e:
        print(f"⚠️ Engine load notice: {e}")

    server_address = ("", port)
    httpd = HTTPServer(server_address, SimpleWebHandler)
    print(f"\n🌐 Open in your browser: http://localhost:{port}\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n🛑 Server stopped.")

if __name__ == "__main__":
    port = 8080
    if len(sys.argv) > 1 and sys.argv[1].isdigit():
        port = int(sys.argv[1])
    run_server(port)
