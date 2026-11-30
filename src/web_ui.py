"""
Kural-Chat 98M: Standalone Modern Browser Web UI
===============================================
Zero external web dependencies (uses standard python http.server).
Features:
- ChatGPT-style dark mode responsive UI
- Live Token Streaming via Server-Sent Events (SSE)
- Mode toggle (Factual vs Creative)
- Document QA (RAG) context drawer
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
    <title>Kural-Chat 98M | குறள்-Chat</title>
    <style>
        :root {
            --bg: #0f172a;
            --surface: #1e293b;
            --surface-hover: #334155;
            --primary: #f59e0b;
            --primary-glow: rgba(245, 158, 11, 0.25);
            --text: #f8fafc;
            --text-muted: #94a3b8;
            --border: #334155;
            --user-bubble: #2563eb;
            --bot-bubble: #1e293b;
        }
        * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
        body { background: var(--bg); color: var(--text); display: flex; flex-direction: column; height: 100vh; overflow: hidden; }
        
        /* Header */
        header { padding: 14px 24px; background: var(--surface); border-bottom: 1px solid var(--border); display: flex; align-items: center; justify-content: space-between; }
        .logo { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 1.15rem; color: var(--primary); }
        .logo span { background: var(--primary-glow); border: 1px solid var(--primary); padding: 2px 8px; border-radius: 12px; font-size: 0.75rem; color: var(--primary); }
        
        .controls { display: flex; align-items: center; gap: 12px; }
        .mode-btn { background: var(--surface-hover); color: var(--text-muted); border: 1px solid var(--border); padding: 6px 14px; border-radius: 20px; cursor: pointer; font-size: 0.82rem; font-weight: 600; transition: all 0.2s; }
        .mode-btn.active { background: var(--primary); color: #000; border-color: var(--primary); box-shadow: 0 0 10px var(--primary-glow); }
        .rag-toggle { background: transparent; color: var(--text-muted); border: 1px dashed var(--border); padding: 6px 12px; border-radius: 8px; cursor: pointer; font-size: 0.8rem; }
        .rag-toggle.open { border-color: var(--primary); color: var(--primary); }

        /* RAG Drawer */
        #rag-drawer { display: none; padding: 12px 24px; background: #131d31; border-bottom: 1px solid var(--border); }
        #rag-drawer.show { display: block; }
        #rag-drawer textarea { width: 100%; height: 75px; background: var(--surface); border: 1px solid var(--border); border-radius: 8px; color: var(--text); padding: 10px; font-size: 0.85rem; resize: vertical; outline: none; }
        #rag-drawer textarea:focus { border-color: var(--primary); }
        .rag-hint { font-size: 0.75rem; color: var(--text-muted); margin-bottom: 6px; }

        /* Chat Area */
        #chat-window { flex: 1; overflow-y: auto; padding: 24px; display: flex; flex-direction: column; gap: 16px; scroll-behavior: smooth; }
        .message { max-width: 80%; padding: 12px 18px; border-radius: 14px; line-height: 1.6; font-size: 0.95rem; word-break: break-word; }
        .user-msg { align-self: flex-end; background: var(--user-bubble); color: #fff; border-bottom-right-radius: 4px; }
        .bot-msg { align-self: flex-start; background: var(--bot-bubble); border: 1px solid var(--border); border-bottom-left-radius: 4px; }
        .bot-header { font-size: 0.75rem; font-weight: 700; color: var(--primary); margin-bottom: 4px; display: flex; align-items: center; justify-content: space-between; }
        .bot-stats { font-size: 0.7rem; color: var(--text-muted); font-weight: 400; }

        /* Input Area */
        footer { padding: 16px 24px; background: var(--surface); border-top: 1px solid var(--border); display: flex; gap: 12px; }
        #input-box { flex: 1; background: var(--bg); border: 1px solid var(--border); border-radius: 12px; padding: 12px 16px; color: var(--text); font-size: 0.95rem; outline: none; }
        #input-box:focus { border-color: var(--primary); box-shadow: 0 0 0 2px var(--primary-glow); }
        #send-btn { background: var(--primary); color: #000; border: none; border-radius: 12px; padding: 0 22px; font-weight: 700; font-size: 0.95rem; cursor: pointer; transition: opacity 0.2s; }
        #send-btn:disabled { opacity: 0.5; cursor: not-allowed; }
    </style>
</head>
<body>
    <header>
        <div class="logo">
            🤖 Kural-Chat <span>98M</span>
        </div>
        <div class="controls">
            <button class="mode-btn active" id="btn-factual" onclick="setMode('factual')">🎯 Factual</button>
            <button class="mode-btn" id="btn-creative" onclick="setMode('creative')">🎨 Creative</button>
            <button class="rag-toggle" id="btn-rag" onclick="toggleRag()">📄 Context / RAG</button>
        </div>
    </header>

    <div id="rag-drawer">
        <div class="rag-hint">பத்தி அல்லது கட்டுரையை இங்கே ஒட்டவும் (Reference Text):</div>
        <textarea id="rag-text" placeholder="எ.கா: தமிழ்நாடு தென்னிந்தியாவில் அமைந்துள்ள ஒரு மாநிலம்..."></textarea>
    </div>

    <div id="chat-window">
        <div class="message bot-msg">
            <div class="bot-header">குறள்-Chat</div>
            வணக்கம்! நான் குறள்-Chat (98M Tamil LLM). உங்களுடைய கேள்விகளைத் தமிழில் கேட்கலாம்!
        </div>
    </div>

    <footer>
        <input type="text" id="input-box" placeholder="உங்கள் கேள்வியை இங்கே தட்டச்சு செய்யவும்..." onkeydown="handleKey(event)" autofocus>
        <button id="send-btn" onclick="sendMessage()">அனுப்பு</button>
    </footer>

    <script>
        let currentMode = 'factual';

        function setMode(mode) {
            currentMode = mode;
            document.getElementById('btn-factual').classList.toggle('active', mode === 'factual');
            document.getElementById('btn-creative').classList.toggle('active', mode === 'creative');
        }

        function toggleRag() {
            const drawer = document.getElementById('rag-drawer');
            const btn = document.getElementById('btn-rag');
            drawer.classList.toggle('show');
            btn.classList.toggle('open');
        }

        function handleKey(e) {
            if (e.key === 'Enter') sendMessage();
        }

        async function sendMessage() {
            const input = document.getElementById('input-box');
            const text = input.value.trim();
            if (!text) return;

            const chatWin = document.getElementById('chat-window');
            const sendBtn = document.getElementById('send-btn');
            const context = document.getElementById('rag-text').value.trim();

            // Append user message
            const userDiv = document.createElement('div');
            userDiv.className = 'message user-msg';
            userDiv.innerText = text;
            chatWin.appendChild(userDiv);
            input.value = '';
            sendBtn.disabled = true;

            // Prepare bot message bubble
            const botDiv = document.createElement('div');
            botDiv.className = 'message bot-msg';
            botDiv.innerHTML = `<div class="bot-header">குறள்-Chat <span class="bot-stats" id="stats-span">யோசிக்கிறது...</span></div><div class="bot-body"></div>`;
            chatWin.appendChild(botDiv);
            chatWin.scrollTop = chatWin.scrollHeight;

            const bodyDiv = botDiv.querySelector('.bot-body');
            const statsSpan = botDiv.querySelector('#stats-span');

            try {
                const response = await fetch('/api/chat', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ instruction: text, context: context, mode: currentMode })
                });

                const reader = response.body.getReader();
                const decoder = new TextDecoder();
                let fullText = "";

                while (true) {
                    const { done, value } = await reader.read();
                    if (done) break;

                    const chunk = decoder.decode(value, { stream: true });
                    const lines = chunk.split('\\n');
                    for (const line of lines) {
                        if (line.startsWith('data: ')) {
                            const data = JSON.parse(line.substring(6));
                            if (data.token) {
                                fullText += data.token;
                                bodyDiv.innerText = fullText;
                                chatWin.scrollTop = chatWin.scrollHeight;
                            }
                            if (data.stats) {
                                statsSpan.innerText = `${data.stats.tokens_generated} tokens (${data.stats.tokens_per_sec.toFixed(1)} tok/s)`;
                            }
                        }
                    }
                }
            } catch (err) {
                bodyDiv.innerText = "⚠️ மன்னிக்கவும், பிழை ஏற்பட்டுள்ளது: " + err.message;
            } finally {
                sendBtn.disabled = false;
                input.focus();
            }
        }
    </script>
</body>
</html>
"""


class ChatRequestHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == "/api/chat":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length).decode("utf-8")
            data = json.loads(body)

            instruction = data.get("instruction", "")
            context = data.get("context", "")
            mode = data.get("mode", "factual")

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()

            for chunk, stats in ENGINE.stream_chat(instruction, context=context, mode=mode):
                payload = json.dumps({"token": chunk, "stats": stats}, ensure_ascii=False)
                msg = f"data: {payload}\n\n"
                self.wfile.write(msg.encode("utf-8"))
                self.wfile.flush()
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        # Silence routine request logging
        return


def run_server(port=8080):
    global ENGINE
    print("=" * 65)
    print("🌐 STARTING KURAL-CHAT WEB SERVER...")
    print("=" * 65)
    ENGINE = KuralInferenceEngine()

    server_address = ("127.0.0.1", port)
    httpd = HTTPServer(server_address, ChatRequestHandler)
    print(f"\n🚀 Web UI is live at: http://localhost:{port}")
    print("💡 Open this URL in your browser to chat!")
    print("   Press Ctrl+C in terminal to stop.")
    print("=" * 65)

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n👋 Server stopped gracefully.")


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    run_server(port)

