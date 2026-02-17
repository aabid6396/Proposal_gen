let sessionId = null;
let currentStage = 'research';
let isLoading = false;

const chatMessages = document.getElementById('chatMessages');
const messageInput = document.getElementById('messageInput');
const sendBtn = document.getElementById('sendBtn');
const pdfViewer = document.getElementById('pdfViewer');
const pdfPlaceholder = document.getElementById('pdfPlaceholder');
const downloadBtn = document.getElementById('downloadBtn');
const newChatBtn = document.getElementById('newChatBtn');

// Auto-grow textarea
messageInput.addEventListener('input', function () {
    this.style.height = 'auto';
    this.style.height = Math.min(this.scrollHeight, 100) + 'px';
});

// Enter to send
messageInput.addEventListener('keydown', function (e) {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
    }
});

// New chat
newChatBtn.addEventListener('click', async () => {
    if (sessionId) {
        try {
            await fetch('/api/reset', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ session_id: sessionId }),
            });
        } catch (_) {}
    }
    sessionId = null;
    currentStage = 'research';
    chatMessages.innerHTML = '';
    pdfViewer.style.display = 'none';
    pdfViewer.src = '';
    pdfPlaceholder.style.display = 'flex';
    downloadBtn.style.display = 'none';
});

// Send message
async function sendMessage() {
    const text = messageInput.value.trim();
    if (!text || isLoading) return;

    appendMsg('user', text);
    messageInput.value = '';
    messageInput.style.height = 'auto';

    isLoading = true;
    sendBtn.disabled = true;
    showTyping();

    try {
        const res = await fetch('/api/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message: text, session_id: sessionId }),
        });

        hideTyping();

        if (!res.ok) {
            const err = await res.json();
            throw new Error(err.detail || 'Server error');
        }

        const data = await res.json();
        sessionId = data.session_id;
        currentStage = data.stage;

        appendMsg('assistant', data.response);

        if (data.pdf_url) {
            pdfViewer.src = data.pdf_url + '?t=' + Date.now();
            pdfViewer.style.display = 'block';
            pdfPlaceholder.style.display = 'none';
            downloadBtn.style.display = 'inline-block';
        }
    } catch (err) {
        hideTyping();
        appendMsg('assistant', 'Error: ' + err.message);
    } finally {
        isLoading = false;
        sendBtn.disabled = false;
    }
}

function appendMsg(role, content) {
    const div = document.createElement('div');
    div.className = 'msg ' + role;

    const label = document.createElement('div');
    label.className = 'msg-label';
    label.textContent = role === 'user' ? 'You' : 'Assistant';

    const bubble = document.createElement('div');
    bubble.className = 'msg-text';
    bubble.textContent = content;

    div.appendChild(label);
    div.appendChild(bubble);
    chatMessages.appendChild(div);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function showTyping() {
    const div = document.createElement('div');
    div.className = 'msg assistant';
    div.id = 'typingIndicator';

    const label = document.createElement('div');
    label.className = 'msg-label';
    label.textContent = 'Assistant';

    const bubble = document.createElement('div');
    bubble.className = 'msg-text';
    bubble.innerHTML = '<div class="typing-dots"><span></span><span></span><span></span></div>';

    div.appendChild(label);
    div.appendChild(bubble);
    chatMessages.appendChild(div);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function hideTyping() {
    const el = document.getElementById('typingIndicator');
    if (el) el.remove();
}

function downloadPDF() {
    if (sessionId) {
        window.open('/api/pdf/download/' + sessionId, '_blank');
    }
}
