/**
 * GestureGlow — Frontend v3
 * Adds: engine badge (LSTM / GEO), LSTM buffer fill indicator,
 *        engine-status polling, accuracy comparison in history log.
 * Everything else is backwards-compatible with v2.
 */

const API_BASE_URL = 'http://localhost:5000/api';
const USE_DEMO_MODE = false;

const DETECTION_CONFIG = {
    MIN_CONFIDENCE:         0.75,
    DETECTION_COOLDOWN:     1500,
    STABLE_FRAMES_REQUIRED: 3,
    MAX_DETECTION_AGE:      3000,
    GESTURE_HOLD_TIME:      1000,
};

let stream             = null;
let animationId        = null;
let currentMode        = 'sign-to-text';
let translatedText     = '';
let detectionHistory   = [];
let currentGesture     = null;
let currentConfidence  = 0;
let currentEngine      = null;
let lastDetectionTime  = 0;
let gestureStabilityBuffer = [];
let gestureStartTime   = null;
let isProcessing       = false;
let lstmBufferFill     = 0;     // 0‒1 polled from /api/engine-status
let lstmEngineActive   = false;

// ─── Poll engine status every 2 s ──────────────────────────────────────────
async function pollEngineStatus() {
    try {
        const r    = await fetch(`${API_BASE_URL}/engine-status`);
        const data = await r.json();
        lstmEngineActive = data.lstm?.active || false;
        lstmBufferFill   = data.lstm?.buffer_fill || 0;
        updateEngineStatusUI(data);
    } catch { /* backend offline — ignore */ }
}
setInterval(pollEngineStatus, 2000);

function updateEngineStatusUI(data) {
    // Engine dots in sidebar footer
    const lstmDot = document.getElementById('lstmDot');
    const geoDot  = document.getElementById('geoDot');
    if (lstmDot) lstmDot.style.background = lstmEngineActive ? '#2bbfa4' : '#c0b8d8';
    if (geoDot)  geoDot.style.background  = '#2bbfa4';

    // Buffer fill bar
    const bar = document.getElementById('lstmBufferBar');
    if (bar) bar.style.width = `${lstmBufferFill * 100}%`;
}

// ─── SVG hand shapes (unchanged from v2) ───────────────────────────────────
const HAND_SHAPES = {
    'A': { fingers: [0,0,0,0], thumb: 'side' },
    'B': { fingers: [1,1,1,1], thumb: 'fold' },
    'C': { fingers: [0.5,0.5,0.5,0.5], thumb: 'curve' },
    'D': { fingers: [1,0,0,0], thumb: 'curve' },
    'E': { fingers: [0.3,0.3,0.3,0.3], thumb: 'fold' },
    'F': { fingers: [0,1,1,1], thumb: 'pinch' },
    'G': { fingers: [1,0,0,0], thumb: 'extend' },
    'H': { fingers: [1,1,0,0], thumb: 'fold' },
    'I': { fingers: [0,0,0,1], thumb: 'fold' },
    'J': { fingers: [0,0,0,1], thumb: 'fold' },
    'K': { fingers: [1,1,0,0], thumb: 'up' },
    'L': { fingers: [1,0,0,0], thumb: 'up' },
    'M': { fingers: [0,0,0,0], thumb: 'under' },
    'N': { fingers: [0,0,0,0], thumb: 'under2' },
    'O': { fingers: [0.4,0.4,0.4,0.4], thumb: 'pinch-all' },
    'P': { fingers: [1,0,0,0], thumb: 'extend' },
    'Q': { fingers: [1,0,0,0], thumb: 'extend-down' },
    'R': { fingers: [1,1,0,0], thumb: 'fold' },
    'S': { fingers: [0,0,0,0], thumb: 'over' },
    'T': { fingers: [0,0,0,0], thumb: 'between' },
    'U': { fingers: [1,1,0,0], thumb: 'fold' },
    'V': { fingers: [1,1,0,0], thumb: 'fold' },
    'W': { fingers: [1,1,1,0], thumb: 'fold' },
    'X': { fingers: [0.5,0,0,0], thumb: 'fold' },
    'Y': { fingers: [0,0,0,1], thumb: 'up' },
    'Z': { fingers: [1,0,0,0], thumb: 'fold' },
    'THANK YOU': { fingers: [1,1,1,1], thumb: 'up' },
    'PLEASE':    { fingers: [1,1,1,1], thumb: 'fold' },
    'YES':       { fingers: [0,0,0,0], thumb: 'fold' },
    'NO':        { fingers: [1,1,0,0], thumb: 'fold' },
    'SORRY':     { fingers: [0,0,0,0], thumb: 'over' },
    'HELP':      { fingers: [0,0,0,0], thumb: 'up' },
    'GOODBYE':   { fingers: [1,1,1,1], thumb: 'fold' },
    'LOVE':      { fingers: [0,0,0,0], thumb: 'fold' },
    'FAMILY':    { fingers: [1,0,0,0], thumb: 'fold' },
};

function renderHandSVG(sign, size = 60) {
    const shape  = HAND_SHAPES[sign] || { fingers: [0,0,0,0], thumb: 'fold' };
    const { fingers, thumb } = shape;
    const W = size, H = size;
    const cx = W / 2;
    const palmY = H * 0.62, palmW = W * 0.52, palmH = H * 0.30;
    const fingerDefs = [
        { x: -palmW * 0.36 }, { x: -palmW * 0.12 },
        { x:  palmW * 0.12 }, { x:  palmW * 0.36 },
    ];
    const fingerWidth = W * 0.096, fingerMaxLen = H * 0.38, fingerRadius = fingerWidth / 2;
    let parts = [];

    parts.push(`<rect x="${cx - palmW/2}" y="${palmY - palmH}" width="${palmW}" height="${palmH + H*0.08}" rx="${W*0.09}" fill="#2a2a2a" stroke="#444" stroke-width="0.8"/>`);

    fingers.forEach((ext, i) => {
        const fx    = cx + fingerDefs[i].x;
        const baseY = palmY - palmH + W * 0.04;
        const tipY  = baseY - fingerMaxLen * ext;
        const fH    = baseY - tipY + fingerWidth;
        if (ext < 0.1) {
            parts.push(`<rect x="${fx - fingerWidth/2}" y="${baseY - H*0.06}" width="${fingerWidth}" height="${H*0.07}" rx="${fingerRadius}" fill="#222" stroke="#555" stroke-width="0.7"/>`);
        } else {
            parts.push(`<rect x="${fx - fingerWidth/2}" y="${tipY}" width="${fingerWidth}" height="${fH}" rx="${fingerRadius}" fill="#2a2a2a" stroke="#555" stroke-width="0.7"/>`);
            parts.push(`<line x1="${fx - fingerWidth/2 + 1}" y1="${baseY - H*0.03}" x2="${fx + fingerWidth/2 - 1}" y2="${baseY - H*0.03}" stroke="#555" stroke-width="0.6"/>`);
            parts.push(`<ellipse cx="${fx}" cy="${tipY + fingerRadius}" rx="${fingerRadius * 0.7}" ry="${fingerRadius * 0.4}" fill="rgba(168,255,204,0.12)"/>`);
        }
    });

    const thumbX = cx - palmW/2 - W*0.02, thumbY = palmY - palmH * 0.5;
    let thumbSVG = '';
    if (thumb === 'up' || thumb === 'extend') {
        thumbSVG = `<rect x="${thumbX - W*0.055}" y="${thumbY - H*0.22}" width="${W*0.085}" height="${H*0.25}" rx="${W*0.042}" fill="#2a2a2a" stroke="#555" stroke-width="0.7"/>`;
    } else if (thumb === 'side') {
        thumbSVG = `<rect x="${thumbX - W*0.055}" y="${thumbY - H*0.04}" width="${W*0.17}" height="${W*0.085}" rx="${W*0.042}" fill="#2a2a2a" stroke="#555" stroke-width="0.7"/>`;
    } else if (thumb === 'pinch' || thumb === 'curve') {
        thumbSVG = `<ellipse cx="${thumbX}" cy="${thumbY}" rx="${W*0.07}" ry="${W*0.05}" fill="#2a2a2a" stroke="#a8ffcc" stroke-width="0.8"/>`;
    } else {
        thumbSVG = `<rect x="${thumbX - W*0.03}" y="${thumbY}" width="${W*0.12}" height="${W*0.075}" rx="${W*0.037}" fill="#222" stroke="#444" stroke-width="0.7"/>`;
    }
    parts.push(thumbSVG);
    parts.push(`<rect x="${cx - palmW*0.42}" y="${palmY + H*0.04}" width="${palmW*0.84}" height="${H*0.06}" rx="3" fill="#1e1e1e" stroke="#444" stroke-width="0.7"/>`);

    return `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">${parts.join('')}</svg>`;
}

// ─── INIT ───────────────────────────────────────────────────────────────────

document.addEventListener('DOMContentLoaded', () => {
    initializeReference();
    checkAPIConnection();
    pollEngineStatus();
    setInterval(clearStaleDetection, 1000);
});

async function checkAPIConnection() {
    if (USE_DEMO_MODE) { updateStatus('Demo mode', false); return; }
    try {
        const r = await fetch(`${API_BASE_URL}/health`);
        if (r.ok) {
            const data = await r.json();
            updateStatus('Connected', true);
            const engineInfo = data.lstm_engine ? 'Geometry + LSTM active' : 'Geometry engine active';
            showToast(`Backend connected — ${engineInfo}`, 'success');
        } else throw new Error();
    } catch {
        updateStatus('Offline', false);
        showToast('Backend unavailable', 'warning');
    }
}

function updateStatus(text, connected) {
    document.getElementById('statusText').textContent = text;
    const dot = document.querySelector('.status-dot');
    dot.className = 'status-dot' + (connected ? ' connected' : ' error');
}

// ─── MODE SWITCHING ─────────────────────────────────────────────────────────

function switchMode(mode) {
    currentMode = mode;
    document.querySelectorAll('.nav-item').forEach(el => el.classList.remove('active'));
    document.querySelectorAll('.mode-panel').forEach(el => el.classList.remove('active'));

    const map = {
        'sign-to-text': { nav: 'navSignToText', panel: 'signToTextMode', title: 'Sign Recognition', sub: 'Point your camera at your hands to begin' },
        'text-to-sign': { nav: 'navTextToSign', panel: 'textToSignMode', title: 'Text → ASL', sub: 'Enter text to see the ASL sign sequence' },
        'reference':    { nav: 'navReference',  panel: 'referenceMode',  title: 'Sign Reference', sub: 'ASL handshape diagrams' },
    };

    const cfg = map[mode];
    document.getElementById(cfg.nav).classList.add('active');
    document.getElementById(cfg.panel).classList.add('active');
    document.getElementById('pageTitle').textContent    = cfg.title;
    document.getElementById('pageSubtitle').textContent = cfg.sub;

    if (mode !== 'sign-to-text' && stream) stopCamera();
    if (mode !== 'sign-to-text') resetDetectionState();
}

function resetDetectionState() {
    currentGesture = null; currentConfidence = 0; currentEngine = null;
    gestureStabilityBuffer = []; gestureStartTime = null;
    isProcessing = false; lastDetectionTime = 0;
    document.getElementById('detectChip').style.display = 'none';
    document.getElementById('addBtn').style.display     = 'none';
    document.getElementById('detectedGesture').textContent  = '—';
    document.getElementById('confidenceScore').textContent  = 'Waiting for input';
    document.getElementById('confidenceMeter').style.display = 'none';
    document.getElementById('engineBadge').style.display    = 'none';
    updateMeter(0);
}

// ─── CAMERA ─────────────────────────────────────────────────────────────────

async function startCamera() {
    try {
        stream = await navigator.mediaDevices.getUserMedia({
            video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
        });
        const video = document.getElementById('videoElement');
        video.srcObject = stream;
        await new Promise(res => { video.onloadedmetadata = res; });

        document.getElementById('noCamera').style.display    = 'none';
        video.style.display = 'block';
        document.getElementById('startCameraBtn').style.display = 'none';
        document.getElementById('stopCameraBtn').style.display  = 'flex';
        document.getElementById('liveBadge').style.display      = 'flex';

        resetDetectionState();
        showToast('Camera active — hold gestures steady', 'success');
        setTimeout(() => processVideoFrame(), 500);
    } catch { showToast('Camera access denied', 'error'); }
}

function stopCamera() {
    if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
    if (animationId) { cancelAnimationFrame(animationId); animationId = null; }

    const video = document.getElementById('videoElement');
    video.srcObject = null;
    video.style.display = 'none';

    document.getElementById('noCamera').style.display       = 'flex';
    document.getElementById('startCameraBtn').style.display = 'flex';
    document.getElementById('stopCameraBtn').style.display  = 'none';
    document.getElementById('liveBadge').style.display      = 'none';

    resetDetectionState();
    showToast('Camera stopped', 'info');
}

// ─── VIDEO PROCESSING ────────────────────────────────────────────────────────

function processVideoFrame() {
    if (!stream) return;
    const video  = document.getElementById('videoElement');
    const canvas = document.getElementById('canvasElement');
    const ctx    = canvas.getContext('2d');
    canvas.width  = video.videoWidth;
    canvas.height = video.videoHeight;

    const draw = async () => {
        if (!stream) return;
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        const now = Date.now();
        if (now - lastDetectionTime >= DETECTION_CONFIG.DETECTION_COOLDOWN && !isProcessing) {
            isProcessing = true;
            await recognizeGestureFromAPI(canvas, ctx);
            isProcessing = false;
        } else {
            const rem = Math.ceil((DETECTION_CONFIG.DETECTION_COOLDOWN - (now - lastDetectionTime)) / 1000);
            drawGuide(ctx, canvas, rem > 0 ? `Ready in ${rem}s` : 'Scanning…');
        }
        animationId = requestAnimationFrame(draw);
    };
    draw();
}

function drawGuide(ctx, canvas, msg) {
    ctx.strokeStyle = 'rgba(168,255,204,0.25)';
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    const m = 30;
    ctx.strokeRect(m, m, canvas.width - m * 2, canvas.height - m * 2);
    ctx.setLineDash([]);
    ctx.fillStyle = 'rgba(0,0,0,0.55)';
    ctx.fillRect(0, canvas.height - 36, canvas.width, 36);
    ctx.fillStyle = 'rgba(168,255,204,0.6)';
    ctx.font = '11px "Space Mono", monospace';
    ctx.textAlign = 'center';
    ctx.fillText(msg, canvas.width / 2, canvas.height - 14);

    // LSTM buffer mini bar bottom-right
    if (lstmEngineActive) {
        const bw = 60, bh = 4, bx = canvas.width - bw - 10, by = canvas.height - 10;
        ctx.fillStyle = 'rgba(255,255,255,0.15)';
        ctx.fillRect(bx, by - bh, bw, bh);
        ctx.fillStyle = 'rgba(43,191,164,0.8)';
        ctx.fillRect(bx, by - bh, bw * lstmBufferFill, bh);
    }
}

// ─── API CALL ────────────────────────────────────────────────────────────────

async function recognizeGestureFromAPI(canvas, ctx) {
    try {
        const imageData = canvas.toDataURL('image/jpeg', 0.7);
        const response  = await fetch(`${API_BASE_URL}/recognize`, {
            method:  'POST',
            headers: { 'Content-Type': 'application/json' },
            body:    JSON.stringify({ image: imageData }),
            signal:  AbortSignal.timeout(5000),
        });
        if (!response.ok) throw new Error('API error');
        const data = await response.json();

        if (data.success && data.confidence >= DETECTION_CONFIG.MIN_CONFIDENCE) {
            handleGestureDetection(data.gesture, data.confidence, data.engine_used, canvas, ctx);
        } else {
            gestureStabilityBuffer = [];
            drawGuide(ctx, canvas, 'Show hand clearly…');
        }
    } catch {
        gestureStabilityBuffer = [];
        drawGuide(ctx, canvas, 'Check backend connection');
    }
}

// ─── DETECTION HANDLING ──────────────────────────────────────────────────────

function handleGestureDetection(gesture, confidence, engine, canvas, ctx) {
    gestureStabilityBuffer.push({ gesture, confidence, engine, time: Date.now() });
    const now = Date.now();
    gestureStabilityBuffer = gestureStabilityBuffer.filter(d => now - d.time < 2000);

    if (gestureStabilityBuffer.length >= DETECTION_CONFIG.STABLE_FRAMES_REQUIRED) {
        const recent  = gestureStabilityBuffer.slice(-DETECTION_CONFIG.STABLE_FRAMES_REQUIRED);
        const allSame = recent.every(d => d.gesture === gesture);

        if (allSame) {
            const avgConf = recent.reduce((s, d) => s + d.confidence, 0) / recent.length;
            if (!gestureStartTime) gestureStartTime = now;
            const held     = now - gestureStartTime;
            const progress = Math.min(held / DETECTION_CONFIG.GESTURE_HOLD_TIME, 1);

            document.getElementById('detectedGesture').textContent  = gesture;
            document.getElementById('confidenceScore').textContent  = `${(avgConf * 100).toFixed(0)}% confidence`;
            document.getElementById('confidenceMeter').style.display = 'flex';
            updateMeter(avgConf * 100);
            showEngineBadge(engine);
            drawProgressOnCanvas(ctx, canvas, gesture, avgConf, progress, engine);

            if (held >= DETECTION_CONFIG.GESTURE_HOLD_TIME) {
                confirmGestureDetection(gesture, avgConf, engine);
                gestureStabilityBuffer = [];
                gestureStartTime = null;
            }
        } else {
            gestureStartTime = null;
            drawGuide(ctx, canvas, 'Hold gesture steady…');
        }
    } else {
        drawGuide(ctx, canvas, `Stabilizing… (${gestureStabilityBuffer.length}/${DETECTION_CONFIG.STABLE_FRAMES_REQUIRED})`);
    }
}

function showEngineBadge(engine) {
    const badge = document.getElementById('engineBadge');
    if (!badge) return;
    badge.style.display = 'inline-flex';
    badge.textContent   = engine === 'lstm' ? '🧠 LSTM' : '📐 GEO';
    badge.style.background = engine === 'lstm'
        ? 'rgba(43,191,164,0.15)' : 'rgba(124,92,191,0.15)';
    badge.style.color = engine === 'lstm' ? '#0f6e56' : '#3c3489';
}

function drawProgressOnCanvas(ctx, canvas, gesture, confidence, progress, engine) {
    const color = engine === 'lstm' ? 'rgba(43,191,164,0.6)' : 'rgba(168,255,204,0.5)';
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([]);
    const m = 20;
    ctx.strokeRect(m, m, canvas.width - m * 2, canvas.height - m * 2);

    // Engine label top-right
    ctx.fillStyle = 'rgba(0,0,0,0.5)';
    ctx.fillRect(canvas.width - 80, 14, 66, 22);
    ctx.fillStyle = engine === 'lstm' ? 'rgba(43,191,164,0.9)' : 'rgba(168,255,204,0.7)';
    ctx.font = '10px "Space Mono", monospace';
    ctx.textAlign = 'right';
    ctx.fillText(engine === 'lstm' ? 'LSTM' : 'GEOMETRY', canvas.width - 16, 29);

    // Progress bar
    const bx = 40, by = canvas.height - 28, bw = canvas.width - 80, bh = 6;
    ctx.fillStyle = 'rgba(0,0,0,0.6)';
    ctx.fillRect(bx, by, bw, bh);
    ctx.fillStyle = color;
    ctx.fillRect(bx, by, bw * progress, bh);
    ctx.fillStyle = 'rgba(168,255,204,0.5)';
    ctx.font = '10px "Space Mono", monospace';
    ctx.textAlign = 'center';
    ctx.fillText('Hold to confirm…', canvas.width / 2, canvas.height - 36);
}

function updateMeter(percent) {
    document.getElementById('meterFill').style.width   = `${percent}%`;
    document.getElementById('meterVal').textContent    = `${Math.round(percent)}%`;
}

function confirmGestureDetection(gesture, confidence, engine) {
    currentGesture   = gesture;
    currentConfidence = confidence;
    currentEngine    = engine;
    lastDetectionTime = Date.now();

    document.getElementById('chipSign').textContent = gesture;
    document.getElementById('chipConf').textContent = `${(confidence * 100).toFixed(0)}%`;
    document.getElementById('detectChip').style.display = 'flex';
    document.getElementById('addBtn').style.display     = 'flex';

    const engineLabel = engine === 'lstm' ? '🧠 LSTM' : '📐 Geometry';
    showToast(`${gesture} detected via ${engineLabel}`, 'success');

    setTimeout(() => { if (currentGesture === gesture) addToTranslation(); }, 400);
}

function clearStaleDetection() {
    if (currentGesture && Date.now() - lastDetectionTime > DETECTION_CONFIG.MAX_DETECTION_AGE) {
        document.getElementById('detectChip').style.display = 'none';
        document.getElementById('addBtn').style.display     = 'none';
        document.getElementById('engineBadge').style.display = 'none';
        currentGesture = null; currentConfidence = 0; currentEngine = null;
    }
}

// ─── TRANSLATION ─────────────────────────────────────────────────────────────

function addToTranslation() {
    if (!currentGesture) return;
    translatedText = translatedText ? `${translatedText} ${currentGesture}` : currentGesture;

    const output = document.getElementById('translationOutput');
    output.innerHTML = `<p>${translatedText}</p>`;

    detectionHistory.push({
        gesture:    currentGesture,
        confidence: currentConfidence,
        engine:     currentEngine,
        timestamp:  new Date().toLocaleTimeString(),
    });
    updateHistoryUI();

    document.getElementById('speakBtn').disabled    = false;
    document.getElementById('downloadBtn').disabled = false;

    currentGesture = null; currentConfidence = 0; currentEngine = null;
    document.getElementById('detectChip').style.display  = 'none';
    document.getElementById('addBtn').style.display      = 'none';
    document.getElementById('engineBadge').style.display = 'none';
}

function updateHistoryUI() {
    const container = document.getElementById('historyContainer');
    const list      = document.getElementById('historyList');
    if (!detectionHistory.length) { container.style.display = 'none'; return; }
    container.style.display = 'block';

    list.innerHTML = detectionHistory.slice(-8).reverse().map(item => `
        <div class="history-item">
            <strong>${item.gesture}</strong>
            <span class="conf">${(item.confidence * 100).toFixed(0)}%</span>
            <span class="engine-tag ${item.engine}">${item.engine === 'lstm' ? '🧠' : '📐'} ${item.engine || 'geo'}</span>
            <span class="time">${item.timestamp}</span>
        </div>
    `).join('');
}

// ─── TEXT TO SIGN ────────────────────────────────────────────────────────────

async function convertTextToSign() {
    const input = document.getElementById('textInput').value.trim();
    if (!input) { showToast('Enter some text first', 'warning'); return; }

    const words  = input.toUpperCase().split(' ');
    let tilesHTML = '';

    words.forEach(word => {
        if (HAND_SHAPES[word]) {
            tilesHTML += makeTile(word, renderHandSVG(word, 52));
        } else {
            word.split('').filter(c => /[A-Z]/.test(c)).forEach(letter => {
                tilesHTML += makeTile(letter, renderHandSVG(letter, 52));
            });
        }
        tilesHTML += `<div class="sign-tile"><div style="width:20px;height:52px;display:flex;align-items:center;justify-content:center;">
            <svg width="6" height="6"><circle cx="3" cy="3" r="2.5" fill="#444"/></svg>
        </div><span class="sign-tile-label"></span></div>`;
    });

    document.getElementById('signSequence').innerHTML   = tilesHTML;
    document.getElementById('signAnimation').style.display = 'block';
    showToast('Converted to ASL sequence', 'success');
}

function makeTile(label, svgHTML) {
    return `<div class="sign-tile">
        <div class="sign-tile-hand">${svgHTML}</div>
        <span class="sign-tile-label">${label}</span>
    </div>`;
}

// ─── REFERENCE GRID ──────────────────────────────────────────────────────────

function initializeReference() {
    const grid  = document.getElementById('signGrid');
    const signs = Object.keys(HAND_SHAPES);
    grid.innerHTML = signs.map(sign => `
        <div class="sign-card" onclick="showToast('${sign}', 'info')">
            ${renderHandSVG(sign, 60)}
            <span class="sign-card-label">${sign}</span>
        </div>
    `).join('');
}

// ─── UTILITIES ───────────────────────────────────────────────────────────────

function speakText() {
    if (!translatedText) return;
    if ('speechSynthesis' in window) {
        window.speechSynthesis.cancel();
        const utt = new SpeechSynthesisUtterance(translatedText);
        utt.rate  = 0.9;
        window.speechSynthesis.speak(utt);
        showToast('Speaking…', 'info');
    } else { showToast('Speech not supported', 'error'); }
}

function downloadTranscript() {
    const content = `GestureGlow — Translation Session\n${new Date().toLocaleString()}\n\nTRANSCRIPT:\n${translatedText}\n\nDETECTION LOG:\n${
        detectionHistory.map(h => `[${h.timestamp}] ${h.gesture} — ${(h.confidence * 100).toFixed(0)}%  [${h.engine}]`).join('\n')
    }`;
    const blob = new Blob([content], { type: 'text/plain' });
    const url  = URL.createObjectURL(blob);
    const a    = document.createElement('a');
    a.href = url; a.download = `gesture-glow-${Date.now()}.txt`; a.click();
    URL.revokeObjectURL(url);
    showToast('Transcript exported', 'success');
}

function clearTranslation() {
    translatedText = ''; detectionHistory = [];
    resetDetectionState();
    document.getElementById('translationOutput').innerHTML = '<p class="placeholder-text">Signs will appear here…</p>';
    document.getElementById('historyContainer').style.display = 'none';
    document.getElementById('speakBtn').disabled    = true;
    document.getElementById('downloadBtn').disabled = true;
    document.getElementById('textInput').value      = '';
    document.getElementById('signAnimation').style.display = 'none';
    showToast('Cleared', 'info');
}

let toastTimer;
function showToast(msg, type = 'info') {
    const el = document.getElementById('toast');
    el.textContent = msg;
    el.className   = `toast ${type} show`;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove('show'), 3200);
}

window.addEventListener('beforeunload', () => {
    if (stream) stopCamera();
    if (window.speechSynthesis) window.speechSynthesis.cancel();
});