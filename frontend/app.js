/**
 * AgriVision 2.0 — Production Frontend Application
 * ====================================================
 * Multi-page farmer-centric dashboard with:
 *  - Sidebar navigation (8 pages)
 *  - Disease scanner with drag-drop, GPS, AI inference + LLM explanation (OpenRouter or local Ollama)
 *  - AI Chat assistant with voice input/output (Web Speech API)
 *  - Leaflet soil map with SoilGrids 2.0 integration
 *  - Disease library (38 classes, search/filter, detail modal)
 *  - Scan history (localStorage)
 *  - Settings (API URL, confidence, language, auto-speak, clear data)
 *  - About page (farmer-friendly)
 */

// ============================================
// GLOBAL STATE
// ============================================

// The page is normally served by the AgriVision server itself, so talk to the
// same origin. This is what makes it work from a phone at http://<laptop-ip>:8000
// ("localhost" on a phone is the phone, not the laptop).
function defaultApiBase() {
    return /^https?:$/.test(location.protocol) ? location.origin : 'http://localhost:8000';
}

function savedApiBase() {
    const saved = localStorage.getItem('agrivision_api_url');
    if (!saved) return null;
    // A saved localhost URL is useless when the page was opened from another device.
    const savedIsLocal = /\/\/(localhost|127\.0\.0\.1)(:|\/|$)/.test(saved);
    const pageIsLocal = ['localhost', '127.0.0.1'].includes(location.hostname);
    return savedIsLocal && !pageIsLocal ? null : saved;
}

const DEFAULT_CONFIDENCE = 50;

const APP = {
    apiBase: savedApiBase() || defaultApiBase(),
    apiPath: '/api/v1',
    // 50%: in testing, real leaves scored 72-99% while non-plant photos produced false
    // diagnoses at 27-45%. Adjustable in Settings -> Detection Sensitivity.
    confidence: parseInt(localStorage.getItem('agrivision_confidence') || String(DEFAULT_CONFIDENCE), 10),
    aiHelper: null,            // 'openrouter' | 'ollama' | 'not_configured' (from /health)
    language: localStorage.getItem('agrivision_language') || 'en',
    autoSpeak: localStorage.getItem('agrivision_autospeak') === 'true',
    userLocation: null,
    selectedFile: null,
    soilMap: null,
    soilMarker: null,
    diseaseClasses: [],
    scanHistory: JSON.parse(localStorage.getItem('agrivision_history') || '[]'),
    chatHistory: [],           // In-memory chat history for current session
    isRecording: false,        // Voice input state
    recognition: null,         // SpeechRecognition instance
    lastDetectionData: null,   // Store last scan result for enhanced diagnosis
};

function apiUrl(path) {
    return `${APP.apiBase}${APP.apiPath}${path}`;
}

// Language → BCP-47 voice tag mapping
const LANG_VOICE_MAP = {
    en: 'en-US', ur: 'ur-PK', hi: 'hi-IN', pt: 'pt-BR',
    es: 'es-ES', ar: 'ar-SA', fr: 'fr-FR', zh: 'zh-CN',
};

// ============================================
// INITIALIZATION
// ============================================
document.addEventListener('DOMContentLoaded', () => {
    initNavigation();
    initScanner();
    initAssistant();
    initSoilMap();
    initDiseaseLibrary();
    initHistory();
    initSettings();
    initAbout();
    checkAPIStatus();
    requestGPSLocation();
    updateScanCountStat();
});

// ============================================
// PAGE NAVIGATION
// ============================================
function initNavigation() {
    const sidebar = document.getElementById('sidebar');
    const menuToggle = document.getElementById('menuToggle');
    const overlay = document.getElementById('sidebarOverlay');
    const navItems = document.querySelectorAll('.nav-item[data-page]');

    navItems.forEach(item => {
        item.addEventListener('click', (e) => {
            e.preventDefault();
            navigateTo(item.dataset.page);
        });
    });

    // Hero buttons
    const heroScanBtn = document.getElementById('heroScanBtn');
    const heroSoilBtn = document.getElementById('heroSoilBtn');
    const heroAskBtn = document.getElementById('heroAskBtn');
    if (heroScanBtn) heroScanBtn.addEventListener('click', () => navigateTo('scanner'));
    if (heroSoilBtn) heroSoilBtn.addEventListener('click', () => navigateTo('soil'));
    if (heroAskBtn) heroAskBtn.addEventListener('click', () => navigateTo('assistant'));

    // Mobile hamburger
    if (menuToggle) {
        menuToggle.addEventListener('click', () => {
            sidebar.classList.toggle('open');
            overlay.classList.toggle('hidden');
        });
    }
    if (overlay) {
        overlay.addEventListener('click', () => {
            sidebar.classList.remove('open');
            overlay.classList.add('hidden');
        });
    }
}

function navigateTo(pageId) {
    document.querySelectorAll('.nav-item[data-page]').forEach(item => {
        item.classList.toggle('active', item.dataset.page === pageId);
    });
    document.querySelectorAll('.page').forEach(page => {
        page.classList.toggle('active', page.id === `page-${pageId}`);
    });

    // Close mobile sidebar
    document.getElementById('sidebar')?.classList.remove('open');
    document.getElementById('sidebarOverlay')?.classList.add('hidden');

    // Fix Leaflet rendering
    if (pageId === 'soil' && APP.soilMap) {
        setTimeout(() => APP.soilMap.invalidateSize(), 150);
    }

    // Focus chat input when navigating to assistant
    if (pageId === 'assistant') {
        setTimeout(() => document.getElementById('chatInput')?.focus(), 200);
    }

    window.scrollTo({ top: 0 });
}

// ============================================
// API STATUS CHECK
// ============================================
async function checkAPIStatus() {
    const statusDot = document.getElementById('statusDot');
    const statusDotMobile = document.getElementById('statusDotMobile');
    const statusText = document.getElementById('statusText');

    try {
        const res = await fetch(apiUrl('/health'), { signal: AbortSignal.timeout(5000) });
        if (res.ok) {
            [statusDot, statusDotMobile].forEach(d => {
                if (d) { d.classList.remove('offline'); d.classList.add('online'); }
            });
            if (statusText) statusText.textContent = 'API Online';
            const health = await res.json().catch(() => ({}));
            APP.aiHelper = health.services?.ai_helper ?? null;
        } else {
            throw new Error('Not OK');
        }
    } catch {
        [statusDot, statusDotMobile].forEach(d => {
            if (d) { d.classList.remove('online'); d.classList.add('offline'); }
        });
        if (statusText) statusText.textContent = 'API Offline';
    }

    setTimeout(checkAPIStatus, 30000);
}

// ============================================
// GPS LOCATION
// ============================================
function requestGPSLocation() {
    const gpsInfo = document.getElementById('gpsInfo');
    if (!('geolocation' in navigator)) {
        if (gpsInfo) gpsInfo.textContent = '📍 Geolocation not supported';
        return;
    }
    navigator.geolocation.getCurrentPosition(
        (pos) => {
            APP.userLocation = { lat: pos.coords.latitude, lon: pos.coords.longitude };
            if (gpsInfo) gpsInfo.textContent = `📍 ${APP.userLocation.lat.toFixed(4)}, ${APP.userLocation.lon.toFixed(4)}`;
        },
        () => {
            if (gpsInfo) gpsInfo.textContent = '📍 Location unavailable';
        }
    );
}

// ============================================
// SCANNER MODULE
// ============================================
function initScanner() {
    const uploadZone = document.getElementById('uploadZone');
    const imageInput = document.getElementById('imageInput');
    const selectBtn = document.getElementById('selectImageBtn');
    const cameraBtn = document.getElementById('cameraBtn');
    const analyzeBtn = document.getElementById('analyzeBtn');
    const previewImg = document.getElementById('previewImage');
    const placeholder = document.getElementById('uploadPlaceholder');
    const clearBtn = document.getElementById('clearResultsBtn');
    const speakResultsBtn = document.getElementById('speakResultsBtn');
    const speakExplanationBtn = document.getElementById('speakExplanationBtn');

    const cameraInput = document.getElementById('cameraInput');

    if (selectBtn) selectBtn.addEventListener('click', () => imageInput?.click());
    if (cameraBtn) cameraBtn.addEventListener('click', () => (cameraInput || imageInput)?.click());
    if (uploadZone) {
        uploadZone.addEventListener('click', (e) => {
            if (e.target.closest('button')) return;
            imageInput?.click();
        });
    }

    [imageInput, cameraInput].forEach(input => {
        if (!input) return;
        input.addEventListener('change', (e) => {
            const file = e.target.files[0];
            if (file) handleFileSelect(file, previewImg, placeholder, analyzeBtn);
            input.value = '';  // allow picking the same photo again
        });
    });

    // Drag & drop
    if (uploadZone) {
        uploadZone.addEventListener('dragover', (e) => { e.preventDefault(); uploadZone.classList.add('dragover'); });
        uploadZone.addEventListener('dragleave', () => uploadZone.classList.remove('dragover'));
        uploadZone.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadZone.classList.remove('dragover');
            const file = e.dataTransfer.files[0];
            if (file && file.type.startsWith('image/')) {
                handleFileSelect(file, previewImg, placeholder, analyzeBtn);
            }
        });
    }

    if (analyzeBtn) {
        analyzeBtn.addEventListener('click', async () => {
            if (!APP.selectedFile) return;
            await analyzePlant(APP.selectedFile);
        });
    }

    if (clearBtn) {
        clearBtn.addEventListener('click', () => {
            clearScannerResults();
            clearBtn.style.display = 'none';
            if (speakResultsBtn) speakResultsBtn.style.display = 'none';
        });
    }

    // Speak results button
    if (speakResultsBtn) {
        speakResultsBtn.addEventListener('click', () => {
            const area = document.getElementById('resultsArea');
            if (area) speakText(area.innerText);
        });
    }

    // Speak explanation button
    if (speakExplanationBtn) {
        speakExplanationBtn.addEventListener('click', () => {
            const text = document.getElementById('aiExplanationText');
            if (text) speakText(text.innerText);
        });
    }
}

function handleFileSelect(file, previewImg, placeholder, analyzeBtn) {
    APP.selectedFile = file;
    if (previewImg) {
        // Object URL instead of a base64 data URL: a 10 MB phone photo would
        // otherwise become a ~13 MB string held in memory.
        if (previewImg.dataset.objectUrl) URL.revokeObjectURL(previewImg.dataset.objectUrl);
        const url = URL.createObjectURL(file);
        previewImg.dataset.objectUrl = url;
        previewImg.src = url;
        previewImg.classList.remove('hidden');
    }
    if (placeholder) placeholder.classList.add('hidden');
    if (analyzeBtn) analyzeBtn.disabled = false;
}

// Phone photos are typically 3–12 MB (and can exceed the 10 MB server limit),
// but the model only looks at 640 px. Shrink to at most 1280 px before upload:
// much faster on mobile data/Wi-Fi with no loss in accuracy. Drawing through an
// <img> also applies the photo's EXIF rotation.
const UPLOAD_MAX_DIM = 1280;

async function prepareImageForUpload(file) {
    try {
        const url = URL.createObjectURL(file);
        const img = await new Promise((resolve, reject) => {
            const el = new Image();
            el.onload = () => resolve(el);
            el.onerror = reject;
            el.src = url;
        }).finally(() => URL.revokeObjectURL(url));

        const longest = Math.max(img.naturalWidth, img.naturalHeight);
        if (longest <= UPLOAD_MAX_DIM && file.size <= 1.5 * 1024 * 1024) return file;

        const scale = Math.min(1, UPLOAD_MAX_DIM / longest);
        const canvas = document.createElement('canvas');
        canvas.width = Math.round(img.naturalWidth * scale);
        canvas.height = Math.round(img.naturalHeight * scale);
        const ctx = canvas.getContext('2d');
        // Default smoothing aliases badly at 3×+ reductions and costs the model accuracy.
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = 'high';
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
        const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.9));
        if (!blob) return file;
        const name = (file.name || 'photo').replace(/\.[^.]+$/, '') + '.jpg';
        return new File([blob], name, { type: 'image/jpeg' });
    } catch {
        // Browser can't decode it (e.g. HEIC on desktop Chrome): send as-is and
        // let the server decide.
        return file;
    }
}

function clearScannerResults() {
    const area = document.getElementById('resultsArea');
    if (area) {
        area.innerHTML = `
            <div class="empty-state">
                <div class="empty-icon"><i class="fas fa-stethoscope"></i></div>
                <h3>No scan yet</h3>
                <p>Take a photo and tap <strong>Check My Plant</strong>.</p>
            </div>
        `;
    }
    // Hide AI explanation
    const aiBox = document.getElementById('aiExplanation');
    if (aiBox) aiBox.classList.add('hidden');
    APP.lastDetectionData = null;
}

async function analyzePlant(originalFile) {
    showLoading('🔬 Checking your plant...');
    const file = await prepareImageForUpload(originalFile);
    const formData = new FormData();
    formData.append('image', file);

    const conf = APP.confidence / 100;
    let url = apiUrl(`/detect-and-recommend?confidence=${conf}`);
    const useGPS = document.getElementById('useGPS')?.checked;
    if (useGPS && APP.userLocation) {
        url += `&latitude=${APP.userLocation.lat}&longitude=${APP.userLocation.lon}`;
    }

    try {
        const res = await fetch(url, { method: 'POST', body: formData });

        if (res.status >= 400 && res.status < 500) {
            // Bad photo / too many requests: retrying won't help, show the server's reason.
            const body = await res.json().catch(() => ({}));
            throw new Error(body.detail || body.error || `API Error: ${res.status}`);
        }

        if (!res.ok) {
            // Fallback to simple detection
            const formData2 = new FormData();
            formData2.append('image', file);
            const detectRes = await fetch(apiUrl(`/detect?confidence=${conf}`), {
                method: 'POST', body: formData2,
            });
            if (detectRes.ok) {
                const data = await detectRes.json();
                APP.lastDetectionData = data;
                renderDetectionResults(data);
                saveToHistory(data, file);
            } else {
                throw new Error(`API Error: ${res.status}`);
            }
        } else {
            const data = await res.json();
            APP.lastDetectionData = data;
            renderBatchResults(data);
            saveToHistory(data, file);
        }

        const clearBtn = document.getElementById('clearResultsBtn');
        const speakBtn = document.getElementById('speakResultsBtn');
        if (clearBtn) clearBtn.style.display = '';
        if (speakBtn) speakBtn.style.display = '';
        scrollToResultsOnPhone();

        // Auto-speak results if enabled
        if (APP.autoSpeak) {
            setTimeout(() => {
                const area = document.getElementById('resultsArea');
                if (area) speakText(area.innerText);
            }, 500);
        }

        // Fetch enhanced AI explanation in background
        fetchEnhancedDiagnosis();

    } catch (err) {
        renderError(err.message);
        scrollToResultsOnPhone();
    } finally {
        hideLoading();
    }
}

// On phones the results card sits below the photo; bring it into view.
function scrollToResultsOnPhone() {
    if (window.innerWidth > 900) return;
    document.querySelector('.scanner-results-card')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// ============================================
// ENHANCED DIAGNOSIS (LLM: OpenRouter or local Ollama)
// ============================================
async function fetchEnhancedDiagnosis() {
    if (!APP.lastDetectionData) return;

    const aiBox = document.getElementById('aiExplanation');
    const aiText = document.getElementById('aiExplanationText');
    if (!aiBox || !aiText) return;

    // Nothing recognised: there is nothing to explain (and it must not say "healthy").
    // No AI backend on the server: don't show a box that can only say "unavailable".
    if (totalDetections(APP.lastDetectionData) === 0 || APP.aiHelper === 'not_configured') {
        aiBox.classList.add('hidden');
        return;
    }

    // Show box with loading state
    aiBox.classList.remove('hidden');
    aiText.innerHTML = '<div class="typing-dots"><span></span><span></span><span></span></div>';

    // Build detections array from the result data
    let detections = [];
    const data = APP.lastDetectionData;

    if (data.recommendations && data.recommendations.length > 0) {
        detections = data.recommendations.map(r => ({
            crop: r.crop,
            disease: r.disease,
            confidence: r.confidence,
            urgency: r.urgency,
            immediate_action: r.immediate_action,
            prevention: r.prevention,
            fertilizer: r.fertilizer,
            soil_specific_advice: r.soil_specific_advice || null,
        }));
    } else if (data.detections && data.detections.length > 0) {
        detections = data.detections.map(d => ({
            crop: d.crop,
            condition: d.condition,
            confidence: d.confidence,
            is_healthy: d.is_healthy,
        }));
    }

    if (detections.length === 0) {
        aiText.textContent = '✅ Your plant looks healthy! Keep up the great work, farmer! 🌱';
        return;
    }

    try {
        const res = await fetch(apiUrl('/enhanced-diagnosis'), {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                detections: detections,
                soil_data: null,
                language: APP.language,
            }),
        });

        if (res.ok) {
            const result = await res.json();
            if (result.explanation) {
                // LLMs answer in Markdown; formatChatText escapes HTML first, then formats.
                aiText.innerHTML = formatChatText(result.explanation);
                // Auto-speak explanation if enabled
                if (APP.autoSpeak) {
                    setTimeout(() => speakText(result.explanation), 1000);
                }
            } else {
                aiText.textContent = '🤖 I couldn\'t generate an explanation right now. The scan results above are still accurate!';
            }
        } else {
            aiText.textContent = '🤖 AI explanation is temporarily unavailable. Your scan results above are still accurate!';
        }
    } catch (err) {
        aiText.textContent = '🤖 Couldn\'t reach the AI helper. Your scan results above are still valid!';
    }
}

// ============================================
// RESULT RENDERING
// ============================================

// The model has an explicit "<Crop> — Healthy" class for every crop, so a healthy
// leaf comes back as a detection. Zero detections means it did not recognise a
// leaf at all (wrong crop, blurry, too far, not a plant) — never report that as healthy.
function totalDetections(data) {
    return data.total_detections ?? data.count ?? data.detections?.length ?? 0;
}

const NO_LEAF_HTML = `
    <div class="status-banner warning">🤔 I couldn't find a leaf I recognise in this photo.</div>
    <p style="color:var(--text-muted);font-size:.85rem;margin-top:12px;">
        Try again with <strong>one leaf filling most of the picture</strong>, in good light and in focus.
        I know 14 crops: apple, blueberry, cherry, corn, grape, orange, peach, pepper, potato,
        raspberry, soybean, squash, strawberry and tomato.
    </p>
`;

function renderDetectionResults(data) {
    const area = document.getElementById('resultsArea');
    if (!area) return;

    if (!data.detections || data.detections.length === 0) {
        area.innerHTML = NO_LEAF_HTML;
        return;
    }

    let html = '';
    data.detections.forEach(det => {
        const isHealthy = det.is_healthy;
        const cssClass = isHealthy ? 'healthy' : 'diseased';
        const icon = isHealthy ? '🌿' : '🔴';
        html += `
            <div class="detection-card ${cssClass}">
                <div class="det-top">
                    <h3>${icon} ${det.crop} — ${det.condition}</h3>
                    <span class="conf-badge ${det.confidence < 50 ? 'low' : ''}">${det.confidence}%</span>
                </div>
            </div>
        `;
    });
    html += `<div style="font-size:.82rem;color:var(--text-muted);margin-top:8px;">Checked in ${data.processing_time_ms?.toFixed(0) || '?'}ms</div>`;
    area.innerHTML = html;
}

function renderBatchResults(data) {
    const area = document.getElementById('resultsArea');
    if (!area) return;

    if (totalDetections(data) === 0) {
        area.innerHTML = NO_LEAF_HTML;
        return;
    }

    let html = '';

    // Overall status banner
    const status = data.overall_status || '';
    let bannerClass = 'healthy';
    if (status.includes('🔴')) bannerClass = 'critical';
    else if (status.includes('🟠') || status.includes('🟡')) bannerClass = 'warning';
    html += `<div class="status-banner ${bannerClass}">${status}</div>`;

    // Stats chips
    html += `
        <div class="result-stats">
            <span class="result-stat">🔍 ${data.total_detections} found</span>
            <span class="result-stat">🦠 ${data.diseases_found} diseases</span>
            <span class="result-stat">🌿 ${data.healthy_found} healthy</span>
        </div>
    `;

    // Recommendations
    if (data.recommendations && data.recommendations.length > 0) {
        data.recommendations.forEach(rec => {
            const urgencyClasses = { critical: 'diseased', high: 'warning', moderate: 'warning', low: 'healthy' };
            const urgencyEmojis = { critical: '🔴', high: '🟠', moderate: '🟡', low: '🟢' };
            const cssClass = urgencyClasses[rec.urgency] || 'healthy';

            html += `
                <div class="detection-card ${cssClass}">
                    <div class="det-top">
                        <h3>${urgencyEmojis[rec.urgency] || '❓'} ${rec.crop} — ${rec.disease}</h3>
                        <span class="conf-badge ${rec.confidence < 50 ? 'low' : ''}">${rec.confidence}%</span>
                    </div>
                    <div class="treatment-block">
                        <h4>💊 What To Do Now</h4>
                        <p>${rec.immediate_action || 'N/A'}</p>
                        <h4>🛡️ How To Prevent It</h4>
                        <p>${rec.prevention || 'N/A'}</p>
                        <h4>🧪 Fertilizer</h4>
                        <p>${rec.fertilizer || 'N/A'}</p>
                        ${rec.soil_specific_advice ? `<h4>🌍 Soil Tip</h4><p>${rec.soil_specific_advice}</p>` : ''}
                    </div>
                </div>
            `;
        });
    }

    // General advice
    if (data.general_advice && data.general_advice.length > 0) {
        html += `<div class="soil-section" style="margin-top:16px"><h3>💡 Extra Tips</h3>`;
        data.general_advice.forEach(advice => {
            html += `<div class="advice-item low"><span>${advice}</span></div>`;
        });
        html += `</div>`;
    }

    area.innerHTML = html;
}

function renderError(message) {
    const area = document.getElementById('resultsArea');
    if (!area) return;
    area.innerHTML = `
        <div class="status-banner critical">❌ Something went wrong: ${message}</div>
        <p style="color:var(--text-muted);font-size:.85rem;margin-top:12px;">
            Make sure the AI server is running. Check Settings → Server Address.
        </p>
    `;
}

// ============================================
// AI ASSISTANT (Chat + Voice)
// ============================================
function initAssistant() {
    const sendBtn = document.getElementById('chatSendBtn');
    const chatInput = document.getElementById('chatInput');
    const voiceInputBtn = document.getElementById('voiceInputBtn');
    const voiceStopBtn = document.getElementById('voiceStopBtn');

    // Send on button click
    if (sendBtn) {
        sendBtn.addEventListener('click', () => sendChatMessage());
    }

    // Send on Enter key
    if (chatInput) {
        chatInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                sendChatMessage();
            }
        });
    }

    // Voice input
    if (voiceInputBtn) {
        voiceInputBtn.addEventListener('click', () => {
            if (APP.isRecording) {
                stopVoiceInput();
            } else {
                startVoiceInput();
            }
        });
    }

    // Voice stop button
    if (voiceStopBtn) {
        voiceStopBtn.addEventListener('click', () => stopVoiceInput());
    }
}

async function sendChatMessage() {
    const chatInput = document.getElementById('chatInput');
    const message = chatInput?.value?.trim();
    if (!message) return;

    // Clear input
    chatInput.value = '';

    // Add user bubble
    appendChatBubble('user', message);

    // Add to history
    APP.chatHistory.push({ role: 'user', text: message });

    // Show typing indicator
    const typingId = showTypingIndicator();

    try {
        const res = await fetch(apiUrl('/chat'), {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                message: message,
                history: APP.chatHistory.slice(-10),
                language: APP.language,
            }),
        });

        // Remove typing indicator
        removeTypingIndicator(typingId);

        if (res.ok) {
            const data = await res.json();
            const reply = data.reply || 'Sorry, I couldn\'t think of a response. Try again! 🌱';

            appendChatBubble('assistant', reply);
            APP.chatHistory.push({ role: 'assistant', text: reply });

            // Auto-speak response if enabled
            if (APP.autoSpeak) {
                speakText(reply);
            }
        } else {
            appendChatBubble('assistant', '😔 I\'m having trouble connecting right now. Please try again in a moment.');
        }
    } catch (err) {
        removeTypingIndicator(typingId);
        appendChatBubble('assistant', '😔 Couldn\'t reach the AI helper. Make sure the server is running and try again.');
    }
}

function appendChatBubble(role, text) {
    const container = document.getElementById('chatMessages');
    if (!container) return;

    const bubble = document.createElement('div');
    bubble.className = `chat-bubble ${role}`;

    const avatar = document.createElement('div');
    avatar.className = 'chat-avatar';
    avatar.textContent = role === 'user' ? '👤' : '🌱';

    const content = document.createElement('div');
    content.className = 'chat-content';

    // Parse simple markdown-like formatting
    const formatted = formatChatText(text);
    content.innerHTML = formatted;

    // Add speak button for assistant messages
    if (role === 'assistant') {
        const speakBtn = document.createElement('button');
        speakBtn.className = 'btn btn-sm btn-ghost chat-speak-btn';
        speakBtn.title = 'Read aloud';
        speakBtn.innerHTML = '<i class="fas fa-volume-up"></i>';
        speakBtn.addEventListener('click', () => speakText(text));
        content.appendChild(speakBtn);
    }

    bubble.appendChild(avatar);
    bubble.appendChild(content);
    container.appendChild(bubble);

    // Scroll to bottom
    container.scrollTop = container.scrollHeight;
}

function formatChatText(text) {
    // Convert newlines to <br>, bold (**text**), italic (*text*)
    let html = text
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/^#{1,6}\s*(.+)$/gm, '<strong>$1</strong>')   // "### Do this now" headings
        .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
        .replace(/\*(.+?)\*/g, '<em>$1</em>')
        .replace(/\n/g, '<br>');
    return `<p>${html}</p>`;
}

function showTypingIndicator() {
    const container = document.getElementById('chatMessages');
    if (!container) return null;

    const id = 'typing-' + Date.now();
    const bubble = document.createElement('div');
    bubble.className = 'chat-bubble assistant';
    bubble.id = id;
    bubble.innerHTML = `
        <div class="chat-avatar">🌱</div>
        <div class="chat-content">
            <div class="typing-dots"><span></span><span></span><span></span></div>
        </div>
    `;
    container.appendChild(bubble);
    container.scrollTop = container.scrollHeight;
    return id;
}

function removeTypingIndicator(id) {
    if (id) {
        document.getElementById(id)?.remove();
    }
}

// ============================================
// VOICE INPUT (Web Speech Recognition API)
// ============================================
function startVoiceInput() {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
        showToast('🎤 Voice input is not supported in this browser. Try Chrome or Edge.');
        return;
    }

    const voiceBtn = document.getElementById('voiceInputBtn');
    const voiceIndicator = document.getElementById('voiceIndicator');
    const chatInput = document.getElementById('chatInput');

    APP.recognition = new SpeechRecognition();
    APP.recognition.lang = LANG_VOICE_MAP[APP.language] || 'en-US';
    APP.recognition.interimResults = true;
    APP.recognition.continuous = false;
    APP.recognition.maxAlternatives = 1;

    APP.recognition.onstart = () => {
        APP.isRecording = true;
        if (voiceBtn) voiceBtn.classList.add('recording');
        if (voiceIndicator) voiceIndicator.classList.remove('hidden');
    };

    APP.recognition.onresult = (event) => {
        let transcript = '';
        for (let i = 0; i < event.results.length; i++) {
            transcript += event.results[i][0].transcript;
        }
        if (chatInput) chatInput.value = transcript;
    };

    APP.recognition.onend = () => {
        APP.isRecording = false;
        if (voiceBtn) voiceBtn.classList.remove('recording');
        if (voiceIndicator) voiceIndicator.classList.add('hidden');

        // Auto-send if there's text
        const text = chatInput?.value?.trim();
        if (text) {
            sendChatMessage();
        }
    };

    APP.recognition.onerror = (event) => {
        APP.isRecording = false;
        if (voiceBtn) voiceBtn.classList.remove('recording');
        if (voiceIndicator) voiceIndicator.classList.add('hidden');

        if (event.error === 'no-speech') {
            showToast('🎤 No speech detected. Please try again.');
        } else if (event.error === 'not-allowed') {
            showToast('🎤 Microphone permission denied. Please allow access in your browser.');
        } else {
            showToast(`🎤 Voice error: ${event.error}`);
        }
    };

    APP.recognition.start();
}

function stopVoiceInput() {
    if (APP.recognition) {
        APP.recognition.stop();
    }
    APP.isRecording = false;
    const voiceBtn = document.getElementById('voiceInputBtn');
    const voiceIndicator = document.getElementById('voiceIndicator');
    if (voiceBtn) voiceBtn.classList.remove('recording');
    if (voiceIndicator) voiceIndicator.classList.add('hidden');
}

// ============================================
// VOICE OUTPUT (Web Speech Synthesis API)
// ============================================
function speakText(text) {
    if (!('speechSynthesis' in window)) {
        showToast('🔊 Text-to-speech not supported in this browser.');
        return;
    }

    // Cancel any ongoing speech
    window.speechSynthesis.cancel();

    // Clean the text — remove emoji and excessive whitespace
    const cleanText = text
        .replace(/[\u{1F600}-\u{1F64F}\u{1F300}-\u{1F5FF}\u{1F680}-\u{1F6FF}\u{1F1E0}-\u{1F1FF}\u{2600}-\u{26FF}\u{2700}-\u{27BF}\u{FE00}-\u{FE0F}\u{1F900}-\u{1F9FF}\u{200D}\u{20E3}\u{E0020}-\u{E007F}]/gu, '')
        .replace(/\s+/g, ' ')
        .trim();

    if (!cleanText) return;

    const utterance = new SpeechSynthesisUtterance(cleanText);
    utterance.lang = LANG_VOICE_MAP[APP.language] || 'en-US';
    utterance.rate = 0.9;
    utterance.pitch = 1.0;

    // Try to find a voice matching the language
    const voices = window.speechSynthesis.getVoices();
    const targetLang = LANG_VOICE_MAP[APP.language] || 'en-US';
    const matchedVoice = voices.find(v => v.lang === targetLang) ||
                         voices.find(v => v.lang.startsWith(targetLang.split('-')[0]));
    if (matchedVoice) {
        utterance.voice = matchedVoice;
    }

    window.speechSynthesis.speak(utterance);
}

// Pre-load voices (some browsers need this)
if ('speechSynthesis' in window) {
    window.speechSynthesis.onvoiceschanged = () => {
        window.speechSynthesis.getVoices();
    };
}

// ============================================
// SCAN HISTORY (localStorage)
// ============================================
function saveToHistory(data, file) {
    const entry = {
        id: Date.now(),
        timestamp: new Date().toISOString(),
        filename: file.name,
        detections: data.total_detections ?? data.count ?? 0,
        diseases: data.diseases_found ?? 0,
        healthy: data.healthy_found ?? 0,
        status: totalDetections(data) === 0 ? '🤔 No leaf recognised' : (data.overall_status || '🔍 Scanned'),
        summary: buildHistorySummary(data),
    };

    const reader = new FileReader();
    reader.onload = (e) => {
        const img = new Image();
        img.onload = () => {
            const canvas = document.createElement('canvas');
            const size = 60;
            canvas.width = size;
            canvas.height = size;
            const ctx = canvas.getContext('2d');
            const scale = Math.max(size / img.width, size / img.height);
            const w = img.width * scale;
            const h = img.height * scale;
            ctx.drawImage(img, (size - w) / 2, (size - h) / 2, w, h);
            entry.thumbnail = canvas.toDataURL('image/jpeg', 0.5);
            APP.scanHistory.unshift(entry);
            if (APP.scanHistory.length > 50) APP.scanHistory.pop();
            localStorage.setItem('agrivision_history', JSON.stringify(APP.scanHistory));
            updateScanCountStat();
            renderHistory();
        };
        img.src = e.target.result;
    };
    reader.readAsDataURL(file);
}

function buildHistorySummary(data) {
    if (data.recommendations && data.recommendations.length > 0) {
        return data.recommendations.map(r => `${r.crop}: ${r.disease}`).join(', ');
    }
    if (data.detections && data.detections.length > 0) {
        return data.detections.map(d => `${d.crop}: ${d.condition}`).join(', ');
    }
    return 'No detections';
}

function updateScanCountStat() {
    const statScans = document.getElementById('statScans');
    if (statScans) statScans.textContent = APP.scanHistory.length;
}

function initHistory() {
    renderHistory();
}

function renderHistory() {
    const list = document.getElementById('historyList');
    if (!list) return;

    if (APP.scanHistory.length === 0) {
        list.innerHTML = `
            <div class="empty-state">
                <div class="empty-icon"><i class="fas fa-inbox"></i></div>
                <h3>No scans yet</h3>
                <p>Go to <strong>Scan My Crop</strong> to make your first scan!</p>
            </div>
        `;
        return;
    }

    let html = '';
    APP.scanHistory.forEach(entry => {
        const date = new Date(entry.timestamp);
        const dateStr = date.toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' });
        const timeStr = date.toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit' });
        const hasDiseases = entry.diseases > 0;
        const badgeClass = hasDiseases ? 'sev-high' : 'sev-healthy';
        const badgeText = hasDiseases ? `${entry.diseases} disease${entry.diseases > 1 ? 's' : ''}` : 'Healthy';

        html += `
            <div class="history-item">
                ${entry.thumbnail
                    ? `<img class="history-thumb" src="${entry.thumbnail}" alt="scan">`
                    : `<div class="history-thumb" style="display:flex;align-items:center;justify-content:center;"><i class="fas fa-image" style="color:var(--text-muted);"></i></div>`}
                <div class="history-info">
                    <h3>${entry.summary || entry.filename}</h3>
                    <p>${dateStr} at ${timeStr} · ${entry.detections} detection${entry.detections !== 1 ? 's' : ''}</p>
                </div>
                <span class="history-badge dlc-severity ${badgeClass}">${badgeText}</span>
            </div>
        `;
    });
    list.innerHTML = html;
}

// ============================================
// SOIL MAP MODULE
// ============================================
function initSoilMap() {
    const mapEl = document.getElementById('soilMap');
    if (!mapEl || typeof L === 'undefined') return;

    APP.soilMap = L.map('soilMap').setView([30.157, 71.524], 4);
    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
        attribution: '© <a href="https://openstreetmap.org/copyright">OpenStreetMap</a>',
        maxZoom: 18,
    }).addTo(APP.soilMap);

    APP.soilMap.on('click', (e) => {
        const { lat, lng } = e.latlng;
        document.getElementById('soilLat').value = lat.toFixed(3);
        document.getElementById('soilLon').value = lng.toFixed(3);
        updateMapMarker(lat, lng);
        querySoil(lat, lng);
    });

    updateMapMarker(30.157, 71.524);

    const queryBtn = document.getElementById('soilQueryBtn');
    if (queryBtn) {
        queryBtn.addEventListener('click', () => {
            const lat = parseFloat(document.getElementById('soilLat').value);
            const lon = parseFloat(document.getElementById('soilLon').value);
            if (!isNaN(lat) && !isNaN(lon)) querySoil(lat, lon);
        });
    }

    const myLocBtn = document.getElementById('useMyLocationBtn');
    if (myLocBtn) {
        myLocBtn.addEventListener('click', () => {
            if (APP.userLocation) {
                document.getElementById('soilLat').value = APP.userLocation.lat.toFixed(3);
                document.getElementById('soilLon').value = APP.userLocation.lon.toFixed(3);
                querySoil(APP.userLocation.lat, APP.userLocation.lon);
            } else {
                showToast('📍 Location not available. Please enable GPS.');
            }
        });
    }

    document.querySelectorAll('.place-chip[data-lat]').forEach(chip => {
        chip.addEventListener('click', () => {
            const lat = parseFloat(chip.dataset.lat);
            const lon = parseFloat(chip.dataset.lon);
            document.getElementById('soilLat').value = lat;
            document.getElementById('soilLon').value = lon;
            querySoil(lat, lon);
        });
    });
}

function updateMapMarker(lat, lon, popupText) {
    if (!APP.soilMap) return;
    if (APP.soilMarker) {
        APP.soilMarker.setLatLng([lat, lon]);
    } else {
        APP.soilMarker = L.marker([lat, lon]).addTo(APP.soilMap);
    }
    APP.soilMap.setView([lat, lon], Math.max(APP.soilMap.getZoom(), 6));
    if (popupText) {
        APP.soilMarker.bindPopup(popupText).openPopup();
    } else {
        APP.soilMarker.bindPopup(
            `<b>📍 Checking soil data...</b><br>${lat.toFixed(3)}, ${lon.toFixed(3)}`
        ).openPopup();
    }
}

async function querySoil(lat, lon) {
    showLoading('🌍 Checking your soil...');
    updateMapMarker(lat, lon);

    try {
        const res = await fetch(apiUrl(`/soil/${lat}/${lon}`));
        if (!res.ok) throw new Error(`API Error: ${res.status}`);
        const data = await res.json();
        renderSoilResults(data);

        const texture = data.classification?.texture || 'Unknown';
        const score = data.classification?.health_score?.overall_score;
        const rating = data.classification?.health_score?.rating || '';
        updateMapMarker(lat, lon, `
            <b>🌍 ${texture}</b><br>
            Health: ${score !== undefined ? score + '/100 (' + rating + ')' : 'N/A'}<br>
            pH: ${data.properties?.ph?.value || 'N/A'}<br>
            <small style="color:#888;">${lat.toFixed(3)}, ${lon.toFixed(3)}</small>
        `);
    } catch (err) {
        const area = document.getElementById('soilResults');
        if (area) {
            area.innerHTML = `
                <div class="status-banner critical">❌ ${err.message}</div>
                <p style="color:var(--text-muted);font-size:.85rem;margin-top:8px;">
                    Make sure the server is running and connected to the internet.
                </p>
            `;
        }
    } finally {
        hideLoading();
    }
}

function renderSoilResults(data) {
    const area = document.getElementById('soilResults');
    if (!area) return;

    let html = '';
    const loc = data.location || {};
    const props = data.properties || {};
    const classification = data.classification || {};
    const health = classification.health_score || {};
    const recs = data.recommendations || {};

    // Health score gauge
    if (health.overall_score !== undefined) {
        const color = health.overall_score >= 70 ? 'var(--primary)' : health.overall_score >= 50 ? 'var(--warning)' : 'var(--danger)';
        html += `
            <div class="health-gauge">
                <div class="health-score" style="color:${color}">${health.overall_score}</div>
                <div class="health-rating">${health.rating || 'N/A'} — Soil Health Score</div>
            </div>
        `;
    }

    html += `
        <div class="soil-section">
            <h3>📍 Location & Type</h3>
            <div class="soil-prop"><span class="soil-prop-label">📍 Coordinates</span><span class="soil-prop-value">${loc.latitude?.toFixed(3) || '?'}, ${loc.longitude?.toFixed(3) || '?'}</span></div>
            <div class="soil-prop"><span class="soil-prop-label">🏷️ Soil Type</span><span class="soil-prop-value">${classification.texture || 'Unknown'}</span></div>
            <div class="soil-prop"><span class="soil-prop-label">📊 Source</span><span class="soil-prop-value">${data.source || 'N/A'}</span></div>
        </div>
    `;

    if (Object.keys(props).length > 0) {
        html += `<div class="soil-section"><h3>🧪 Soil Details</h3>`;
        const propMeta = {
            clay: { icon: '🟤', label: 'Clay', max: 100 },
            sand: { icon: '🟡', label: 'Sand', max: 100 },
            silt: { icon: '⚪', label: 'Silt', max: 100 },
            ph: { icon: '🧫', label: 'Soil pH', max: 14 },
            organic_carbon: { icon: '🌱', label: 'Organic Carbon', max: 50 },
            nitrogen: { icon: '💚', label: 'Nitrogen', max: 5 },
            bulk_density: { icon: '⚖️', label: 'Density', max: 2 },
        };
        for (const [key, val] of Object.entries(props)) {
            const meta = propMeta[key] || { icon: '📊', label: key, max: 100 };
            const pct = Math.min(100, (val.value / meta.max) * 100);
            const barColor = key === 'ph' ? getPhColor(val.value) : 'var(--primary)';
            html += `
                <div class="soil-prop">
                    <span class="soil-prop-label">${meta.icon} ${meta.label}</span>
                    <span class="soil-prop-value">
                        ${val.value} ${val.unit}
                        <div class="progress-bar"><div class="progress-fill" style="width:${pct}%;background:${barColor};"></div></div>
                    </span>
                </div>
            `;
        }
        html += `</div>`;
    }

    const crops = recs.suitable_crops || [];
    if (crops.length > 0) {
        html += `<div class="soil-section"><h3>🌾 Best Crops For This Soil</h3><div class="crop-tags">`;
        crops.forEach(c => html += `<span class="crop-tag">${c}</span>`);
        html += `</div></div>`;
    }

    const advice = recs.fertilizer_advice || [];
    if (advice.length > 0) {
        html += `<div class="soil-section"><h3>🧪 Fertilizer Tips</h3>`;
        advice.forEach(a => {
            html += `
                <div class="advice-item ${a.priority || 'low'}">
                    <span class="advice-priority">${a.priority || 'info'}</span>
                    <div><strong>${a.issue}</strong><br><span style="color:var(--text-light)">${a.action}</span></div>
                </div>
            `;
        });
        html += `</div>`;
    }

    area.innerHTML = html;
}

function getPhColor(ph) {
    if (ph < 5.5) return 'var(--danger)';
    if (ph < 6.0) return 'var(--warning)';
    if (ph <= 7.5) return 'var(--primary)';
    if (ph <= 8.0) return 'var(--warning)';
    return 'var(--danger)';
}

// ============================================
// DISEASE LIBRARY
// ============================================
const DISEASE_DATA = [
    { id: 0,  cls: 'Apple___Apple_scab', crop: 'Apple', disease: 'Apple Scab', healthy: false, severity: 'medium' },
    { id: 1,  cls: 'Apple___Black_rot', crop: 'Apple', disease: 'Black Rot', healthy: false, severity: 'high' },
    { id: 2,  cls: 'Apple___Cedar_apple_rust', crop: 'Apple', disease: 'Cedar Apple Rust', healthy: false, severity: 'medium' },
    { id: 3,  cls: 'Apple___healthy', crop: 'Apple', disease: 'Healthy', healthy: true, severity: 'healthy' },
    { id: 4,  cls: 'Blueberry___healthy', crop: 'Blueberry', disease: 'Healthy', healthy: true, severity: 'healthy' },
    { id: 5,  cls: 'Cherry___Powdery_mildew', crop: 'Cherry', disease: 'Powdery Mildew', healthy: false, severity: 'medium' },
    { id: 6,  cls: 'Cherry___healthy', crop: 'Cherry', disease: 'Healthy', healthy: true, severity: 'healthy' },
    { id: 7,  cls: 'Corn___Cercospora_leaf_spot Gray_leaf_spot', crop: 'Corn', disease: 'Cercospora / Gray Leaf Spot', healthy: false, severity: 'high' },
    { id: 8,  cls: 'Corn___Common_rust', crop: 'Corn', disease: 'Common Rust', healthy: false, severity: 'medium' },
    { id: 9,  cls: 'Corn___Northern_Leaf_Blight', crop: 'Corn', disease: 'Northern Leaf Blight', healthy: false, severity: 'high' },
    { id: 10, cls: 'Corn___healthy', crop: 'Corn', disease: 'Healthy', healthy: true, severity: 'healthy' },
    { id: 11, cls: 'Grape___Black_rot', crop: 'Grape', disease: 'Black Rot', healthy: false, severity: 'high' },
    { id: 12, cls: 'Grape___Esca_(Black_Measles)', crop: 'Grape', disease: 'Esca (Black Measles)', healthy: false, severity: 'critical' },
    { id: 13, cls: 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', crop: 'Grape', disease: 'Leaf Blight (Isariopsis)', healthy: false, severity: 'medium' },
    { id: 14, cls: 'Grape___healthy', crop: 'Grape', disease: 'Healthy', healthy: true, severity: 'healthy' },
    { id: 15, cls: 'Orange___Haunglongbing_(Citrus_greening)', crop: 'Orange', disease: 'Huanglongbing (Citrus Greening)', healthy: false, severity: 'critical' },
    { id: 16, cls: 'Peach___Bacterial_spot', crop: 'Peach', disease: 'Bacterial Spot', healthy: false, severity: 'high' },
    { id: 17, cls: 'Peach___healthy', crop: 'Peach', disease: 'Healthy', healthy: true, severity: 'healthy' },
    { id: 18, cls: 'Pepper,_bell___Bacterial_spot', crop: 'Pepper Bell', disease: 'Bacterial Spot', healthy: false, severity: 'high' },
    { id: 19, cls: 'Pepper,_bell___healthy', crop: 'Pepper Bell', disease: 'Healthy', healthy: true, severity: 'healthy' },
    { id: 20, cls: 'Potato___Early_blight', crop: 'Potato', disease: 'Early Blight', healthy: false, severity: 'medium' },
    { id: 21, cls: 'Potato___Late_blight', crop: 'Potato', disease: 'Late Blight', healthy: false, severity: 'critical' },
    { id: 22, cls: 'Potato___healthy', crop: 'Potato', disease: 'Healthy', healthy: true, severity: 'healthy' },
    { id: 23, cls: 'Raspberry___healthy', crop: 'Raspberry', disease: 'Healthy', healthy: true, severity: 'healthy' },
    { id: 24, cls: 'Soybean___healthy', crop: 'Soybean', disease: 'Healthy', healthy: true, severity: 'healthy' },
    { id: 25, cls: 'Squash___Powdery_mildew', crop: 'Squash', disease: 'Powdery Mildew', healthy: false, severity: 'medium' },
    { id: 26, cls: 'Strawberry___Leaf_scorch', crop: 'Strawberry', disease: 'Leaf Scorch', healthy: false, severity: 'medium' },
    { id: 27, cls: 'Strawberry___healthy', crop: 'Strawberry', disease: 'Healthy', healthy: true, severity: 'healthy' },
    { id: 28, cls: 'Tomato___Bacterial_spot', crop: 'Tomato', disease: 'Bacterial Spot', healthy: false, severity: 'high' },
    { id: 29, cls: 'Tomato___Early_blight', crop: 'Tomato', disease: 'Early Blight', healthy: false, severity: 'medium' },
    { id: 30, cls: 'Tomato___Late_blight', crop: 'Tomato', disease: 'Late Blight', healthy: false, severity: 'critical' },
    { id: 31, cls: 'Tomato___Leaf_Mold', crop: 'Tomato', disease: 'Leaf Mold', healthy: false, severity: 'medium' },
    { id: 32, cls: 'Tomato___Septoria_leaf_spot', crop: 'Tomato', disease: 'Septoria Leaf Spot', healthy: false, severity: 'medium' },
    { id: 33, cls: 'Tomato___Spider_mites Two-spotted_spider_mite', crop: 'Tomato', disease: 'Spider Mites (Two-Spotted)', healthy: false, severity: 'high' },
    { id: 34, cls: 'Tomato___Target_Spot', crop: 'Tomato', disease: 'Target Spot', healthy: false, severity: 'medium' },
    { id: 35, cls: 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', crop: 'Tomato', disease: 'Yellow Leaf Curl Virus', healthy: false, severity: 'critical' },
    { id: 36, cls: 'Tomato___Tomato_mosaic_virus', crop: 'Tomato', disease: 'Mosaic Virus', healthy: false, severity: 'high' },
    { id: 37, cls: 'Tomato___healthy', crop: 'Tomato', disease: 'Healthy', healthy: true, severity: 'healthy' },
];

const TREATMENT_DATA = {
    'Apple___Apple_scab': {
        treatment: 'Apply fungicide (Captan or Myclobutanil) every 7-10 days during wet periods. Remove fallen leaves.',
        prevention: 'Use scab-resistant varieties. Rake and destroy fallen leaves. Prune for air circulation.',
        fertilizer: 'Balanced NPK (10-10-10). Avoid excess nitrogen which promotes new susceptible growth.',
    },
    'Apple___Black_rot': {
        treatment: 'Apply Captan or Thiophanate-methyl fungicide. Remove mummified fruits and cankers.',
        prevention: 'Prune dead wood. Remove mummy fruits. Maintain good tree hygiene.',
        fertilizer: 'Calcium supplements strengthen cell walls. Apply potash fertilizer.',
    },
    'Apple___Cedar_apple_rust': {
        treatment: 'Apply Myclobutanil or Mancozeb at pink bud stage and petal fall.',
        prevention: 'Remove nearby juniper/cedar trees (alternate host). Use resistant varieties.',
        fertilizer: 'Balanced NPK. Ensure adequate potassium for disease resistance.',
    },
    'Cherry___Powdery_mildew': {
        treatment: 'Apply sulfur-based or potassium bicarbonate fungicide. Remove heavily infected shoots.',
        prevention: 'Ensure good air circulation. Avoid overhead irrigation. Use resistant varieties.',
        fertilizer: 'Avoid excess nitrogen. Apply balanced NPK with extra potassium.',
    },
    'Corn___Cercospora_leaf_spot Gray_leaf_spot': {
        treatment: 'Apply strobilurin or triazole fungicide (Azoxystrobin, Propiconazole). Remove crop debris.',
        prevention: 'Rotate crops (avoid corn-after-corn). Use resistant hybrids. Tillage to bury residue.',
        fertilizer: 'Balanced NPK (10-10-10) to strengthen plant immunity.',
    },
    'Corn___Common_rust': {
        treatment: 'Apply triazole-based fungicide (Propiconazole). Monitor closely for spread.',
        prevention: 'Plant resistant hybrids. Avoid late planting. Scout fields regularly.',
        fertilizer: 'Potassium-rich fertilizer to strengthen cell walls.',
    },
    'Corn___Northern_Leaf_Blight': {
        treatment: 'Apply fungicide (Azoxystrobin or Pyraclostrobin). Remove infected leaves.',
        prevention: 'Rotate crops. Use resistant varieties. Ensure proper plant spacing.',
        fertilizer: 'Balanced NPK (10-10-10). Adequate nitrogen for vigorous growth.',
    },
    'Grape___Black_rot': {
        treatment: 'Apply Mancozeb or Myclobutanil fungicide before and after bloom. Remove mummified berries.',
        prevention: 'Remove mummy berries and infected canes. Good canopy management for air flow.',
        fertilizer: 'Avoid excess nitrogen. Apply potassium and calcium for berry strength.',
    },
    'Grape___Esca_(Black_Measles)': {
        treatment: 'No chemical cure available. Remove severely infected vines. Apply wound protectants after pruning.',
        prevention: 'Minimize pruning wounds. Apply wound sealant. Avoid stress on vines.',
        fertilizer: 'Balanced fertilization. Avoid water stress. Maintain vine vigor.',
    },
    'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)': {
        treatment: 'Apply Mancozeb or copper-based fungicide. Remove infected leaves.',
        prevention: 'Good canopy management. Remove leaf litter. Ensure proper spacing.',
        fertilizer: 'Balanced NPK. Potassium-rich fertilizer for disease resistance.',
    },
    'Orange___Haunglongbing_(Citrus_greening)': {
        treatment: 'No cure exists. Control Asian citrus psyllid vector with insecticides (Imidacloprid). Remove infected trees.',
        prevention: 'Use certified disease-free nursery stock. Control psyllid populations. Quarantine new plants.',
        fertilizer: 'Enhanced nutrition program: frequent micro-nutrient foliar sprays (Zn, Mn, Fe, B).',
    },
    'Peach___Bacterial_spot': {
        treatment: 'Apply copper-based bactericide (Bordeaux mixture) or oxytetracycline. Remove infected shoots.',
        prevention: 'Use resistant varieties. Avoid overhead irrigation. Ensure good air circulation.',
        fertilizer: 'Avoid excess nitrogen. Apply calcium to strengthen tissue.',
    },
    'Pepper,_bell___Bacterial_spot': {
        treatment: 'Apply copper hydroxide + Mancozeb. Remove severely infected plants.',
        prevention: 'Use disease-free seeds. Rotate with non-solanaceous crops. Avoid overhead watering.',
        fertilizer: 'Balanced NPK. Calcium supplements to strengthen cell walls.',
    },
    'Potato___Early_blight': {
        treatment: 'Apply Chlorothalonil or Mancozeb fungicide every 7-10 days.',
        prevention: 'Use certified seed. Maintain adequate nutrition. Mulch soil to reduce splash.',
        fertilizer: 'Calcium and magnesium supplements. NPK 15-15-15.',
    },
    'Potato___Late_blight': {
        treatment: 'Apply Metalaxyl + Mancozeb immediately. Remove and destroy infected plants.',
        prevention: 'Use resistant varieties. Avoid overhead irrigation. Ensure good drainage.',
        fertilizer: 'Phosphorus-rich fertilizer for root strength. Avoid excess nitrogen.',
    },
    'Squash___Powdery_mildew': {
        treatment: 'Apply sulfur or potassium bicarbonate fungicide. Neem oil also effective.',
        prevention: 'Ensure good air circulation. Avoid wetting leaves. Use resistant varieties.',
        fertilizer: 'Balanced NPK. Avoid excess nitrogen which promotes susceptible new growth.',
    },
    'Strawberry___Leaf_scorch': {
        treatment: 'Apply copper-based fungicide. Remove and destroy infected leaves.',
        prevention: 'Ensure good drainage. Avoid overhead irrigation. Rotate planting beds.',
        fertilizer: 'Balanced fertilizer. Avoid excess nitrogen. Apply potassium for disease resistance.',
    },
    'Tomato___Bacterial_spot': {
        treatment: 'Apply copper-based bactericide. Remove infected leaves and fruit.',
        prevention: 'Use disease-free seeds. Avoid overhead watering. Rotate crops 2-3 years.',
        fertilizer: 'Calcium nitrate to prevent blossom end rot and strengthen tissue.',
    },
    'Tomato___Early_blight': {
        treatment: 'Apply Chlorothalonil or copper fungicide. Remove lower leaves.',
        prevention: 'Stake plants for air circulation. Mulch around base. Rotate crops.',
        fertilizer: 'Balanced NPK with extra potassium.',
    },
    'Tomato___Late_blight': {
        treatment: 'Apply Metalaxyl + Mancozeb or Chlorothalonil immediately. Remove infected plants.',
        prevention: 'Use resistant varieties. Avoid overhead irrigation. Ensure air circulation.',
        fertilizer: 'Phosphorus-rich fertilizer. Avoid excess nitrogen.',
    },
    'Tomato___Leaf_Mold': {
        treatment: 'Apply Chlorothalonil or copper fungicide. Improve ventilation in greenhouses.',
        prevention: 'Increase air circulation. Reduce humidity. Avoid overhead irrigation.',
        fertilizer: 'Balanced NPK. Calcium supplements help strengthen leaf tissue.',
    },
    'Tomato___Septoria_leaf_spot': {
        treatment: 'Apply Chlorothalonil or Mancozeb fungicide. Remove infected lower leaves.',
        prevention: 'Mulch to prevent splash. Stake plants. Rotate crops. Avoid wet foliage.',
        fertilizer: 'Balanced NPK (10-10-10). Adequate potassium for resistance.',
    },
    'Tomato___Spider_mites Two-spotted_spider_mite': {
        treatment: 'Apply miticide (Abamectin) or insecticidal soap. Spray undersides of leaves. Introduce predatory mites.',
        prevention: 'Keep plants well-watered (mites thrive in dry conditions). Avoid dusty conditions.',
        fertilizer: 'Balanced fertilization. Adequate watering is more important than fertilizer.',
    },
    'Tomato___Target_Spot': {
        treatment: 'Apply Chlorothalonil or Azoxystrobin fungicide. Remove infected leaves.',
        prevention: 'Ensure good air circulation. Avoid overhead irrigation. Rotate crops.',
        fertilizer: 'Balanced NPK. Potassium strengthens resistance.',
    },
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus': {
        treatment: 'No chemical cure. Remove infected plants immediately. Control whitefly vector with Imidacloprid.',
        prevention: 'Use virus-resistant varieties. Use reflective mulch to repel whiteflies. Yellow sticky traps.',
        fertilizer: 'Maintain balanced nutrition. Healthy plants resist infection better.',
    },
    'Tomato___Tomato_mosaic_virus': {
        treatment: 'No chemical cure. Remove infected plants. Disinfect hands and tools with milk solution.',
        prevention: 'Use resistant varieties. Disinfect tools. Avoid tobacco use near plants (TMV in tobacco).',
        fertilizer: 'Balanced nutrition. Do not over-fertilize with nitrogen.',
    },
};

let activeCropFilter = 'all';
let activeSearchQuery = '';

function initDiseaseLibrary() {
    const uniqueCrops = [...new Set(DISEASE_DATA.map(d => d.crop))].sort();
    const filtersEl = document.getElementById('cropFilters');
    if (filtersEl) {
        let chipsHtml = '<button class="filter-chip active" data-crop="all">All</button>';
        uniqueCrops.forEach(crop => {
            chipsHtml += `<button class="filter-chip" data-crop="${crop}">${crop}</button>`;
        });
        filtersEl.innerHTML = chipsHtml;

        filtersEl.addEventListener('click', (e) => {
            const chip = e.target.closest('.filter-chip');
            if (!chip) return;
            filtersEl.querySelectorAll('.filter-chip').forEach(c => c.classList.remove('active'));
            chip.classList.add('active');
            activeCropFilter = chip.dataset.crop;
            renderDiseaseGrid();
        });
    }

    const searchInput = document.getElementById('diseaseSearch');
    if (searchInput) {
        searchInput.addEventListener('input', (e) => {
            activeSearchQuery = e.target.value.toLowerCase().trim();
            renderDiseaseGrid();
        });
    }

    const modalClose = document.getElementById('modalClose');
    const modalBackdrop = document.getElementById('diseaseModal');
    if (modalClose) modalClose.addEventListener('click', closeModal);
    if (modalBackdrop) {
        modalBackdrop.addEventListener('click', (e) => {
            if (e.target === modalBackdrop) closeModal();
        });
    }

    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') closeModal();
    });

    fetchClassesCount();
    renderDiseaseGrid();
}

async function fetchClassesCount() {
    try {
        const res = await fetch(apiUrl('/classes'), { signal: AbortSignal.timeout(5000) });
        if (res.ok) {
            const data = await res.json();
            const statClasses = document.getElementById('statClasses');
            if (statClasses) statClasses.textContent = data.count;
        }
    } catch { /* silently fail */ }
}

function renderDiseaseGrid() {
    const grid = document.getElementById('diseaseGrid');
    if (!grid) return;

    let filtered = DISEASE_DATA;

    if (activeCropFilter !== 'all') {
        filtered = filtered.filter(d => d.crop === activeCropFilter);
    }

    if (activeSearchQuery) {
        filtered = filtered.filter(d =>
            d.crop.toLowerCase().includes(activeSearchQuery) ||
            d.disease.toLowerCase().includes(activeSearchQuery) ||
            d.cls.toLowerCase().includes(activeSearchQuery)
        );
    }

    if (filtered.length === 0) {
        grid.innerHTML = `
            <div class="empty-state" style="grid-column:1/-1;">
                <div class="empty-icon"><i class="fas fa-search"></i></div>
                <h3>No matches found</h3>
                <p>Try a different search.</p>
            </div>
        `;
        return;
    }

    let html = '';
    filtered.forEach(d => {
        const cardClass = d.healthy ? 'is-healthy' : 'is-disease';
        const sevMap = { critical: 'sev-critical', high: 'sev-high', medium: 'sev-medium', healthy: 'sev-healthy' };
        const sevLabel = d.healthy ? '✅ Healthy' : `⚠️ ${d.severity.charAt(0).toUpperCase() + d.severity.slice(1)}`;

        html += `
            <div class="disease-lib-card ${cardClass}" data-cls="${d.cls}" onclick="openDiseaseModal('${d.cls.replace(/'/g, "\\'")}')">
                <div class="dlc-crop">${d.crop}</div>
                <div class="dlc-name">${d.disease}</div>
                <span class="dlc-severity ${sevMap[d.severity] || 'sev-medium'}">${sevLabel}</span>
            </div>
        `;
    });
    grid.innerHTML = html;
}

function openDiseaseModal(cls) {
    const d = DISEASE_DATA.find(x => x.cls === cls);
    if (!d) return;

    const treatment = TREATMENT_DATA[cls];
    const modal = document.getElementById('diseaseModal');
    const body = document.getElementById('modalBody');
    if (!modal || !body) return;

    let html = `
        <div style="margin-bottom:6px;">
            <span class="dlc-crop" style="font-size:.8rem;">${d.crop}</span>
        </div>
        <h2 style="font-size:1.4rem;font-weight:800;margin-bottom:4px;">${d.disease}</h2>
        <span class="dlc-severity ${d.healthy ? 'sev-healthy' : d.severity === 'critical' ? 'sev-critical' : d.severity === 'high' ? 'sev-high' : 'sev-medium'}" style="margin-bottom:16px;display:inline-block;">
            ${d.healthy ? '✅ Healthy' : `⚠️ ${d.severity.charAt(0).toUpperCase() + d.severity.slice(1)} severity`}
        </span>
        <p style="color:var(--text-light);font-size:.88rem;margin-bottom:20px;">
            Class ID: <code style="background:var(--bg);padding:2px 8px;border-radius:4px;">${d.id}</code> ·
            Internal: <code style="background:var(--bg);padding:2px 8px;border-radius:4px;word-break:break-all;">${d.cls}</code>
        </p>
    `;

    if (d.healthy) {
        html += `
            <div style="background:var(--primary-light);border-radius:var(--radius-sm);padding:20px;text-align:center;">
                <div style="font-size:2.5rem;margin-bottom:8px;">🌿</div>
                <h3 style="color:var(--primary-dark);margin-bottom:6px;">No Disease Detected</h3>
                <p style="color:var(--text-light);font-size:.88rem;">This means your ${d.crop} plant is healthy! Keep doing what you're doing. 🎉</p>
            </div>
            <div style="margin-top:16px;">
                <h4 style="margin-bottom:8px;">🌱 Keep Your Plant Healthy</h4>
                <ul style="color:var(--text-light);font-size:.85rem;padding-left:20px;line-height:2;">
                    <li>Check your plants regularly for early signs of trouble</li>
                    <li>Keep good spacing between plants for air flow</li>
                    <li>Use balanced fertilizer based on your soil</li>
                    <li>Water properly — not too much, not too little</li>
                    <li>Rotate your crops each season</li>
                </ul>
            </div>
        `;
    } else if (treatment) {
        html += `
            <div style="display:flex;flex-direction:column;gap:16px;">
                <div style="background:var(--danger-light);border-radius:var(--radius-sm);padding:16px;">
                    <h4 style="margin-bottom:6px;">💊 What To Do Now</h4>
                    <p style="color:var(--text-light);font-size:.88rem;">${treatment.treatment}</p>
                </div>
                <div style="background:var(--secondary-light);border-radius:var(--radius-sm);padding:16px;">
                    <h4 style="margin-bottom:6px;">🛡️ How To Prevent It</h4>
                    <p style="color:var(--text-light);font-size:.88rem;">${treatment.prevention}</p>
                </div>
                <div style="background:var(--accent-light);border-radius:var(--radius-sm);padding:16px;">
                    <h4 style="margin-bottom:6px;">🧪 Fertilizer To Use</h4>
                    <p style="color:var(--text-light);font-size:.88rem;">${treatment.fertilizer}</p>
                </div>
            </div>
        `;
    } else {
        html += `
            <div style="background:var(--warning-light);border-radius:var(--radius-sm);padding:16px;">
                <h4 style="margin-bottom:6px;">ℹ️ Treatment Info</h4>
                <p style="color:var(--text-light);font-size:.88rem;">Detailed treatment info not available yet for this disease. Please ask your local agriculture officer for help.</p>
            </div>
        `;
    }

    body.innerHTML = html;
    modal.classList.remove('hidden');
}

function closeModal() {
    document.getElementById('diseaseModal')?.classList.add('hidden');
}

// ============================================
// SETTINGS
// ============================================
function initSettings() {
    const apiInput = document.getElementById('apiUrlInput');
    const saveBtn = document.getElementById('saveApiUrlBtn');
    const confSlider = document.getElementById('confThreshold');
    const confValue = document.getElementById('confValue');
    const langSelect = document.getElementById('langSelect');
    const autoSpeakToggle = document.getElementById('autoSpeak');
    const clearBtn = document.getElementById('clearAllDataBtn');

    // Load saved values
    if (apiInput) apiInput.value = APP.apiBase;
    if (confSlider) confSlider.value = APP.confidence;
    if (confValue) confValue.textContent = `${APP.confidence}%`;
    if (langSelect) langSelect.value = APP.language;
    if (autoSpeakToggle) autoSpeakToggle.checked = APP.autoSpeak;

    // Save API URL
    if (saveBtn) {
        saveBtn.addEventListener('click', async () => {
            const url = apiInput?.value.trim().replace(/\/+$/, '') || defaultApiBase();
            APP.apiBase = url;
            localStorage.setItem('agrivision_api_url', url);

            saveBtn.disabled = true;
            saveBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Testing...';
            try {
                const res = await fetch(`${url}/api/v1/health`, { signal: AbortSignal.timeout(5000) });
                if (res.ok) {
                    saveBtn.innerHTML = '<i class="fas fa-check"></i> Connected!';
                    saveBtn.classList.remove('btn-outline');
                    saveBtn.classList.add('btn-primary');
                    showToast('✅ Connected to server!');
                } else {
                    throw new Error();
                }
            } catch {
                saveBtn.innerHTML = '<i class="fas fa-times"></i> Failed';
                saveBtn.classList.remove('btn-outline');
                saveBtn.classList.add('btn-danger');
                showToast('❌ Could not connect to server.');
            }
            saveBtn.disabled = false;
            setTimeout(() => {
                saveBtn.innerHTML = '<i class="fas fa-save"></i> Save & Test';
                saveBtn.classList.remove('btn-primary', 'btn-danger');
                saveBtn.classList.add('btn-outline');
            }, 2500);
        });
    }

    // Confidence slider
    if (confSlider) {
        confSlider.addEventListener('input', () => {
            APP.confidence = parseInt(confSlider.value, 10);
            if (confValue) confValue.textContent = `${APP.confidence}%`;
            localStorage.setItem('agrivision_confidence', APP.confidence.toString());
        });
    }

    // Language
    if (langSelect) {
        langSelect.addEventListener('change', () => {
            APP.language = langSelect.value;
            localStorage.setItem('agrivision_language', APP.language);
            showToast(`🌐 Language set to ${langSelect.options[langSelect.selectedIndex].text}`);
        });
    }

    // Auto-speak toggle
    if (autoSpeakToggle) {
        autoSpeakToggle.addEventListener('change', () => {
            APP.autoSpeak = autoSpeakToggle.checked;
            localStorage.setItem('agrivision_autospeak', APP.autoSpeak.toString());
            showToast(APP.autoSpeak ? '🔊 Auto read-aloud turned ON' : '🔇 Auto read-aloud turned OFF');
        });
    }

    // Clear all data
    if (clearBtn) {
        clearBtn.addEventListener('click', () => {
            if (confirm('Are you sure? This will delete all your scan history and settings.')) {
                APP.scanHistory = [];
                APP.chatHistory = [];
                localStorage.removeItem('agrivision_history');
                localStorage.removeItem('agrivision_api_url');
                localStorage.removeItem('agrivision_confidence');
                localStorage.removeItem('agrivision_language');
                localStorage.removeItem('agrivision_autospeak');
                updateScanCountStat();
                renderHistory();
                showToast('🗑️ All data cleared.');
                if (apiInput) apiInput.value = defaultApiBase();
                if (confSlider) confSlider.value = DEFAULT_CONFIDENCE;
                if (confValue) confValue.textContent = `${DEFAULT_CONFIDENCE}%`;
                if (langSelect) langSelect.value = 'en';
                if (autoSpeakToggle) autoSpeakToggle.checked = false;
                APP.apiBase = defaultApiBase();
                APP.confidence = DEFAULT_CONFIDENCE;
                APP.language = 'en';
                APP.autoSpeak = false;
            }
        });
    }
}

// ============================================
// ABOUT PAGE
// ============================================
function initAbout() {
    // No system status to load in the farmer-friendly version
    // The about page is now static and warm
}

// ============================================
// LOADING OVERLAY
// ============================================
function showLoading(text = 'Processing...') {
    const overlay = document.getElementById('loadingOverlay');
    const loadingText = document.getElementById('loadingText');
    if (loadingText) loadingText.textContent = text;
    if (overlay) overlay.classList.remove('hidden');
}

function hideLoading() {
    document.getElementById('loadingOverlay')?.classList.add('hidden');
}

// ============================================
// TOAST NOTIFICATIONS
// ============================================
function showToast(message, duration = 3000) {
    document.querySelector('.toast')?.remove();

    const toast = document.createElement('div');
    toast.className = 'toast';
    toast.textContent = message;
    toast.style.cssText = `
        position: fixed; bottom: 24px; left: 50%; transform: translateX(-50%);
        background: var(--sidebar-bg); color: #fff; padding: 12px 24px;
        border-radius: 10px; font-size: .88rem; font-weight: 500;
        box-shadow: 0 4px 12px rgba(0,0,0,.15); z-index: 3000;
        animation: fadeIn .2s ease;
    `;
    document.body.appendChild(toast);
    setTimeout(() => {
        toast.style.opacity = '0';
        toast.style.transition = 'opacity .3s ease';
        setTimeout(() => toast.remove(), 300);
    }, duration);
}
