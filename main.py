import io
import time
from fastapi import FastAPI, UploadFile, File, Form, Query
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image
import uvicorn
from pipeline import ProductDefectPipeline

# Khởi tạo ứng dụng FastAPI
app = FastAPI(
    title="Product Condition & Defect AI Scanner",
    description="Hệ thống AI quét bề mặt sản phẩm, tự động tách nền và đánh giá tình trạng đã qua sử dụng.",
    version="2.0.0"
)

# Khởi tạo Pipeline AI tích hợp (YOLO + RemBG + Condition Grading)
pipeline = ProductDefectPipeline(weights_path="weights.pt")


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "Product Condition & Defect AI Scanner",
        "engine": pipeline.engine_name,
        "models": {
            "defect_detector": f"{pipeline.engine_name} ({pipeline.weights_path})",
            "bg_remover_fast": "u2netp",
            "bg_remover_quality": "u2net"
        }
    }


@app.post("/predict")
async def predict_image(
    file: UploadFile = File(...),
    mode: str = Form("fast", description="Chế độ tách nền: 'fast' (nhanh cho webcam) hoặc 'quality' (chính xác cao)"),
    conf_threshold: float = Form(0.25, description="Ngưỡng tin cậy của YOLO (0.1 - 0.9)"),
    remove_bg: bool = Form(True, description="Bật/Tắt chế độ tách phông nền loại bỏ vật thể xung quanh")
):
    """
    API dự đoán khuyết tật và đánh giá tình trạng sản phẩm:
    - Tự động tách phông nền, loại bỏ mặt bàn và các vật thể ngoại lai.
    - Quét bề mặt sản phẩm để tìm vết xước, cấn móp.
    - Tính toán tỉ lệ tổn hại và xếp hạng tình trạng (Grade S, A, B, C).
    - Trả về JSON chi tiết kèm ảnh Base64 đã trực quan hóa viền sản phẩm và vết lỗi.
    """
    try:
        # 1. Đọc dữ liệu ảnh từ người dùng gửi lên
        image_bytes = await file.read()
        if not image_bytes:
            return JSONResponse(status_code=400, content={"status": "error", "message": "File ảnh rỗng"})

        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        # 2. Xử lý qua pipeline
        result = pipeline.process(
            pil_image=pil_image,
            mode=mode if mode in ["fast", "quality"] else "fast",
            conf_threshold=float(conf_threshold),
            remove_bg=bool(remove_bg)
        )

        return result

    except Exception as e:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})


@app.get("/", response_class=HTMLResponse)
def index_page():
    """Giao diện Web tương tác trực quan hỗ trợ cả Webcam và Tải ảnh điện thoại."""
    return """<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Product Condition Scanner | Quét Bề Mặt & Đánh Giá Sản Phẩm</title>
    <style>
        :root {
            --bg-primary: #0f172a;
            --bg-secondary: #1e293b;
            --bg-card: #182234;
            --accent: #38bdf8;
            --accent-glow: rgba(56, 189, 248, 0.25);
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
            --border: #334155;
            --grade-s: #10b981;
            --grade-a: #06b6d4;
            --grade-b: #f59e0b;
            --grade-c: #ef4444;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        }

        body {
            background-color: var(--bg-primary);
            color: var(--text-main);
            min-height: 100vh;
            padding: 20px;
            display: flex;
            flex-direction: column;
            align-items: center;
        }

        .container {
            width: 100%;
            max-width: 1200px;
            display: flex;
            flex-direction: column;
            gap: 20px;
        }

        header {
            text-align: center;
            padding: 10px 0 20px;
            border-bottom: 1px solid var(--border);
        }

        header h1 {
            font-size: 1.8rem;
            font-weight: 700;
            background: linear-gradient(135deg, #38bdf8, #818cf8);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 6px;
        }

        header p {
            color: var(--text-muted);
            font-size: 0.95rem;
        }

        .badge-tag {
            display: inline-block;
            background: rgba(56, 189, 248, 0.15);
            color: var(--accent);
            padding: 3px 10px;
            border-radius: 12px;
            font-size: 0.8rem;
            margin-top: 6px;
            border: 1px solid rgba(56, 189, 248, 0.3);
        }

        /* Controls Section */
        .controls-card {
            background: var(--bg-secondary);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 16px 20px;
            display: flex;
            flex-wrap: wrap;
            gap: 16px;
            justify-content: space-between;
            align-items: center;
        }

        .control-group {
            display: flex;
            align-items: center;
            gap: 10px;
            font-size: 0.9rem;
        }

        label {
            color: var(--text-muted);
            font-weight: 500;
        }

        select, input[type="range"] {
            background: var(--bg-primary);
            color: var(--text-main);
            border: 1px solid var(--border);
            padding: 6px 12px;
            border-radius: 6px;
            outline: none;
            cursor: pointer;
        }

        .switch-container {
            display: flex;
            align-items: center;
            gap: 8px;
            cursor: pointer;
        }

        .switch-container input {
            cursor: pointer;
            width: 18px;
            height: 18px;
            accent-color: var(--accent);
        }

        /* Main Workspace Grid */
        .grid-workspace {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
        }

        @media (max-width: 900px) {
            .grid-workspace {
                grid-template-columns: 1fr;
            }
        }

        .card {
            background: var(--bg-secondary);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 18px;
            display: flex;
            flex-direction: column;
            gap: 14px;
        }

        .card-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-weight: 600;
            font-size: 1.05rem;
            border-bottom: 1px solid rgba(255,255,255,0.06);
            padding-bottom: 10px;
        }

        /* Input Source Tabs */
        .input-tabs {
            display: flex;
            gap: 8px;
            background: var(--bg-primary);
            padding: 4px;
            border-radius: 8px;
        }

        .tab-btn {
            flex: 1;
            padding: 8px 12px;
            background: transparent;
            color: var(--text-muted);
            border: none;
            border-radius: 6px;
            cursor: pointer;
            font-size: 0.85rem;
            font-weight: 600;
            transition: all 0.2s;
        }

        .tab-btn.active {
            background: var(--bg-secondary);
            color: var(--text-main);
            box-shadow: 0 2px 4px rgba(0,0,0,0.2);
        }

        /* Media Display Area */
        .media-box {
            position: relative;
            width: 100%;
            height: 380px;
            background: #090d16;
            border-radius: 8px;
            overflow: hidden;
            display: flex;
            align-items: center;
            justify-content: center;
            border: 1px dashed var(--border);
        }

        video, img {
            width: 100%;
            height: 100%;
            object-fit: contain;
        }

        .drop-zone {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            gap: 10px;
            color: var(--text-muted);
            cursor: pointer;
            width: 100%;
            height: 100%;
            padding: 20px;
            text-align: center;
        }

        .drop-zone:hover {
            background: rgba(56, 189, 248, 0.04);
            border-color: var(--accent);
        }

        .drop-zone svg {
            width: 44px;
            height: 44px;
            stroke: var(--accent);
        }

        /* Action Buttons */
        .btn-group {
            display: flex;
            gap: 10px;
        }

        .btn {
            flex: 1;
            padding: 12px 18px;
            border: none;
            border-radius: 8px;
            font-size: 0.95rem;
            font-weight: 600;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 8px;
            transition: all 0.2s;
        }

        .btn-primary {
            background: linear-gradient(135deg, #0284c7, #2563eb);
            color: white;
            box-shadow: 0 4px 12px rgba(37, 99, 235, 0.3);
        }

        .btn-primary:hover:not(:disabled) {
            transform: translateY(-1px);
            box-shadow: 0 6px 16px rgba(37, 99, 235, 0.4);
        }

        .btn-secondary {
            background: var(--bg-primary);
            color: var(--text-main);
            border: 1px solid var(--border);
        }

        .btn:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }

        /* Result View Section */
        .result-view-tabs {
            display: flex;
            gap: 6px;
        }

        .sub-tab-btn {
            padding: 4px 10px;
            font-size: 0.78rem;
            border-radius: 4px;
            background: var(--bg-primary);
            border: 1px solid var(--border);
            color: var(--text-muted);
            cursor: pointer;
        }

        .sub-tab-btn.active {
            background: var(--accent);
            color: #0f172a;
            border-color: var(--accent);
            font-weight: 600;
        }

        /* Evaluation Score Card */
        .eval-panel {
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 14px;
            display: flex;
            flex-direction: column;
            gap: 12px;
        }

        .eval-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
        }

        .grade-badge {
            font-size: 1.5rem;
            font-weight: 800;
            padding: 4px 14px;
            border-radius: 6px;
            letter-spacing: 0.5px;
            display: inline-block;
        }

        .grade-S { background: rgba(16, 185, 129, 0.2); color: var(--grade-s); border: 1px solid var(--grade-s); }
        .grade-A { background: rgba(6, 182, 212, 0.2); color: var(--grade-a); border: 1px solid var(--grade-a); }
        .grade-B { background: rgba(245, 158, 11, 0.2); color: var(--grade-b); border: 1px solid var(--grade-b); }
        .grade-C { background: rgba(239, 68, 68, 0.2); color: var(--grade-c); border: 1px solid var(--grade-c); }
        .grade-NA { background: rgba(148, 163, 184, 0.2); color: #cbd5e1; border: 1px solid #64748b; }

        .eval-score {
            font-size: 1.3rem;
            font-weight: 700;
            color: var(--text-main);
        }

        .stats-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 8px;
            text-align: center;
        }

        .stat-item {
            background: rgba(0,0,0,0.25);
            padding: 8px 4px;
            border-radius: 6px;
            border: 1px solid rgba(255,255,255,0.04);
        }

        .stat-value {
            font-size: 1.05rem;
            font-weight: 700;
            color: var(--accent);
        }

        .stat-label {
            font-size: 0.72rem;
            color: var(--text-muted);
            margin-top: 2px;
        }

        .eval-desc {
            font-size: 0.88rem;
            color: #cbd5e1;
            line-height: 1.4;
            background: rgba(0,0,0,0.15);
            padding: 10px;
            border-radius: 6px;
            border-left: 3px solid var(--accent);
        }

        /* Loading Spinner */
        .spinner-overlay {
            position: absolute;
            inset: 0;
            background: rgba(15, 23, 42, 0.85);
            display: none;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            gap: 12px;
            z-index: 10;
        }

        .spinner {
            width: 38px;
            height: 38px;
            border: 3px solid var(--border);
            border-top: 3px solid var(--accent);
            border-radius: 50%;
            animation: spin 0.8s linear infinite;
        }

        @keyframes spin {
            to { transform: rotate(360deg); }
        }
    </style>
</head>
<body>

<div class="container">
    <header>
        <h1>Quét Bề Mặt & Đánh Giá Tình Trạng Sản Phẩm</h1>
        <p>Hệ thống AI tự động tách nền loại bỏ môi trường xung quanh, chỉ quét bề mặt thiết bị (Điện thoại, Bàn phím,...)</p>
        <span class="badge-tag">Pipeline: RemBG Auto-Segmentation + YOLO Defect Detector + Quality Grading</span>
    </header>

    <!-- Controls Bar -->
    <div class="controls-card">
        <div class="control-group">
            <label>Độ tin cậy (Confidence):</label>
            <input type="range" id="confSlider" min="0.1" max="0.8" step="0.05" value="0.25" oninput="document.getElementById('confVal').innerText = this.value">
            <span id="confVal" style="font-weight:600; color:var(--accent);">0.25</span>
        </div>

        <div class="control-group">
            <label>Chế độ tách nền:</label>
            <select id="modeSelect">
                <option value="fast" selected>Nhanh (u2netp - Khuyên dùng cho Webcam)</option>
                <option value="quality">Chính xác cao (u2net - Khuyên dùng cho ảnh điện thoại)</option>
            </select>
        </div>

        <div class="switch-container">
            <input type="checkbox" id="removeBgCheck" checked>
            <label for="removeBgCheck" style="cursor:pointer;">Tách nền sản phẩm (Khử nhiễu nền)</label>
        </div>
    </div>

    <!-- Workspace Grid -->
    <div class="grid-workspace">
        <!-- Left: Input Device / Photo -->
        <div class="card">
            <div class="card-header">
                <span>Nguồn Thu Ảnh</span>
                <div class="input-tabs">
                    <button class="tab-btn active" id="tabUpload" onclick="switchInput('upload')">Tải Ảnh / Chụp</button>
                    <button class="tab-btn" id="tabWebcam" onclick="switchInput('webcam')">Webcam Trực Tiếp</button>
                </div>
            </div>

            <!-- Upload Zone -->
            <div id="uploadView" class="media-box">
                <div class="drop-zone" onclick="document.getElementById('fileInput').click()">
                    <svg viewBox="0 0 24 24" fill="none" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
                        <polyline points="17 8 12 3 7 8"></polyline>
                        <line x1="12" y1="3" x2="12" y2="15"></line>
                    </svg>
                    <p><strong>Bấm để chọn ảnh</strong> hoặc kéo thả ảnh vào đây</p>
                    <span style="font-size:0.8rem; color:#64748b;">Hỗ trợ ảnh chụp điện thoại (JPG, PNG)</span>
                </div>
                <input type="file" id="fileInput" accept="image/*" style="display:none;" onchange="handleFileSelect(event)">
                <img id="previewUploadImg" style="display:none;" alt="Preview">
            </div>

            <!-- Webcam Zone -->
            <div id="webcamView" class="media-box" style="display:none;">
                <video id="webcamVideo" autoplay playsinline></video>
            </div>

            <!-- Action Buttons -->
            <div class="btn-group">
                <button class="btn btn-primary" id="btnScan" onclick="executeScan()">
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="8" x2="12" y2="12"></line><line x1="12" y1="16" x2="12.01" y2="16"></line></svg>
                    Bắt Đầu Quét & Đánh Giá
                </button>
                <button class="btn btn-secondary" id="btnReset" onclick="resetInput()">Làm Mới</button>
            </div>
        </div>

        <!-- Right: Results & Condition Grading -->
        <div class="card" style="position:relative;">
            <div class="spinner-overlay" id="loadingOverlay">
                <div class="spinner"></div>
                <div style="font-size:0.95rem; font-weight:600; color:var(--text-main);">Đang tách nền & quét bề mặt...</div>
                <div style="font-size:0.8rem; color:var(--text-muted);">Đang loại trừ các vật thể xung quanh</div>
            </div>

            <div class="card-header">
                <span>Kết Quả Phân Tích & Đánh Giá</span>
                <div class="result-view-tabs" id="viewTabs" style="display:none;">
                    <button class="sub-tab-btn active" onclick="switchResultView('result')">Ảnh Phát Hiện Lỗi</button>
                    <button class="sub-tab-btn" onclick="switchResultView('segmented')">Ảnh Đã Tách Nền</button>
                </div>
            </div>

            <!-- Output Display -->
            <div class="media-box">
                <img id="resultImg" style="display:none;" alt="Result">
                <div id="emptyResultPlaceholder" style="color:var(--text-muted); text-align:center; padding:20px;">
                    <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="#475569" stroke-width="1.5" style="margin-bottom:8px;"><rect x="3" y="3" width="18" height="18" rx="2" ry="2"></rect><circle cx="8.5" cy="8.5" r="1.5"></circle><polyline points="21 15 16 10 5 21"></polyline></svg>
                    <p>Chưa có dữ liệu quét.</p>
                    <span style="font-size:0.8rem;">Hãy tải ảnh hoặc dùng Webcam và bấm nút "Bắt Đầu Quét".</span>
                </div>
            </div>

            <!-- Grade & Metrics Panel -->
            <div class="eval-panel" id="evalPanel" style="display:none;">
                <div class="eval-header">
                    <div>
                        <div id="gradeBadge" class="grade-badge grade-S">GRADE S</div>
                        <div id="gradeLabel" style="font-size:0.9rem; font-weight:600; margin-top:4px; color:#e2e8f0;">Như Mới (Like New 99%)</div>
                    </div>
                    <div style="text-align:right;">
                        <div style="font-size:0.8rem; color:var(--text-muted);">Độ mới ước tính</div>
                        <div class="eval-score" id="conditionScore">99.0%</div>
                    </div>
                </div>

                <div class="stats-grid">
                    <div class="stat-item">
                        <div class="stat-value" id="valDefectCount">0</div>
                        <div class="stat-label">Vết Xước</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-value" id="valDamageRatio">0%</div>
                        <div class="stat-label">Tổn Hại Mặt</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-value" id="valSurfaceArea">0%</div>
                        <div class="stat-label">Diện Tích Vật</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-value" id="valScanTime">0ms</div>
                        <div class="stat-label">Thời Gian</div>
                    </div>
                </div>

                <div class="eval-desc" id="evalSummary">
                    Bề mặt gần như hoàn hảo, không có dấu hiệu trầy xước.
                </div>
            </div>
        </div>
    </div>
</div>

<script>
    let currentInputMode = 'upload';
    let selectedFileBlob = null;
    let webcamStream = null;
    let lastResultData = null;

    // Chuyển đổi giữa Webcam và Upload file
    async function switchInput(mode) {
        currentInputMode = mode;
        const tabUpload = document.getElementById('tabUpload');
        const tabWebcam = document.getElementById('tabWebcam');
        const uploadView = document.getElementById('uploadView');
        const webcamView = document.getElementById('webcamView');

        if (mode === 'upload') {
            tabUpload.classList.add('active');
            tabWebcam.classList.remove('active');
            uploadView.style.display = 'flex';
            webcamView.style.display = 'none';
            stopWebcam();
        } else {
            tabUpload.classList.remove('active');
            tabWebcam.classList.add('active');
            uploadView.style.display = 'none';
            webcamView.style.display = 'flex';
            await startWebcam();
        }
    }

    async function startWebcam() {
        try {
            const video = document.getElementById('webcamVideo');
            webcamStream = await navigator.mediaDevices.getUserMedia({
                video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "environment" }
            });
            video.srcObject = webcamStream;
        } catch (err) {
            alert("Không thể truy cập Webcam: " + err.message);
            switchInput('upload');
        }
    }

    function stopWebcam() {
        if (webcamStream) {
            webcamStream.getTracks().forEach(track => track.stop());
            webcamStream = null;
        }
    }

    function handleFileSelect(e) {
        const file = e.target.files[0];
        if (file) {
            selectedFileBlob = file;
            const preview = document.getElementById('previewUploadImg');
            preview.src = URL.createObjectURL(file);
            preview.style.display = 'block';
            document.querySelector('.drop-zone').style.display = 'none';
        }
    }

    function resetInput() {
        selectedFileBlob = null;
        document.getElementById('fileInput').value = '';
        document.getElementById('previewUploadImg').style.display = 'none';
        document.querySelector('.drop-zone').style.display = 'flex';
        document.getElementById('resultImg').style.display = 'none';
        document.getElementById('emptyResultPlaceholder').style.display = 'block';
        document.getElementById('evalPanel').style.display = 'none';
        document.getElementById('viewTabs').style.display = 'none';
    }

    // Chuyển tab xem ảnh kết quả hoặc ảnh tách nền
    function switchResultView(type) {
        const btns = document.querySelectorAll('.sub-tab-btn');
        btns[0].classList.toggle('active', type === 'result');
        btns[1].classList.toggle('active', type === 'segmented');

        if (!lastResultData) return;
        const resultImg = document.getElementById('resultImg');
        if (type === 'result') {
            resultImg.src = lastResultData.visualizations.result_image;
        } else {
            resultImg.src = lastResultData.visualizations.segmented_image;
        }
    }

    // Chụp frame từ Webcam
    function captureWebcamFrame() {
        return new Promise((resolve) => {
            const video = document.getElementById('webcamVideo');
            const canvas = document.createElement('canvas');
            canvas.width = video.videoWidth || 640;
            canvas.height = video.videoHeight || 480;
            const ctx = canvas.getContext('2d');
            ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
            canvas.toBlob((blob) => resolve(blob), 'image/jpeg', 0.9);
        });
    }

    // Thực thi quét AI
    async function executeScan() {
        let blobToSend = null;

        if (currentInputMode === 'upload') {
            if (!selectedFileBlob) {
                alert("Vui lòng chọn hoặc kéo thả một file ảnh trước khi quét.");
                return;
            }
            blobToSend = selectedFileBlob;
        } else {
            if (!webcamStream) {
                alert("Webcam chưa sẵn sàng.");
                return;
            }
            blobToSend = await captureWebcamFrame();
        }

        const overlay = document.getElementById('loadingOverlay');
        const btnScan = document.getElementById('btnScan');
        overlay.style.display = 'flex';
        btnScan.disabled = true;

        try {
            const formData = new FormData();
            formData.append('file', blobToSend, 'capture.jpg');
            formData.append('mode', document.getElementById('modeSelect').value);
            formData.append('conf_threshold', document.getElementById('confSlider').value);
            formData.append('remove_bg', document.getElementById('removeBgCheck').checked);

            const res = await fetch('/predict', {
                method: 'POST',
                body: formData
            });

            if (!res.ok) {
                const err = await res.json();
                throw new Error(err.message || 'Lỗi server');
            }

            const data = await res.json();
            lastResultData = data;
            renderResults(data);

        } catch (err) {
            alert("Lỗi quét ảnh: " + err.message);
        } finally {
            overlay.style.display = 'none';
            btnScan.disabled = false;
        }
    }

    function renderResults(data) {
        document.getElementById('emptyResultPlaceholder').style.display = 'none';
        const resultImg = document.getElementById('resultImg');
        resultImg.src = data.visualizations.result_image;
        resultImg.style.display = 'block';

        document.getElementById('viewTabs').style.display = 'flex';
        document.getElementById('evalPanel').style.display = 'flex';

        const evalData = data.condition_evaluation;
        const gradeBadge = document.getElementById('gradeBadge');
        gradeBadge.className = 'grade-badge grade-' + (evalData.grade || 'NA');
        gradeBadge.innerText = 'GRADE ' + (evalData.grade || 'N/A');

        document.getElementById('gradeLabel').innerText = evalData.label || '';
        document.getElementById('conditionScore').innerText = (evalData.condition_score || 0) + '%';
        document.getElementById('evalSummary').innerText = evalData.summary || '';

        document.getElementById('valDefectCount').innerText = data.defect_count || 0;
        document.getElementById('valDamageRatio').innerText = (evalData.damage_percentage || 0) + '%';
        document.getElementById('valSurfaceArea').innerText = (data.product_info.surface_coverage_percent || 0) + '%';
        document.getElementById('valScanTime').innerText = (data.timings_ms.total || 0) + 'ms';
    }
</script>

</body>
</html>
"""


if __name__ == "__main__":
    # Chạy server tại cổng 8000
    uvicorn.run(app, host="0.0.0.0", port=8000)
