"""Local demo server for the adapted OmniAID model.

Run with the OmniAID venv and an unused GPU, for example:
  CUDA_VISIBLE_DEVICES=3 PORT=8082 python -m foodproof.omniaid_server
"""
from __future__ import annotations

import io
import json
import os
import threading
import time
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms

from scripts.run_omniaid import STD, config as model_config, load_model, MEAN

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = Path(os.environ.get(
    "OMNIAID_CHECKPOINT",
    ROOT / "outputs/omniaid_release/omniaid_v2_arena_adapter.pt",
))
os.environ.setdefault("OMNIAID_BASE_CHECKPOINT", str(ROOT / "outputs/pretrained/omniaid_v2/ckpt/checkpoint_omniaid_v2.pth"))
HOST = os.environ.get("OMNIAID_HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8082"))
MAX_BYTES = 20 * 1024 * 1024
THRESHOLD = float(os.environ.get("OMNIAID_THRESHOLD", "0.4323500096797943"))
MODEL_VERSION = os.environ.get(
    "OMNIAID_MODEL_VERSION",
    "OmniAID v2 CIFAKE + AI Detector Arena v0.1 router/head fine-tune",
)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.enabled = False  # required by the Titan Xp OmniAID experiment
torch.backends.cuda.matmul.allow_tf32 = False

TF = transforms.Compose([
    transforms.Resize((336, 336), interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
INFER_LOCK = threading.Lock()
MODEL, LOAD_INFO = None, None

HTML = r'''<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="theme-color" content="#f5f7fb"><title>배달 환불 증빙 사진의 AI 조작 판별 서비스 | Frame</title>
<style>
:root{--ink:#172033;--muted:#6e7789;--line:#e7eaf0;--paper:#fff;--bg:#f5f7fb;--blue:#4357e8;--blue-dark:#3548d4;--shadow:0 18px 55px rgba(27,39,79,.08)}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 88% 0%,#e9edff 0,transparent 36%),var(--bg);color:var(--ink);font:15px/1.5 Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Noto Sans KR",sans-serif;min-height:100vh}
.shell{max-width:1120px;margin:0 auto;padding:28px 28px 38px}.topbar{height:52px;display:flex;align-items:center;justify-content:space-between;margin-bottom:52px}.brand{display:flex;align-items:center;gap:11px;font-size:16px;font-weight:750;letter-spacing:-.3px}.brand-mark{width:34px;height:34px;border-radius:11px;background:linear-gradient(145deg,#6374ff,#394bd6);color:white;display:grid;place-items:center;box-shadow:0 7px 16px #4357e83c}.brand-mark svg{width:19px;height:19px}.local-pill{border:1px solid #dfe4ed;background:#ffffffb8;border-radius:999px;padding:7px 12px;color:#5f687a;font-size:12px;font-weight:650;display:flex;align-items:center;gap:7px}.local-pill i{width:7px;height:7px;border-radius:50%;background:#1bb887;box-shadow:0 0 0 3px #1bb88720}
.intro{margin-bottom:28px}.eyebrow{color:var(--blue);font-size:12px;font-weight:750;letter-spacing:1.15px;text-transform:uppercase;margin:0 0 10px}.intro h1{font-size:clamp(26px,3.6vw,36px);line-height:1.24;letter-spacing:-1.25px;margin:0 0 11px;font-weight:760}.intro p{margin:0;color:var(--muted);font-size:15px}
.grid{display:grid;grid-template-columns:minmax(0,1.08fr) minmax(330px,.92fr);gap:20px;align-items:stretch}.card{background:var(--paper);border:1px solid #e9ecf2;border-radius:20px;box-shadow:var(--shadow)}.upload-card{padding:25px}.card-heading{display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:19px}.card-heading h2{font-size:16px;letter-spacing:-.3px;margin:0;font-weight:730}.card-heading p{font-size:12px;color:var(--muted);margin:4px 0 0}.format{font-size:11px;color:#737d8f;background:#f4f6fa;border-radius:7px;padding:5px 8px;white-space:nowrap}
.dropzone{min-height:250px;border:1.5px dashed #d6dce8;border-radius:15px;background:linear-gradient(180deg,#fbfcff,#f8faff);display:flex;align-items:center;justify-content:center;text-align:center;overflow:hidden;transition:.18s ease;position:relative}.dropzone.drag{border-color:#6878f3;background:#f0f2ff;box-shadow:inset 0 0 0 3px #4357e80d}.empty-upload{padding:30px 20px}.upload-icon{width:50px;height:50px;display:grid;place-items:center;margin:0 auto 15px;border-radius:15px;background:#eef0ff;color:var(--blue)}.upload-icon svg{width:24px;height:24px}.empty-upload strong{display:block;font-size:14px;margin-bottom:5px}.empty-upload span{font-size:12px;color:#818a9a}.choose-btn{margin-top:17px;border:1px solid #dce1ec;background:#fff;border-radius:9px;padding:9px 14px;color:#34415b;font-size:12px;font-weight:700;cursor:pointer;transition:.15s}.choose-btn:hover{border-color:#aeb8ff;color:var(--blue)}#preview{display:none;width:100%;height:100%;max-height:390px;object-fit:contain;background:#f6f7fa}.actions{display:flex;gap:10px;margin-top:18px}.primary,.secondary{height:45px;border-radius:10px;padding:0 17px;border:0;font:inherit;font-size:13px;font-weight:700;cursor:pointer;transition:.16s}.primary{flex:1;background:var(--blue);color:#fff;box-shadow:0 6px 14px #4357e82d}.primary:hover:not(:disabled){background:var(--blue-dark);transform:translateY(-1px)}.primary:disabled{background:#c7cddd;box-shadow:none;cursor:not-allowed}.secondary{background:#f1f3f7;color:#525d70}.secondary:hover{background:#e9ecf2}.status{font-size:12px;color:var(--muted);min-height:20px;margin:12px 1px 0}.status.error{color:#c43e52}.spinner{display:inline-block;width:13px;height:13px;border:2px solid #d9def2;border-top-color:var(--blue);border-radius:50%;vertical-align:-2px;margin-right:6px;animation:spin .7s linear infinite}@keyframes spin{to{transform:rotate(360deg)}}
.result-card{padding:25px;display:flex;flex-direction:column;min-height:420px}.result-top{display:flex;justify-content:space-between;align-items:center}.result-top h2{font-size:16px;margin:0;font-weight:730}.result-icon{width:34px;height:34px;display:grid;place-items:center;border-radius:10px;background:#f2f4f8;color:#707b90}.result-icon svg{width:17px;height:17px}.result-empty{margin:auto;text-align:center;padding:25px 10px;color:#8992a3}.empty-symbol{width:62px;height:62px;margin:0 auto 16px;border-radius:20px;display:grid;place-items:center;background:#f4f6fa;color:#9aa3b2}.empty-symbol svg{width:27px;height:27px}.result-empty strong{display:block;color:#626d80;font-size:14px;font-weight:650;margin-bottom:5px}.result-empty span{font-size:12px}.result-content{display:none;margin:auto 0;width:100%;text-align:center}.decision-chip{display:inline-flex;align-items:center;justify-content:center;gap:10px;max-width:100%;border-radius:13px;padding:12px 16px;font-size:23px;line-height:1.3;text-align:center;font-weight:780;letter-spacing:-.65px;white-space:normal}.decision-chip:before{content:"";width:9px;height:9px;border-radius:50%;background:currentColor;flex:none}.decision-chip.suspicious{color:#b5473c;background:#fff0ed}.decision-chip.clear{color:#168363;background:#eaf8f3}.decision-chip.uncertain{color:#8a6714;background:#fff7df}.decision-label{font-size:10px;color:#8a93a3;font-weight:700;letter-spacing:1px;margin:27px 0 5px}.score-row{display:flex;align-items:baseline;justify-content:center;gap:10px}.score{font-size:18px;letter-spacing:-.2px;line-height:1.2;font-variant-numeric:tabular-nums;font-weight:650;color:#606b7d}.score-caption{font-size:11px;color:#98a0ae;margin:3px 0 0}.result-rule{height:1px;background:var(--line);margin:24px 0 17px}.result-foot{font-size:12px;color:#748094;line-height:1.65}.notice{margin-top:22px;border-top:1px solid var(--line);padding-top:15px;color:#7a8495;font-size:11px;line-height:1.65}.notice b{color:#606b7d;font-weight:650}.footer{margin-top:21px;text-align:center;color:#959eac;font-size:11px}.hidden{display:none!important}
@media(max-width:760px){.shell{padding:18px 16px 28px}.topbar{margin-bottom:37px}.grid{grid-template-columns:1fr;gap:14px}.upload-card,.result-card{padding:20px;border-radius:17px}.dropzone{min-height:220px}.result-card{min-height:330px}.intro{margin-bottom:21px}.footer{text-align:left}}
</style>
</head>
<body><main class="shell">
<header class="topbar"><div class="brand"><div class="brand-mark"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="m5 12 4 4L19 6"/></svg></div><span>Frame <span style="font-weight:500;color:#778196">/ 배달 사진 검토</span></span></div><div class="local-pill"><i></i> 로컬에서 안전하게 분석</div></header>
<section class="intro"><p class="eyebrow">DELIVERY PHOTO REVIEW</p><h1>배달 환불 증빙 사진의 AI 조작 판별 서비스</h1><p>사진의 AI 생성 가능성을 참고용으로 분석합니다.</p></section>
<section class="grid">
<article class="card upload-card"><div class="card-heading"><div><h2>사진 업로드</h2><p>검토할 이미지를 선택해 주세요.</p></div><span class="format">JPG · PNG · WEBP</span></div>
<div id="dropzone" class="dropzone"><div id="emptyUpload" class="empty-upload"><div class="upload-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 16V4m0 0L7.5 8.5M12 4l4.5 4.5"/><path d="M5 14v4a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2v-4"/></svg></div><strong>이미지를 끌어다 놓으세요</strong><span>또는 기기에서 파일을 선택하세요 · 최대 12MB</span><br><button id="choose" class="choose-btn" type="button">파일 선택</button></div><img id="preview" alt="업로드한 이미지 미리보기"></div>
<input id="file" class="hidden" type="file" accept="image/jpeg,image/png,image/webp"><div class="actions"><button id="analyzeBtn" class="primary" type="button" disabled>이미지 분석</button><button id="clearBtn" class="secondary" type="button">초기화</button></div><p id="status" class="status" aria-live="polite"></p></article>
<article class="card result-card"><div class="result-top"><h2>분석 결과</h2><div class="result-icon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="7"/><path d="m20 20-4-4"/></svg></div></div>
<div id="emptyResult" class="result-empty"><div class="empty-symbol"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3v3m0 12v3M3 12h3m12 0h3M5.6 5.6l2.1 2.1m8.6 8.6 2.1 2.1m0-12.8-2.1 2.1m-8.6 8.6-2.1 2.1"/><circle cx="12" cy="12" r="3"/></svg></div><strong>아직 분석 결과가 없습니다</strong><span>사진을 업로드하고 분석을 시작해 주세요.</span></div>
<div id="resultContent" class="result-content"><div id="decision" class="decision-chip"></div><p class="decision-label">AI SCORE</p><div class="score-row"><strong id="score" class="score">0.000</strong></div><p class="score-caption">미보정 모델 점수 · 확률 아님</p></div>
<div class="notice"><b>참고 정보</b> · AI 분석은 사진의 진위나 고객의 사기 여부를 확정하지 않습니다.</div></article>
</section><footer class="footer">업로드한 사진은 이 기기의 로컬 분석 서버에서 처리되며 저장되지 않습니다.</footer>
</main>
<script>
const fileInput=document.querySelector('#file'),dropzone=document.querySelector('#dropzone'),preview=document.querySelector('#preview'),emptyUpload=document.querySelector('#emptyUpload'),analyzeBtn=document.querySelector('#analyzeBtn'),statusEl=document.querySelector('#status'),emptyResult=document.querySelector('#emptyResult'),resultContent=document.querySelector('#resultContent');
let selectedFile=null,previewUrl=null;
function setFile(file){if(!file)return;if(!['image/jpeg','image/png','image/webp'].includes(file.type)){showError('JPG, PNG, WebP 파일만 지원합니다.');return}if(file.size>12*1024*1024){showError('파일 크기는 12MB 이하여야 합니다.');return}selectedFile=file;statusEl.className='status';statusEl.textContent='';analyzeBtn.disabled=false;if(previewUrl)URL.revokeObjectURL(previewUrl);previewUrl=URL.createObjectURL(file);preview.src=previewUrl;preview.style.display='block';emptyUpload.style.display='none';emptyResult.classList.remove('hidden');resultContent.style.display='none';}
function showError(message){statusEl.className='status error';statusEl.textContent=message}
document.querySelector('#choose').addEventListener('click',()=>fileInput.click());dropzone.addEventListener('click',e=>{if(e.target.closest('button'))return;if(!selectedFile)fileInput.click()});fileInput.addEventListener('change',()=>setFile(fileInput.files[0]));
for(const name of ['dragenter','dragover'])dropzone.addEventListener(name,e=>{e.preventDefault();dropzone.classList.add('drag')});for(const name of ['dragleave','drop'])dropzone.addEventListener(name,e=>{e.preventDefault();dropzone.classList.remove('drag')});dropzone.addEventListener('drop',e=>setFile(e.dataTransfer.files[0]));
analyzeBtn.addEventListener('click',async()=>{if(!selectedFile)return;analyzeBtn.disabled=true;analyzeBtn.innerHTML='<span class="spinner"></span> 분석 중';statusEl.className='status';statusEl.textContent='이미지를 분석하고 있습니다.';resultContent.style.display='none';emptyResult.classList.remove('hidden');let form=new FormData();form.append('file',selectedFile);try{const response=await fetch('/api/analyze',{method:'POST',body:form});const body=await response.json();if(!response.ok)throw new Error(body.error||'분석에 실패했습니다.');const r=body.result;const cls=r.decision==='AI 생성 의심'?'suspicious':r.decision==='AI 생성 신호 뚜렷하지 않음'?'clear':'uncertain';const chip=document.querySelector('#decision');chip.className='decision-chip '+cls;chip.textContent=r.decision;document.querySelector('#score').textContent=Number(r.ai_score).toFixed(3);emptyResult.classList.add('hidden');resultContent.style.display='block';statusEl.textContent='분석이 완료되었습니다.';}catch(e){showError('분석을 완료하지 못했습니다. '+e.message)}finally{analyzeBtn.disabled=!selectedFile;analyzeBtn.textContent='이미지 분석'}});
document.querySelector('#clearBtn').addEventListener('click',()=>{selectedFile=null;fileInput.value='';if(previewUrl)URL.revokeObjectURL(previewUrl);previewUrl=null;preview.removeAttribute('src');preview.style.display='none';emptyUpload.style.display='block';analyzeBtn.disabled=true;statusEl.className='status';statusEl.textContent='';resultContent.style.display='none';emptyResult.classList.remove('hidden')});
</script></body></html>'''


def _extract_file(content_type: str, body: bytes) -> bytes | None:
    headers = (f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n").encode("ascii", "strict")
    msg = BytesParser(policy=default).parsebytes(headers + body)
    if not msg.is_multipart():
        return None
    for part in msg.iter_parts():
        if part.get_content_disposition() == "form-data" and part.get_param(
            "name", header="content-disposition"
        ) == "file":
            return part.get_payload(decode=True)
    return None


def load() -> None:
    global MODEL, LOAD_INFO
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"OmniAID fine-tuned checkpoint missing: {CHECKPOINT}")
    if DEVICE.type != "cuda":
        raise RuntimeError("OmniAID server requires CUDA; refusing CPU/random fallback")
    MODEL, LOAD_INFO = load_model(CHECKPOINT, DEVICE)
    MODEL.eval()


class Handler(BaseHTTPRequestHandler):
    def send_bytes(self, status: int, payload: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def send_json(self, status: int, obj: dict) -> None:
        self.send_bytes(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self) -> None:
        if self.path == "/":
            return self.send_bytes(200, HTML.encode("utf-8"), "text/html; charset=utf-8")
        if self.path == "/health":
            return self.send_json(200, {"status": "ok", "model_loaded": MODEL is not None,
                "device": str(DEVICE), "checkpoint": str(CHECKPOINT), "threshold": THRESHOLD,
                "model_version": MODEL_VERSION, "load_info": LOAD_INFO})
        return self.send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if self.path != "/api/analyze":
            return self.send_json(404, {"error": "not found"})
        if MODEL is None:
            return self.send_json(503, {"error": "OmniAID 모델을 불러오지 못했습니다."})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if n < 1 or n > MAX_BYTES:
                return self.send_json(413, {"error": "이미지 파일은 20MB 이하여야 합니다."})
            payload = _extract_file(self.headers.get("Content-Type", ""), self.rfile.read(n))
            if not payload:
                return self.send_json(400, {"error": "multipart의 file 필드가 없습니다."})
            raw = Image.open(io.BytesIO(payload))
            if raw.format not in {"JPEG", "PNG", "WEBP"}:
                return self.send_json(415, {"error": "JPG, PNG, WebP만 지원합니다."})
            image = ImageOps.exif_transpose(raw).convert("RGB")
            if min(image.size) < 16 or max(image.size) > 12000:
                return self.send_json(400, {"error": "이미지 크기는 각 변 16~12000px이어야 합니다."})
        except (UnidentifiedImageError, OSError, ValueError, UnicodeError):
            return self.send_json(400, {"error": "손상되었거나 지원하지 않는 이미지입니다."})

        try:
            tensor = TF(image).unsqueeze(0).to(DEVICE)
            t0 = time.perf_counter()
            with INFER_LOCK, torch.inference_mode():
                score = float(MODEL(tensor)["prob"].reshape(-1)[0].float().cpu())
                torch.cuda.synchronize()
            width, height = image.size
            quality_ok = min(width, height) >= 160 and max(width, height) / min(width, height) <= 3.0
            decision = "불확실" if not quality_ok else (
                "AI 생성 의심" if score >= THRESHOLD else "AI 생성 신호 뚜렷하지 않음"
            )
            result = {
                "decision": decision,
                "label": decision,
                "ai_score": score,
                "score_type": "미보정 OmniAID 점수; 실제 조작 확률 아님",
                "threshold": THRESHOLD,
                "quality_ok": quality_ok,
                "model_version": f"{MODEL_VERSION}, epoch {LOAD_INFO.get('checkpoint_epoch')}",
                "checkpoint_keys_loaded": LOAD_INFO.get("loaded_keys"),
                "input_sha256": __import__("hashlib").sha256(payload).hexdigest(),
                "inference_ms": (time.perf_counter() - t0) * 1000,
                "notice": "실험용 점수입니다. 사진의 진위, 조작 의도, 환불 적정성을 확정하지 않으며 담당자 검토를 돕는 참고 정보입니다.",
            }
            return self.send_json(200, {"result": result})
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            return self.send_json(503, {"error": "GPU 메모리가 부족합니다."})
        except Exception as e:
            return self.send_json(500, {"error": f"분석 실패: {e}"})

    def log_message(self, fmt: str, *args) -> None:
        print(f"[omniaid-http] {fmt % args}", flush=True)


def main() -> None:
    load()  # fail closed if the fine-tuned checkpoint cannot be loaded strictly
    print(f"OmniAID demo at http://{HOST}:{PORT} on {DEVICE}; threshold={THRESHOLD}; model={MODEL_VERSION}; checkpoint epoch {LOAD_INFO.get('checkpoint_epoch')}", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
