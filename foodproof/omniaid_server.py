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
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OmniAID 실험 모델</title><style>
:root{--ink:#182236;--muted:#68758b;--line:#e4e9f2;--blue:#4057dd;--bg:#f5f7fc;--paper:white}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 90% 0,#e7ebff,transparent 36%),var(--bg);color:var(--ink);font:15px/1.55 Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{max-width:980px;margin:auto;padding:32px 20px 50px}.brand{font-size:14px;font-weight:750;color:var(--blue);letter-spacing:.4px;margin-bottom:32px}.title{font-size:clamp(26px,4vw,38px);line-height:1.2;letter-spacing:-1px;margin:0 0 10px}.sub{color:var(--muted);margin:0 0 26px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}.card{background:var(--paper);border:1px solid var(--line);border-radius:18px;padding:22px;box-shadow:0 14px 40px #23325b0c}.drop{min-height:270px;border:1px dashed #bfc9dc;border-radius:13px;background:#fafbff;display:grid;place-items:center;text-align:center;padding:18px}.drop input{max-width:100%;margin-top:16px}.btn{border:0;border-radius:9px;background:var(--blue);color:white;font-weight:700;padding:12px 18px;cursor:pointer;margin-top:14px}.btn:disabled{opacity:.5;cursor:wait}.preview{max-width:100%;max-height:330px;object-fit:contain;display:none;margin:10px auto}.notice{margin-top:18px;padding:13px 15px;background:#fff7df;border:1px solid #f1dfaa;border-radius:11px;color:#735c1c;font-size:13px}.result{display:none}.label{font-size:24px;font-weight:780;letter-spacing:-.5px;margin:8px 0}.score{font-variant-numeric:tabular-nums;color:#4057dd;font-size:34px;font-weight:750}.caption{font-size:12px;color:var(--muted)}.error{color:#b42338;min-height:24px;margin-top:12px}.meta{font-size:12px;color:var(--muted);word-break:break-word}.bar{height:9px;background:#edf0f6;border-radius:9px;overflow:hidden;margin:13px 0}.bar i{display:block;height:100%;background:linear-gradient(90deg,#7385ff,#4057dd);width:0}.hidden{display:none}@media(max-width:720px){main{padding:22px 14px}.grid{grid-template-columns:1fr}.card{padding:17px}}
</style></head><body><main>
<div class="brand">LOCAL MODEL DEMO · OMNIAID v2</div>
<h1 class="title">AI 이미지 분류 실험</h1><p class="sub">학습된 OmniAID 체크포인트를 로컬에서 실행합니다.</p>
<div class="grid"><section class="card"><h2>이미지 선택</h2><div class="drop"><div><strong>분석할 JPG, PNG 또는 WebP를 선택하세요</strong><br><input id="file" type="file" accept="image/jpeg,image/png,image/webp"><img id="preview" class="preview" alt="업로드 미리보기"><br><button id="go" class="btn" disabled>분석</button></div></div><div id="error" class="error"></div></section>
<section id="result" class="card result"><div class="caption">예측 라벨</div><div id="label" class="label"></div><div class="caption">미보정 AI 점수 · 확률로 해석하지 마세요</div><div id="score" class="score"></div><div class="bar"><i id="bar"></i></div><div id="threshold" class="caption"></div><hr style="border:0;border-top:1px solid var(--line);margin:18px 0"><div id="meta" class="meta"></div></section></div>
<div class="notice"><strong>실험 범위:</strong> OmniAID v2를 CIFAKE와 AI Detector Arena v0.1로 미세조정한 실험용 모델입니다. Gemini/GPT 생성 결과는 별도 데이터에서 일부 평가했지만, 현재 입력 사진이 진짜인지 또는 고객이 사기 의도가 있는지 확정하지 않습니다. 점수는 검토 참고 정보로만 사용하세요. 이 버전은 의심 영역을 표시하지 않습니다.</div>
</main><script>
const f=document.querySelector('#file'),go=document.querySelector('#go'),err=document.querySelector('#error'),preview=document.querySelector('#preview');
f.addEventListener('change',()=>{const x=f.files[0];if(!x)return;preview.src=URL.createObjectURL(x);preview.style.display='block';go.disabled=false;err.textContent=''});
go.addEventListener('click',async()=>{go.disabled=true;go.textContent='분석 중…';err.textContent='';try{const fd=new FormData();fd.append('file',f.files[0]);const r=await fetch('/api/analyze',{method:'POST',body:fd});const d=await r.json();if(!r.ok)throw Error(d.error||'분석 실패');document.querySelector('#result').style.display='block';document.querySelector('#label').textContent=d.result.label;document.querySelector('#score').textContent=Number(d.result.ai_score).toFixed(4);document.querySelector('#bar').style.width=(100*Math.max(0,Math.min(1,d.result.ai_score)))+'%';document.querySelector('#threshold').textContent='시연용 기준 '+Number(d.result.threshold).toFixed(2)+' · '+d.result.score_type;document.querySelector('#meta').textContent='모델 '+d.result.model_version+' · '+d.result.inference_ms.toFixed(0)+' ms · SHA-256 '+d.result.input_sha256;}catch(e){err.textContent=e.message}finally{go.disabled=false;go.textContent='분석'}});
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
            result = {
                "label": "AI 생성 의심" if score >= THRESHOLD else "AI 생성 신호 뚜렷하지 않음",
                "ai_score": score,
                "score_type": "미보정 OmniAID 점수; 실제 조작 확률 아님",
                "threshold": THRESHOLD,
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
