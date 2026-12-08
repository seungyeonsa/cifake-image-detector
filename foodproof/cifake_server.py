"""Local upload UI and JSON API for the CIFAKE binary classifier experiment."""
import hashlib, io, json, os, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import torch
from torchvision import transforms
from foodproof.cifake_model import SmallCNN

ROOT=Path(__file__).resolve().parents[1]
CKPT=Path(os.environ.get('CIFAKE_CHECKPOINT',ROOT/'outputs/cifake_detector_titanxp/cifake_cnn_from_scratch.pt'))
METRICS=Path(os.environ.get('CIFAKE_METRICS',ROOT/'outputs/cifake_detector_titanxp/evaluation.json'))
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.backends.cudnn.enabled=False
MODEL=None; METRIC=None; ERROR=None
TF=transforms.Compose([transforms.Resize((32,32)),transforms.ToTensor(),transforms.Normalize([.5]*3,[.5]*3)])

HTML='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>AI 생성 이미지 분류 실험</title><style>body{font:16px system-ui;max-width:860px;margin:32px auto;padding:0 18px;color:#202124}button{padding:10px 16px;margin:8px 4px;border:0;border-radius:8px;background:#294237;color:white;cursor:pointer}img{max-width:100%;max-height:480px;border:1px solid #ddd;border-radius:10px}.panel{background:#f5f4ef;padding:16px;border-radius:12px}small{color:#555}</style><h1>실제 사진 vs AI 생성 이미지 분류 실험</h1><p>CIFAKE 데이터(32×32 CIFAR-10 사진과 Stable Diffusion 1.4 이미지)로 학습한 분류기입니다. 입력은 로컬 서버에서만 처리되며 저장하거나 학습에 편입하지 않습니다.</p><input id="file" type="file" accept="image/jpeg,image/png,image/webp"><button onclick="analyze()">분석</button><button onclick="clearAll()">파일/결과 삭제</button><p id="status"></p><img id="orig"><section class="panel"><pre id="result"></pre><button id="jsonbtn" hidden onclick="download()">결과 JSON 다운로드</button><p><b>AI 분석은 참고 정보이며 사진의 진위나 고객의 사기 여부를 확정하지 않습니다.</b></p><small>“뚜렷한 조작 증거 없음”도 진짜 사진임을 보증하지 않습니다. 출력은 전체 이미지 분류이며 위치화는 제공하지 않습니다. 고해상도 실제 음식 사진 및 Gemini/GPT 계열 모델은 미평가입니다.</small></section><script>let data=null;async function analyze(){let f=document.querySelector('#file').files[0];if(!f)return;document.querySelector('#status').textContent='분석 중';document.querySelector('#orig').src=URL.createObjectURL(f);let b=new FormData();b.append('file',f);try{let r=await fetch('/api/analyze',{method:'POST',body:b});data=await r.json();if(!r.ok)throw Error(data.error||r.status);document.querySelector('#result').textContent=JSON.stringify(data.result,null,2);document.querySelector('#jsonbtn').hidden=false;document.querySelector('#status').textContent='완료'}catch(e){document.querySelector('#status').textContent='분석 불가: '+e.message}}function clearAll(){document.querySelector('#file').value='';document.querySelector('#orig').removeAttribute('src');document.querySelector('#result').textContent='';document.querySelector('#status').textContent='표시 결과 삭제 완료';data=null;document.querySelector('#jsonbtn').hidden=true}function download(){let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(data.result,null,2)],{type:'application/json'}));a.download='cifake-analysis.json';a.click()}</script></html>'''

def load():
    global MODEL,METRIC,ERROR
    try:
        if not CKPT.exists(): raise FileNotFoundError('학습 체크포인트 누락: '+str(CKPT))
        if not METRICS.exists(): raise FileNotFoundError('평가 기준 파일 누락: '+str(METRICS))
        model=SmallCNN(); ck=torch.load(CKPT,map_location='cpu',weights_only=False)
        model.load_state_dict(ck['state_dict']);MODEL=model.to(DEVICE).eval();METRIC=json.loads(METRICS.read_text())
    except Exception as e: ERROR=str(e)

class Handler(BaseHTTPRequestHandler):
    def send(self,status,obj,ctype='application/json'):
        b=obj.encode() if isinstance(obj,str) else obj;self.send_response(status);self.send_header('Content-Type',ctype);self.send_header('Content-Length',str(len(b)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(b)
    def do_GET(self):
        if self.path=='/':return self.send(200,HTML,'text/html; charset=utf-8')
        if self.path=='/health':return self.send(200,json.dumps({'status':'ok' if MODEL else 'unavailable','model_loaded':MODEL is not None,'error':ERROR,'device':str(DEVICE),'checkpoint':str(CKPT)}))
        return self.send(404,{'error':'not found'})
    def do_POST(self):
        if self.path!='/api/analyze':return self.send(404,{'error':'not found'})
        if MODEL is None:return self.send(503,json.dumps({'error':'분석 모델을 불러오지 못했습니다: '+str(ERROR)},ensure_ascii=False))
        try:
            n=int(self.headers.get('Content-Length','0'))
            if n<1 or n>12*1024*1024:return self.send(413,json.dumps({'error':'파일은 12MB 이하이어야 합니다.'},ensure_ascii=False))
            body=self.rfile.read(n);bound=self.headers.get('Content-Type','').split('boundary=')[-1].encode()
            payload=next((x.split(b'\r\n\r\n',1)[1].rsplit(b'\r\n',1)[0] for x in body.split(b'--'+bound) if b'name="file"' in x and b'\r\n\r\n' in x),None)
            if not payload:return self.send(400,json.dumps({'error':'file 필드가 없습니다.'},ensure_ascii=False))
            raw=Image.open(io.BytesIO(payload))
            if raw.format not in ('JPEG','PNG','WEBP'):return self.send(415,json.dumps({'error':'JPG, PNG, WebP만 지원합니다.'},ensure_ascii=False))
            im=ImageOps.exif_transpose(raw).convert('RGB');size=im.size
            if min(size)<64 or max(size)>12000:return self.send(400,json.dumps({'error':'각 변은 64~12000px이어야 합니다.'},ensure_ascii=False))
        except (UnidentifiedImageError,OSError,ValueError):return self.send(400,json.dumps({'error':'손상되었거나 지원하지 않는 이미지입니다.'},ensure_ascii=False))
        if torch.cuda.is_available():torch.cuda.empty_cache()
        try:
            x=TF(im).unsqueeze(0).to(DEVICE);start=time.perf_counter()
            with torch.no_grad():score=float(MODEL(x).softmax(1)[0,1].cpu())
            latency=(time.perf_counter()-start)*1000
            thresholds=METRIC['from_scratch_cnn'];lo=float(thresholds['validation_real_p75_lower']);hi=float(thresholds['validation_real_p95_upper'])
            quality=min(size)>=160 and max(size)/min(size)<=3.0
            decision='불확실' if not quality or lo<score<hi else ('AI 생성 의심' if score>=hi else 'AI 생성 신호 뚜렷하지 않음')
            result={'decision':decision,'ai_score':score,'score_type':'미보정 softmax 점수; 실제 조작 확률 아님','validation_real_score_thresholds':{'lower_p75':lo,'upper_p95':hi},'quality_ok':quality,'reasons':(['저해상도/과도한 종횡비로 판단 보류'] if not quality else []),'localization_available':False,'model_version':'cifake-smallcnn-scratch-20261207','input_sha256':hashlib.sha256(payload).hexdigest(),'input_size':size,'analyzed_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'inference_ms':latency,'notice':'AI 분석은 참고 정보이며 사진의 진위나 고객의 사기 여부를 확정하지 않습니다.'}
            return self.send(200,json.dumps({'result':result},ensure_ascii=False))
        except torch.cuda.OutOfMemoryError:return self.send(503,json.dumps({'error':'GPU 메모리 부족입니다.'},ensure_ascii=False))
        except Exception as e:return self.send(500,json.dumps({'error':'분석 실패: '+str(e)},ensure_ascii=False))
    def log_message(self,*args):pass

def main():
    load();print('CIFAKE classifier UI at http://127.0.0.1:8082',flush=True)
    ThreadingHTTPServer(('127.0.0.1',8082),Handler).serve_forever()
if __name__=='__main__':main()
