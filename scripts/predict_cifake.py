#!/usr/bin/env python3
"""Single-image inference for the CIFAKE benchmark classifier."""
import argparse, hashlib, json, time
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from PIL import Image, ImageOps
from torchvision import transforms
from foodproof.cifake_model import SmallCNN


def main():
    p = argparse.ArgumentParser()
    p.add_argument('image')
    p.add_argument('--checkpoint', default='outputs/cifake_detector_titanxp/cifake_cnn_from_scratch.pt')
    p.add_argument('--metrics', default='outputs/cifake_detector_titanxp/evaluation.json')
    a = p.parse_args()
    ckpt_path, metrics_path = Path(a.checkpoint), Path(a.metrics)
    if not ckpt_path.exists(): raise SystemExit('체크포인트가 없습니다: '+str(ckpt_path))
    if not metrics_path.exists(): raise SystemExit('validation 기준값이 없습니다: '+str(metrics_path))
    raw = Path(a.image).read_bytes()
    with Image.open(a.image) as src:
        if src.format not in ('JPEG','PNG','WEBP'): raise SystemExit('JPG/PNG/WebP만 지원합니다.')
        im = ImageOps.exif_transpose(src).convert('RGB')
    model = SmallCNN()
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model.load_state_dict(ck['state_dict']); model.eval()
    metric=json.loads(metrics_path.read_text())
    thresholds=metric['from_scratch_cnn']
    lower=float(thresholds['validation_real_p75_lower']); upper=float(thresholds['validation_real_p95_upper'])
    x=transforms.Compose([transforms.Resize((32,32)),transforms.ToTensor(),transforms.Normalize([.5]*3,[.5]*3)])(im).unsqueeze(0)
    t=time.perf_counter()
    with torch.no_grad(): score=float(model(x).softmax(1)[0,1])
    quality=min(im.size)>=160 and max(im.size)/min(im.size)<=3.0
    decision='불확실' if not quality or lower < score < upper else ('AI 생성 의심' if score>=upper else 'AI 생성 신호 뚜렷하지 않음')
    result={'decision':decision,'ai_score':score,'score_type':'CIFAKE 분포에서 학습된 미보정 softmax 점수; 실제 조작 확률이 아님',
      'validation_real_score_thresholds':{'lower_p75':lower,'upper_p95':upper},'quality_ok':quality,
      'input_sha256':hashlib.sha256(raw).hexdigest(),'input_size':list(im.size),'model':'CIFAKE SmallCNN from scratch',
      'checkpoint_sha256':hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),'inference_ms':(time.perf_counter()-t)*1000,
      'limitations':['32x32 CIFAKE benchmark only','CIFAR-10 real vs Stable Diffusion 1.4','unseen generators and high-resolution customer photos not evaluated','no localization output'],
      'notice':'AI 분석은 참고 정보이며 사진의 진위나 고객의 사기 여부를 확정하지 않습니다.'}
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
