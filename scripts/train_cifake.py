#!/usr/bin/env python3
"""From-scratch binary detector for CIFAKE; pixels only, no pretrained weights."""
import argparse,csv,json,random,time
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2,numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,average_precision_score,confusion_matrix,precision_score,recall_score,roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from torchvision import transforms
from foodproof.cifake_model import SmallCNN

SEED=20261207

class Rows(Dataset):
    def __init__(self,rows,train=False):
        self.rows=rows;ops=[]
        if train:ops.append(transforms.RandomHorizontalFlip())
        ops += [transforms.ToTensor(),transforms.Normalize([.5,.5,.5],[.5,.5,.5])]
        self.tf=transforms.Compose(ops)
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        with Image.open(r['image_path']) as im:im=im.convert('RGB')
        return self.tf(im),int(r['label'])

def load(path):
    with open(path,newline='') as f:return list(csv.DictReader(f))

def texture_features(path):
    im=Image.open(path).convert('RGB');a=np.asarray(im);g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
    lp=cv2.Laplacian(g,cv2.CV_64F);gx=cv2.Sobel(g,cv2.CV_32F,1,0);gy=cv2.Sobel(g,cv2.CV_32F,0,1)
    return [float(lp.var()),float(np.mean(np.abs(lp))),float(np.mean(np.hypot(gx,gy))),float(np.std(g)),
      float(np.mean(np.std(a.astype(np.float32),axis=2))),*[float(np.percentile(np.abs(lp),q)) for q in (50,75,90,95,99)]]

def binary_metrics(y,s,threshold=.5):
    y=np.asarray(y);s=np.asarray(s);pred=(s>=threshold).astype(int)
    return {'n':int(len(y)),'real_n':int((y==0).sum()),'ai_n':int((y==1).sum()),'auroc':float(roc_auc_score(y,s)),
      'auprc':float(average_precision_score(y,s)),'accuracy':float(accuracy_score(y,pred)),
      'precision':float(precision_score(y,pred,zero_division=0)),'recall':float(recall_score(y,pred,zero_division=0)),
      'confusion_tn_fp_fn_tp':confusion_matrix(y,pred,labels=[0,1]).tolist(),
      'fpr':float(((pred==1)&(y==0)).sum()/max(1,(y==0).sum()))}

def eval_model(model,rows,device,batch):
    model.eval();labels=[];scores=[];lat=[]
    with torch.no_grad():
        for x,y in DataLoader(Rows(rows),batch_size=batch,shuffle=False,num_workers=0):
            t=time.perf_counter();z=model(x.to(device)).softmax(1)[:,1].cpu().numpy();lat.append((time.perf_counter()-t)*1000/len(y));scores.extend(z.tolist());labels.extend(y.tolist())
    return np.asarray(labels),np.asarray(scores),lat

def run(a):
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.enabled=False
    if not torch.cuda.is_available():torch.set_num_threads(min(4,torch.get_num_threads()))
    allrows=load(a.manifest);tr=[r for r in allrows if r['split']=='train'];va=[r for r in allrows if r['split']=='validation'];te=[r for r in allrows if r['split']=='test']
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu');model=SmallCNN().to(dev)
    y=np.array([int(r['label']) for r in tr]);cnt=np.bincount(y,minlength=2);w=torch.tensor([len(y)/(2*max(1,n)) for n in cnt],dtype=torch.float,device=dev)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4);lossfn=nn.CrossEntropyLoss(weight=w)
    dl=DataLoader(Rows(tr,True),batch_size=a.batch,shuffle=True,num_workers=4,pin_memory=dev.type=='cuda')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);best=-1;bestepoch=0;hist=[]
    for ep in range(1,a.epochs+1):
        model.train();start=time.time();losses=[]
        for x,yb in dl:
            x=x.to(dev,non_blocking=True);yb=yb.to(dev,non_blocking=True);opt.zero_grad(set_to_none=True)
            loss=lossfn(model(x),yb);loss.backward();opt.step();losses.append(loss.item())
        vy,vs,_=eval_model(model,va,dev,a.batch);au=float(roc_auc_score(vy,vs));row={'epoch':ep,'mean_loss':float(np.mean(losses)),'val_auroc':au,'seconds':time.time()-start};hist.append(row);print(json.dumps(row),flush=True)
        if au>best:
            best=au;bestepoch=ep;torch.save({'state_dict':model.cpu().state_dict(),'epoch':ep,'seed':SEED,'architecture':'SmallCNN from scratch, 32x32','best_val_auroc':au},out/'cifake_cnn_from_scratch.pt');model.to(dev)
    (out/'training_log.json').write_text(json.dumps({'seed':SEED,'device':str(dev),'gpu':torch.cuda.get_device_name(0) if dev.type=='cuda' else None,'train_n':len(tr),'validation_n':len(va),'test_n':len(te),'best_epoch':bestepoch,'epochs':hist,'torch_version':torch.__version__},indent=2))
    model=SmallCNN().to(dev);ck=torch.load(out/'cifake_cnn_from_scratch.pt',map_location='cpu',weights_only=False);model.load_state_dict(ck['state_dict'])
    vy,vs,_=eval_model(model,va,dev,a.batch);vreal=vs[vy==0];lo=float(np.quantile(vreal,.75));hi=float(np.quantile(vreal,.95))
    ty,ts,lat=eval_model(model,te,dev,a.batch);cnn=binary_metrics(ty,ts,.5)
    cnn.update({'threshold_0_5_fpr':binary_metrics(ty,ts,.5)['fpr'],'validation_real_p75_lower':lo,'validation_real_p95_upper':hi,
      'uncertain_rate':float(((ts>lo)&(ts<hi)).mean()),'inference_ms_per_image_median':float(np.median(lat)),'inference_ms_per_image_p95':float(np.quantile(lat,.95))})
    names={r['sample_id']:texture_features(r['image_path']) for r in tr+va+te}
    h=make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=2000,random_state=SEED));h.fit([names[r['sample_id']] for r in tr],[int(r['label']) for r in tr])
    hs=h.predict_proba([names[r['sample_id']] for r in te])[:,1];hv=h.predict_proba([names[r['sample_id']] for r in va])[:,1];hlo=float(np.quantile(hv[np.array([int(r['label'])==0 for r in va])],.75));hhi=float(np.quantile(hv[np.array([int(r['label'])==0 for r in va])],.95))
    result={'dataset':'CIFAKE (CIFAR-10 real photos vs Stable Diffusion 1.4 synthetic)','task':'binary full-image real vs AI-generated; low-level RGB pixels only','train_split_n':len(tr),'validation_n':len(va),'test_n':len(te),
      'from_scratch_cnn':cnn,'handcrafted_blur_texture_baseline':{**binary_metrics(ty,hs,.5),'validation_real_p75_lower':hlo,'validation_real_p95_upper':hhi,'uncertain_rate':float(((hs>hlo)&(hs<hhi)).mean())},
      'score_note':'softmax ranking score; not calibrated probability; validates only on 32x32 CIFAKE distribution.',
      'limitations':['CIFAKE images are only 32x32, so this is not a real-photo/high-resolution detector benchmark','only one generator family (Stable Diffusion 1.4); no unseen-generator test','real images are CIFAR-10 and do not represent delivery/customer photos','not tested for JPEG or social-media recompression','no pixel localization']}
    (out/'evaluation.json').write_text(json.dumps(result,indent=2))
    with (out/'test_predictions.csv').open('w',newline='') as f:
        wcsv=csv.writer(f);wcsv.writerow(['sample_id','label','generator','split','score_ai']);
        for r,s in zip(te,ts):wcsv.writerow([r['sample_id'],r['label'],r['generator_version'],r['split'],float(s)])
    print(json.dumps(result,indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',default='data/cifake/manifest.csv');p.add_argument('--out',default='outputs/cifake_detector');p.add_argument('--epochs',type=int,default=8);p.add_argument('--batch',type=int,default=256);p.add_argument('--lr',type=float,default=1e-3);a=p.parse_args();run(a)
if __name__=='__main__':main()
