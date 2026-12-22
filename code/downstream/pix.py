import sys, math, json, os
from pathlib import Path
import torch
from torch.nn import functional as F
import pix_networks as net
base=Path(__file__).resolve().parent
data=base.parent/'loss_pilot_20261116/data'
sys.path.insert(0,str(data.parent/'source/external_runner'))
from train import validate,batch_order,atomic_json,atomic_torch
from factory import read_images,sha256
class Pix(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.g=net.define_G(1,1,64,'unet_128',use_dropout=True)
    def forward(self,x):
        return (self.g(2*x-1).float()+1)*0.5
def main(seed,smoke):
    torch.manual_seed(seed)
    device='cpu' if smoke else 'cuda'
    torch.set_num_threads(2)
    p=base/'pix2pix'/f'seed_{seed}'
    g=Pix()
    d=net.define_D(2,64,'basic')
    for m in (g,d):
        net.init_weights(m)
        m.to(device)
    opts=[torch.optim.Adam(m.parameters(),lr=2e-4,betas=(0.5,0.999),fused=not smoke) for m in (g,d)]
    og,od=opts
    cfg=dict(seed=seed,architecture='pix2pix_unet128_patch70',code_sha=sha256(Path(__file__)),network_sha=sha256(base/'pix_networks.py'),schedule_steps=12000,batch=16,lr=2e-4,betas=[0.5,0.999],lambda_l1=100,loss='vanilla BCEWithLogits, L1 in [-1,1]',lr_decay_start=6000,precision='bf16 autocast',g_params=sum(v.numel() for v in g.parameters()),d_params=sum(v.numel() for v in d.parameters()),torch_version=str(torch.__version__),gpu='cpu' if smoke else torch.cuda.get_device_name(0))
    start=0; history=[]; best=-float('inf'); best_step=0
    if not smoke:
        p.mkdir(parents=True,exist_ok=True)
        X,Y,V,T=[read_images(data,f'{split}_{part}_path',count) for split,count in [('train',19768),('val',2464)] for part in ('input','target')]
        if (p/'last.pth').exists():
            ck=torch.load(p/'last.pth',weights_only=True,map_location='cpu')
            assert cfg==ck['cfg']
            for m,key in zip((g,d,og,od),('g','d','og','od')):m.load_state_dict(ck[key])
            torch.cuda.set_rng_state(ck['rng'])
            start,history,best_step,best=(ck[k] for k in ('step','history','best_step','best'))
            del ck
        atomic_json(p/'config.json',cfg)
    for i in range(start,1 if smoke else 12000):
        if smoke:
            x=torch.randn(2,1,128,128);y=torch.randn_like(x)
        else:
            epoch,off=divmod(i,math.ceil(len(X)/16))
            if i==start or off==0:order=batch_order(seed,epoch,len(X))
            ids=order[off*16:(off+1)*16]
            x=2*X[ids]-1;y=2*Y[ids]-1
        for opt in opts:
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]['lr']=2e-4*min(1,(12000-i)/6000)
        g.train(); d.train(); d.requires_grad_(True)
        def adv(z,real):
            logits=d(torch.cat([x,z],1)).float()
            return F.binary_cross_entropy_with_logits(logits,torch.full_like(logits,real))
        with torch.autocast(device,dtype=torch.bfloat16,enabled=not smoke):
            z=g.g(x).float()
            dl=(adv(z.detach(),0.)+adv(y,1.))*0.5
        dl.backward();od.step()
        d.requires_grad_(False)
        with torch.autocast(device,dtype=torch.bfloat16,enabled=not smoke):
            gl=adv(z,1.)+100*F.l1_loss(z,y)
        gl.backward(); og.step()
        step=i+1
        if step==1 or step%100==0:
            assert math.isfinite(float(dl.detach())+float(gl.detach()))
            print(step,dl.item(),gl.item(),flush=True)
        if smoke:
            assert z.shape==y.shape
            print(cfg);return
        if step%1000==0:
            score,_,_=validate(g,V,T,8)
            assert math.isfinite(score)
            history.append(dict(step=step,val_psnr=score))
            if score>best:
                best=score;best_step=step
                atomic_torch(p/f'g_{step}.pth',g.state_dict())
            print(history[-1],flush=True)
        if step%500==0:
            atomic_torch(p/'last.pth',dict(step=step,g=g.state_dict(),d=d.state_dict(),og=og.state_dict(),od=od.state_dict(),rng=torch.cuda.get_rng_state(),history=history,best=best,best_step=best_step,cfg=cfg))
            if best_step:
                atomic_json(p/'status.json',dict(step=step,schedule_steps=12000,complete=step==12000,best_step=best_step,best_psnr=best,history=history))
    assert len(history)==12
    atomic_json(p/'status.json',dict(step=12000,schedule_steps=12000,complete=True,best_step=best_step,best_psnr=best,history=history))
    if not (p/'best.pth').exists():os.link(p/f'g_{best_step}.pth',p/'best.pth')
if __name__=='__main__':
    if sys.argv[1]=='--arch':
        import evaluate_12k_checkpoint as e
        e.make_model=lambda *args:Pix()
        e.main()
    else:main(int(sys.argv[1]),'smoke' in sys.argv)
