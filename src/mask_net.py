"""Acoustic mask estimator. Only a CPU build of PyTorch is supported in this solution."""
from common import *
os.environ["TORCH_HOME"] = str(ROOT / ".local/torch")
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
os.environ["TORCHDYNAMO_DISABLE"] = "1"
from importlib.metadata import version as pkg_version
if "+cpu" not in pkg_version("torch") and sys.platform in ("win32","linux"):
    raise RuntimeError("Install the CPU-only PyTorch wheel from https://download.pytorch.org/whl/cpu")
import torch
from torch import nn
import torch.nn.functional as F
assert torch.version.cuda is None and os.environ["CUDA_VISIBLE_DEVICES"]==""
torch.set_num_threads(THREADS)
torch.use_deterministic_algorithms(True)
torch.backends.mkldnn.deterministic = True

def conv2(cin,cout,k):
    pad = tuple(i//2 for i in k)
    return nn.Sequential(nn.Conv2d(cin,cout,k,padding=pad,bias=False),nn.BatchNorm2d(cout),nn.SiLU())

def conv1(cin,cout,k,d=1):
    return nn.Sequential(nn.Conv1d(cin,cout,k,padding=d*(k//2),dilation=d,bias=False),
                         nn.BatchNorm1d(cout),nn.SiLU())

class BandMask(nn.Module):
    """Compress each trajectory to an embedding. Predict fractions and integrate in energy."""
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(conv2(8,16,(3,3)),conv2(16,16,(5,1)),conv2(16,16,(3,3)))
        self.context = nn.Sequential(conv1(52,48,3),conv1(48,48,5),conv1(48,48,3,2))
        self.decode = nn.Sequential(conv1(144,48,1),conv1(48,32,3),nn.Conv1d(32,1,1))
        self.detector = nn.Sequential(nn.Linear(96,32),nn.SiLU(),nn.Linear(32,1))
        self.register_buffer("freq",torch.linspace(-1.,1.,25).view(1,1,25))
    def forward(self, db):
        # All features are finite and relative to this observation. Missing slots have zero weight.
        good = torch.isfinite(db)
        valid = good.float()
        clean = torch.where(good,db,0.)
        ct = valid.sum(1).clamp_min(1)
        cf = valid.sum(2).clamp_min(1)
        centre = clean.sum((1,2))/valid.sum((1,2)).clamp_min(1)
        spec = clean.sum(1)/ct
        dev = (clean-spec[:,None,:])*valid
        frame = clean.sum(2)/cf
        local = (clean-frame[:,:,None])*valid
        diff = torch.diff(clean,dim=1)*(valid[:,1:]*valid[:,:-1])
        rough = F.pad(diff.abs(),(0,0,1,0)) + F.pad(diff.abs(),(0,0,0,1))
        across = torch.diff(clean,dim=2)*(valid[:,:,1:]*valid[:,:,:-1])
        jag = F.pad(across.abs(),(1,0))+F.pad(across.abs(),(0,1))
        z = (clean-centre[:,None,None])*valid
        power = torch.exp(.2302585093*(z-z.amax((1,2),keepdim=True)))*valid
        w = power/power.sum((1,2),keepdim=True).clamp_min(1e-20)
        u = torch.stack([z/12.,dev/5.,local/12.,rough/6.,jag/6.,self.freq*valid,
                         valid,torch.sqrt(w*25.)],dim=3).permute(0,3,1,2)
        h = self.encoder(u)
        m = (h*valid[:,None]).sum(2)/ct[:,None]
        mx = h.masked_fill(~good[:,None],-1.e4).amax(2)
        mx = torch.where(good.any(1)[:,None],mx,0.)
        w_band = w.sum(1)
        mw = (h*w[:,None]).sum(2)/w_band[:,None].clamp_min(1e-20)
        other = torch.stack([torch.sqrt(w_band),self.freq[:,0].expand(len(db),-1),valid.mean(1),
                            ((dev/5.)**2).sum(1)/ct],1)
        a = self.context(torch.cat([m,mx,mw,other],1))
        support = good.any(1).float()
        mean = (a*support[:,None]).sum(2)/support.sum(1,keepdim=True).clamp_min(1.)
        weighted = (a*w_band[:,None]).sum(2)
        pooled = torch.cat([mean,weighted],1)
        logits = self.decode(torch.cat([a,pooled[:,:,None].expand(-1,-1,25)],dim=1)).squeeze(1)
        prob = torch.sigmoid(logits)
        pred = (prob*w_band).sum(1)
        return pred,prob,self.detector(pooled).flatten(),w_band

def dense_targets(mixes,design,obs):
    """Known contributions per band for controlled mixtures, from their own source windows."""
    labels = []
    for i in range(0,len(design),1024):
        b = obs[design.bg.iloc[i:i+1024].to_numpy()]
        x = mixes[i:i+1024]
        n = np.nansum(np.where(np.isfinite(x),energy(b),0.),1)
        d = np.nansum(energy(x),1)
        f = np.where(d>0,np.maximum(0.,1.-n/np.maximum(d,EPS)),0.)
        np.testing.assert_allclose((f*d).sum(1)/d.sum(1),design.y.iloc[i:i+len(x)],atol=5e-6)
        labels.append(f.astype(np.float32))
    return np.concatenate(labels)

@torch.inference_mode()
def mask_predict(model,mix,batch=512,return_masks=False):
    model.eval()
    estimates, logits, masks = [], [], []
    for i in range(0,len(mix),batch):
        x = torch.from_numpy(np.array(mix[i:i+batch],dtype=np.float32,copy=True,order="C"))
        p,b,d,_ = model(x)
        estimates.extend(p.tolist())
        logits.extend(d.tolist())
        if return_masks:
            masks.append(b.numpy())
    if return_masks:
        return np.array(estimates),np.array(logits),np.concatenate(masks)
    return np.array(estimates),np.array(logits)

def response_curves(rng,n):
    """Smooth changes of recorder response, fixed through time within a window."""
    a = rng.standard_normal((n,4))
    lf = np.log2(FREQ / 501.2)[None,:]
    delta = (.7*a[:,0,None]*lf + 1.1*a[:,1,None]*np.sin(1.6*lf)
             + 1.1*a[:,2,None]*np.cos(1.6*lf) + .4*a[:,3,None]*(lf**2/4.))
    delta[rng.random(n)<.35] = 0.
    return torch.from_numpy(delta.astype(np.float32))

def train_masks(mixes, design, obs, epochs=14, batch=256, debug=None, augment=True):
    """CPU training from scratch with observations from one eligible fitting split only."""
    torch.random.default_generator.manual_seed(SEED)
    rng = rng_for(903)
    model = BandMask().to(device="cpu",memory_format=torch.contiguous_format)
    model.encoder.to(memory_format=torch.channels_last)
    model.train()
    target = torch.from_numpy(design.y.to_numpy(dtype="float32",copy=True))
    band_y = torch.from_numpy(dense_targets(mixes,design,obs))
    opt = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.006,foreach=False)
    steps = math.ceil(len(design)/batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=.0035,total_steps=steps*epochs,
                                         pct_start=.12,div_factor=8,final_div_factor=40)
    then = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(mixes))
        total = 0.
        for i in range(0,len(mixes),batch):
            pick = order[i:i+batch]
            x = torch.from_numpy(mixes[pick])
            y = target[pick]
            by = band_y[pick]
            # Direction is arbitrary. Reverse only the observed window, never its energy fractions.
            flip = torch.from_numpy(rng.random(len(x))<.5)
            x[flip] = x[flip].flip(1)
            if augment:
                x += response_curves(rng,len(x))[:,None,:]
            opt.zero_grad(set_to_none=True)
            pred, bands, det, w = model(x)
            # A shared band gain leaves v_f/(b_f+v_f) invariant but changes total share.
            # Re-integrate the exact fraction over the perturbed band weights.
            if augment:
                y = (by*w.detach()).sum(1)
            mse = F.mse_loss(pred,y)
            band_loss = (((bands-by)**2)*(.7*w+.3*(w>0)/25.)).sum(1).mean()
            bce = F.binary_cross_entropy_with_logits(det,(y>0).float())
            loss = mse+.55*band_loss+.018*bce
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            schedule.step()
            total += mse.item()*len(y)
        if epoch==0 or epoch+1==epochs or debug is not None:
            print(f"  mask epoch {epoch+1}/{epochs} fit RMSE={math.sqrt(total/len(design)):.4f} "
                  f"{time.perf_counter()-then:.1f}s",flush=True)
        if debug is not None:
            debug(model,epoch)
    return model.eval()
