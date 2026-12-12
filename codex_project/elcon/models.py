"""Final-study predictors and causal sequence training."""

import io
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .config import CFG
from .identify import NF
from .metrics import metric_rows

class MemorylessWrenchMLP(nn.Module):
    def __init__(self,nf=NF):
        super().__init__(); self.net=nn.Sequential(nn.Linear(8*nf,256),nn.GELU(),nn.Linear(256,192),nn.GELU(),nn.Linear(192,96),nn.GELU(),nn.Linear(96,6))
    def forward(self,x): return self.net(x[:,-1].reshape(x.size(0),-1))

class GlobalGRUWrench(nn.Module):
    def __init__(self,nf=NF,hid=160):
        super().__init__(); self.gru=nn.GRU(8*nf,hid,batch_first=True,num_layers=2,dropout=.05); self.head=nn.Sequential(nn.Linear(hid,96),nn.GELU(),nn.Linear(96,6))
    def forward(self,x):
        z=x.reshape(x.size(0),x.size(1),-1); y,_=self.gru(z); return self.head(y[:,-1])

def unwrap(m): return m.module if isinstance(m,nn.DataParallel) else m

from .io import atomic, save_arrays, write_csv

KINDS = ("memoryless", "global_gru")
EVAL_SPLITS = ("test_iid", "transient", "ood_freq", "ood_param")


def fit_scalers(train):
    scalers = {}
    for prefix, key, axis in [
        ("feat", "features", (0, 1)), ("yl", "ylocal", (0, 1)), ("yw", "ywrench", 0),
    ]:
        values = train[key].astype(np.float64)
        scalers[f"{prefix}_mean"] = values.mean(axis=axis)
        std = values.std(axis=axis)
        scalers[f"{prefix}_std"] = np.where(std < 1e-8, 1.0, std)
    return scalers


class SequenceDataset(Dataset):
    def __init__(self, bundle, scalers, history=25, history_stride=1, output_stride=2):
        length = bundle["traj_len"]
        self.offsets = np.arange(1-history, 1) * history_stride
        first = -int(self.offsets[0])
        first += (-first) % output_stride
        self.indices = np.concatenate([
            tr*length + np.arange(first, length, output_stride)
            for tr in range(bundle["n_traj"])
        ])
        if not len(self.indices):
            raise ValueError("Trajectory too short for a complete sequence")
        self.bundle = bundle
        self.scalers = scalers

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, j):
        i = self.indices[j]
        x = self.bundle["features"][i+self.offsets]
        y = self.bundle["ywrench"][i]
        s = self.scalers
        return (
            torch.tensor((x-s["feat_mean"])/s["feat_std"], dtype=torch.float32),
            torch.tensor((y-s["yw_mean"])/s["yw_std"], dtype=torch.float32),
        )


def new_model(kind):
    return {"memoryless": MemorylessWrenchMLP, "global_gru": GlobalGRUWrench}[kind]()


def load_model(kind, checkpoint, device="cpu"):
    model = new_model(kind)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def train_one(kind, seed, train, val, root, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = new_model(kind).to(device)
    if device.type == "cuda" and CFG["use_multi_gpu"] and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG["learning_rate"],
                                  weight_decay=CFG["weight_decay"])
    batch = dict(batch_size=CFG["batch_size"], num_workers=0, pin_memory=device.type == "cuda")
    train_loader = DataLoader(train, shuffle=True, generator=generator, **batch)
    val_loader = DataLoader(val, **batch)
    initialized = root/"models"/"initial"/f"{kind}_seed{seed}.pt"
    if not initialized.exists():
        initial_state = {k:v.detach().cpu() for k,v in unwrap(model).state_dict().items()}
        atomic(initialized, lambda path: torch.save(initial_state, path))
    resume = root / "resume" / f"{kind}_seed{seed}.pt"
    history = []
    best = float("inf")
    best_state = None
    bad = 0
    if resume.exists():
        ckpt = torch.load(resume, map_location="cpu", weights_only=True)
        unwrap(model).load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        generator.set_state(ckpt["loader_rng"])
        torch.set_rng_state(ckpt["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
        history, best, best_state, bad = (ckpt[k] for k in ("history", "best", "best_state", "bad"))
    for epoch in range(len(history), CFG["max_epochs"]):
        if bad >= CFG["patience"]:
            break
        model.train()
        training_losses = []
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(x.to(device)), y.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"], error_if_nonfinite=True)
            optimizer.step()
            training_losses.append(loss.item())
        model.eval()
        validation_losses = []
        # DataParallel workers inherit the grad flag, not inference mode.
        # Keep replica tensors writable for cuDNN GRU weight flattening.
        with torch.no_grad():
            for x, y in val_loader:
                validation_losses.append(nn.functional.mse_loss(model(x.to(device)), y.to(device)).item())
        tl, vl = float(np.mean(training_losses)), float(np.mean(validation_losses))
        if not np.isfinite([tl, vl]).all():
            raise RuntimeError(f"Nonfinite training metric: {kind}/{seed}/{epoch}")
        history.append(dict(model=kind, seed=seed, epoch=epoch, train_loss=tl, val_loss=vl))
        if vl < best - 1e-5:
            best = vl
            best_state = {k: v.detach().cpu().clone() for k, v in unwrap(model).state_dict().items()}
            bad = 0
        else:
            bad += 1
        payload = dict(model=unwrap(model).state_dict(), optimizer=optimizer.state_dict(),
                       history=history, best=best, best_state=best_state, bad=bad,
                       loader_rng=generator.get_state(), torch_rng=torch.get_rng_state(),
                       cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else [])
        atomic(resume, lambda path: torch.save(payload, path))
    checkpoint = root / "models" / f"{kind}_seed{seed}.pt"
    atomic(checkpoint, lambda path: torch.save(best_state, path))
    model = load_model(kind, checkpoint, device)
    summary = dict(model=kind, seed=seed, best_val_loss=best, epochs=len(history),
                   parameters=sum(p.numel() for p in model.parameters()))
    return model, history, summary


def predict_dataset(model, dataset, scalers, device):
    loader = DataLoader(dataset, batch_size=CFG["batch_size"])
    with torch.inference_mode():
        preds = [model(x.to(device)).cpu().numpy() for x, _ in loader]
    result = np.concatenate(preds)*scalers["yw_std"] + scalers["yw_mean"]
    if not np.isfinite(result).all():
        raise RuntimeError("Nonfinite wrench prediction")
    return result


def train_models(bundles, root, device):
    scalers = fit_scalers(bundles["train"])
    save_arrays(root/"data"/"scalers.npz", **scalers)
    datasets = {s: SequenceDataset(b, scalers, CFG["history"], CFG["history_stride"],
                                   CFG["controller_divisor"]) for s, b in bundles.items()}
    rows, history, prediction_rows, models = [], [], [], {}
    raw = {}
    for kind in KINDS:
        for seed in CFG["model_seeds"]:
            model, hist, summary = train_one(kind, seed, datasets["train"], datasets["val"], root, device)
            models[kind, seed] = model
            history.extend(hist)
            rows.append(summary)
    for split in EVAL_SPLITS:
        ds = datasets[split]
        raw[f"{split}_sample_index"] = ds.indices
        raw[f"{split}_trajectory_index"] = ds.indices // bundles[split]["traj_len"]
        target = bundles[split]["ywrench"][ds.indices]
        raw[f"{split}_target"] = target
        prediction_rows.append(metric_rows(target, np.zeros_like(target), "zero_dynamic_residual", split, -1, raw[f"{split}_trajectory_index"]))
        for (kind, seed), model in models.items():
            predicted = predict_dataset(model, ds, scalers, device)
            raw[f"{split}_{kind}_{seed}"] = predicted
            prediction_rows.append(metric_rows(target, predicted, kind, split, seed, raw[f"{split}_trajectory_index"]))
    save_arrays(root/"data"/"predictions.npz", **raw)
    pred = pd.DataFrame(prediction_rows)
    write_csv(root/"tables"/"prediction_metrics.csv", pred)
    write_csv(root/"tables"/"prediction_metrics_summary.csv",
              pred.drop(columns="seed").groupby(["model","split"]).mean().reset_index())
    write_csv(root/"tables"/"training_history.csv", pd.DataFrame(history))
    write_csv(root/"tables"/"training_summary.csv", pd.DataFrame(rows))

    return inference_function(models, scalers, device), pred


def load_completed_models(root, device):
    with np.load(root/"data"/"scalers.npz", allow_pickle=False) as packed:
        scalers = dict(packed)
    models = {("global_gru",seed):load_model("global_gru",root/"models"/f"global_gru_seed{seed}.pt",device)
              for seed in CFG["model_seeds"]}
    return inference_function(models,scalers,device), pd.read_csv(root/"tables"/"prediction_metrics.csv")


def inference_function(models, scalers, device):
    def infer(sequence, seed):
        seq = (sequence-scalers["feat_mean"])/scalers["feat_std"]
        with torch.inference_mode():
            pred = models["global_gru", seed](torch.as_tensor(seq[None], dtype=torch.float32, device=device))
        wrench = pred.cpu().numpy()[0]*scalers["yw_std"]+scalers["yw_mean"]
        if not np.isfinite(wrench).all():
            raise RuntimeError("Nonfinite online inference")
        return wrench

    return infer


