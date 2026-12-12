"""Retrain the original GRU and MLP from the exact identification arrays into a NEW output."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');a=p.parse_args()
    import numpy as np
    import torch
    from codex_project.elcon.config import configure
    from codex_project.elcon.models import train_models
    configure('PAPER'); out=a.output.resolve()
    if out.exists() and any(out.iterdir()):raise FileExistsError('Use a new empty retraining directory')
    for n in ('tables','models','resume'): (out/n).mkdir(parents=True,exist_ok=True)
    bundles={}
    with np.load(a.data/'data/identification.npz',allow_pickle=False) as arrays:
        for name in arrays.files:
            split,key=name.split('__',1);v=arrays[name];bundles.setdefault(split,{})[key]=v.item() if v.ndim==0 else v
    device=torch.device('cuda' if a.device=='auto' and torch.cuda.is_available() else 'cpu' if a.device=='auto' else a.device)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    (out/'data').mkdir(exist_ok=True)
    train_models(bundles,out,device)
    (out/'retraining_context.json').write_text(json.dumps({'source_run':'d9256752d7cda39bd493','new_execution':True,'torch':str(torch.__version__),'device':str(device)},indent=2))
if __name__=='__main__':main()
