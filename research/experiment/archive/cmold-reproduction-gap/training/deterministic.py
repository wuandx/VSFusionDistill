"""Run one pre-registered prefix with strict deterministic operations."""
import argparse
import os
from pathlib import Path

assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
import torch
from train import HERE,train,save,sha

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('objective',choices=['native','eq21','eq21_23'])
    parser.add_argument('repeat',type=int,choices=[1,2])
    args=parser.parse_args()
    args.name=f'deterministic-{args.objective}-{args.repeat}'
    args.seed,args.epochs,args.arm,args.threshold=0,2,'c',.10
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    train(args)
    assert torch.are_deterministic_algorithms_enabled() and not torch.is_deterministic_algorithms_warn_only_enabled()
    assert not torch.backends.cudnn.benchmark and torch.backends.cudnn.deterministic
    save(HERE/args.name/'determinism.json',dict(strict=True,cudnn_deterministic=True,
         benchmark=False,workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'],protocol_sha256=sha(HERE/'deterministic-protocol.md'),
         script_sha256=sha(Path(__file__))))
