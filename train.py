"""Train a Hungry Geese agent with HandyRL.

Reads config.yaml and runs the HandyRL learner. Checkpoints are written to
./models/<epoch>.pth every `update_episodes` episodes.

Usage:
    python train.py                 # uses config.yaml
    python train.py my_config.yaml  # custom config
"""
import multiprocessing as mp
import os
import sys
import yaml

# Line-buffer stdout so progress appears in log files immediately.
try:
    sys.stdout.reconfigure(line_buffering=True)
except AttributeError:
    pass

# HandyRL workers are forked by default. Forking after PyTorch/CUDA has been
# initialized in the parent can deadlock on modern Linux (seen on torch 2.x).
# "spawn" produces fresh interpreters, which is slower to start but reliable.
mp.set_start_method('spawn', force=True)


def main() -> None:
    cfg_path = sys.argv[1] if len(sys.argv) > 1 else 'config.yaml'
    with open(cfg_path) as f:
        args = yaml.safe_load(f)
    print('config:', args)

    os.makedirs('models', exist_ok=True)
    os.makedirs('logs', exist_ok=True)

    from handyrl.train import train_main
    train_main(args)


if __name__ == '__main__':
    main()
