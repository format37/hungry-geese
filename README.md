# Hungry Geese

Self-play RL agent for the [Kaggle Hungry Geese](https://www.kaggle.com/competitions/hungry-geese/) competition (2021). Built on top of [HandyRL](https://github.com/DeNA/HandyRL): a 12-layer torus-convolutional network trained with off-policy policy gradient (UPGO).

## Contents

| File | Purpose |
| --- | --- |
| `handyrl/` | HandyRL framework + HungryGeese env wrapper (`handyrl/envs/kaggle/hungry_geese.py`) |
| `config.yaml` / `config_train.yaml` | training hyper-parameters |
| `train.py` | start training — saves `models/<epoch>.pth` and `models/latest.pth` |
| `evaluate.py` | play a `.pth` vs random / greedy in `kaggle_environments` |
| `make_submission.py` | bundle a `.pth` into a standalone `submission.py` for Kaggle |
| `archive/` | original Kaggle solution snapshots (gitignored) |

## Install

```bash
pip install -r requirements.txt
```

Requires Python 3.8+, PyTorch, and `kaggle_environments`.

## Train

```bash
python train.py config_train.yaml
```

Checkpoints land in `models/` every `update_episodes` episodes. Defaults:
`12 layers × 32 filters`, UPGO policy target, TD(λ) value target, 6 rollout workers.
Self-play only (4 copies of the current model per episode). Tweak `config_train.yaml`
to change batch size, episode budget, or number of workers.

`train.py` sets `multiprocessing.set_start_method('spawn')` — the HandyRL workers
cannot use `fork` on recent Linux/Torch without deadlocking.

## Evaluate

```bash
python evaluate.py models/latest.pth --episodes 40 --opponent greedy
```

Plays `N` full Hungry Geese episodes where seat 0 is the trained model and
seats 1-3 are the chosen opponent. Reports win rate, average placement, and a
1st/2nd/3rd/4th breakdown.

Opponents: `random` (uniform actions) or `greedy` (the built-in
`GreedyAgent` from `kaggle_environments.envs.hungry_geese`).

Sample numbers after the default 30-epoch run on one GPU machine
(6 rollout workers, 6 k episodes total):

| Opponent (seats 1–3) | win rate | avg placement | 1st / 2nd / 3rd / 4th |
| --- | --- | --- | --- |
| `random` | 0.950 | 1.08 | 38 / 1 / 1 / 0 |
| `greedy` | 0.075 | 3.42 | 3 / 5 / 4 / 28 |

Greedy plays strongly here because three of four seats use it together and its
food-chasing heuristic racks up large lengths quickly; a longer training
budget / richer opponent mix in `config.yaml`'s `eval.opponent` list is needed
to close that gap.

## Submit to Kaggle

```bash
python make_submission.py models/latest.pth -o submission.py
```

Produces a single-file agent that embeds the state dict as a bz2+base64 blob
(architecture is auto-inferred from the checkpoint). Upload `submission.py`
directly — no extra weights file needed.

Quick sanity test before uploading:

```bash
python -c "
from kaggle_environments import make
env = make('hungry_geese', debug=True)
env.run(['submission.py', 'submission.py', 'submission.py', 'submission.py'])
print('ok')
"
```

## Credits

`handyrl/` is a vendored copy of [DeNA/HandyRL](https://github.com/DeNA/HandyRL) (MIT, see `handyrl/LICENSE`). The Hungry Geese env wrapper, `GeeseNet`, and `TorusConv2d` originate from that project.

## Notes

- The board wraps: `TorusConv2d` implements 3×3 conv on the 7×11 torus by padding with the opposite edge.
- Observation tensor is `(17, 7, 11)`: per-player head/tail/body, previous-step heads, and food — reordered so the acting player is channel 0.
- The archived 24-layer checkpoints in `archive/cpu/hungry_geese/*.pth` were trained with a modified HandyRL; they will not load into the default 12-layer `GeeseNet`. `make_submission.py` infers layer count from the checkpoint, so those files *can* be embedded into a submission, but `evaluate.py` uses the HandyRL default network and won't load them directly.
