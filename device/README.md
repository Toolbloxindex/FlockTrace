# Cross-device training check

A second accelerator trained the spectral branch on the same 1,584 calls and chose the checkpoint on the same 170 tuning calls. A single new random seed, 297611, changed predictions on 29 of 330 temporal pilot rows. It achieved 282 correct, exactly the count for the original spectral network. The on-body channel was excluded. The same recordings were already used in the pilot, so this is evidence about training reproducibility only.

| Condition | Accuracy |
| --- | ---: |
| Colab T4, new seed | 85.45% |
| Local RTX 3070, original seed | 85.45% |
| Matched boosted tree | 81.21% |
| T4 network with unrelated audio | 34.85% |
| T4 network with reversed channels | 20.61% |

The [first assignment](attempt-1.json) stopped at launch. A file inventory type mismatch prevented extraction. No weights arrived. The [second plan](replica.lock.json) preserved the seed, hyperparameters and same eight-file input archive. After an offline extraction rehearsal the [second assignment](attempt-2.json) succeeded. Both sessions were stopped. Their combined allocation time was 189.514 seconds, about 0.0695 nominal units at the indicated rate. Account charging can be delayed. No online submission was made.

The device ran PyTorch 2.14.1+cu130 and 700 updates. The training timer measured 36.18 seconds including throttling. Selection used minimum tuning cross-entropy, reached after 150 updates. See the [run record](training.json) and [per-call decisions](scores.json). Cross-device performance was not used to choose the group-transfer model.

To replay from the repository root using the CPU and saved weights, run the following.

```sh
python -B source.py --fetch
python -B device/replay.py --check
```

For a new training run on an appropriate NVIDIA GPU with the project dependencies, copy the eight files listed under `program` in [training.json](training.json) into a clean folder preserving their relative paths. Copy [pace.py](pace.py) into that folder's root and run `python -B pace.py` there. It retrieves and checks the public shards, then prepares the training and tuning partition. Outputs go to `out/`. The training code requires a working temperature and memory query via nvidia-smi and has a thermal stop. Numerical identity across systems is not expected. The training program uses [V33DA++ by Basha et al.](https://huggingface.co/datasets/songbirdini/v33da_pp), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
