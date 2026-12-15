# Sidewalk Navigation with ViNT

UCLA CS 163 mini-project by Mingen Li. I fine-tuned pretrained ViNT for closed-loop robot navigation in a sidewalk simulator. The final model weights the lateral error of the last predicted waypoint three times as heavily as other coordinate errors and adds a Smooth L1 loss on that waypoint's direction.

## Development benchmark

| Model | Successful routes | Routes with collisions |
|---|---:|---:|
| Pretrained ViNT | 5/53 (9.43%) | 22/53 (41.51%) |
| Fine-tuned ViNT (ONNX) | 11/53 (20.75%) | 13/53 (24.53%) |

The final ONNX model passed the course submission check and improved closed-loop success by 11.32 percentage points. See [the report](report.pdf) for the seven experiments and failure analysis.

## Reproduce the final run

Use the setup and assets from the [UCLA course starter repository](https://github.com/UCLAdeepvision/CS163-Projects-2026Fall/tree/main/nav-project). Copy this repository's `train.py` into the starter project's `mini-project-nav/code/` directory. From `mini-project-nav/`, after unpacking the course data and pretrained weights, run:

```bash
python code/train.py --data /path/to/processed --out runs/exp_steering_angle --epochs 4 --lr 1e-4 --workers 2
OMP_NUM_THREADS=2 python evaluate.py --policy code/policy.py --checkpoint runs/exp_steering_angle/last.pt --out runs/exp_steering_angle/eval_full.json
```

The notebook records the experiment commands. Restore the relevant loss and encoder settings in `train.py` before recreating earlier runs.
