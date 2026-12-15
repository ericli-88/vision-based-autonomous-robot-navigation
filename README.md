# Vision-Based Autonomous Robot Navigation

I fine-tuned a pretrained Vision Navigation Transformer (ViNT) to guide a delivery robot along sidewalks in a 3D Gaussian Splatting simulator. On the course's **53-route development benchmark**, my final ONNX model completed **11 routes (20.75%)**, up from **5 (9.43%)** for pretrained ViNT. Routes involving collisions fell from **22 to 13**.

[Full report](report.pdf) · [Training code](train.py) · [Experiment notebook](navigation_colab.ipynb) · [Download the evaluated ONNX model](https://github.com/ericli-88/sidewalk-navigation/releases/tag/v1.0.0)

## The problem

The model takes six recent camera frames and an image of the goal, then predicts five future waypoints in the robot's coordinate frame. The simulator's controller converts those waypoints into speed and steering commands, then the model predicts again from the new camera view. In this closed loop, a slightly wrong turn changes the next observation. Even a model with low average waypoint error can drift into the grass or pass too close to an obstacle.

I used pretrained ViNT as the baseline and kept the course controller fixed. My work covered fine-tuning, the loss design, seven experiments, closed-loop evaluation, and video-based failure analysis. I selected the final checkpoint by route completion and re-evaluated the exported ONNX model on the same benchmark.

## What I changed

**I first tested how much to fine-tune.** One epoch of full-model fine-tuning with AdamW, cosine learning-rate decay, and Smooth L1 cut validation waypoint error from 0.763 m to 0.380 m. Yet the robot completed only two additional routes. Reducing the learning rate from 1e-4 to 3e-5 yielded one fewer successful route. Freezing the observation and goal image encoders cut the measured epoch time from 458 s to 225 s, but success fell back to five routes. Training the full model for four epochs produced eight successes, with more collisions than the one-epoch run. These comparisons led me to change what the loss emphasized.

**I weighted the coordinate that matters most for turning.** The controller derives its turning command from the direction of the final predicted waypoint. I gave that waypoint's lateral error **3×** the weight of any other coordinate error. The robot completed 10 routes, including two `hill` routes that previously ended in collisions. Increasing the weight to **5×** reduced success to eight routes. Selecting that run's checkpoint with the lowest validation error did not recover either success.

**I then supervised the direction of the final waypoint.** A lateral coordinate alone does not determine turning. Two waypoints with the same lateral displacement can imply different turns if their forward distances differ. I kept the 3× weighting and added a Smooth L1 term comparing the predicted and demonstrated final-waypoint bearings, with coefficient **0.25**.

The implementation uses the following objective. Each element of `errors` is a Smooth L1 loss on one waypoint coordinate. The weighting sums to 12 across five pairs of coordinates. The bearing term uses the final forward and lateral coordinates, with a lower bound on the forward magnitude to stabilize the calculation.

```python
waypoint_loss = ((errors.sum(dim=(1, 2)) + 2.0 * errors[:, -1, 1]) / 12.0).mean()
bearing = torch.atan2(lateral, forward.abs().clamp_min(0.1))
total_loss = waypoint_loss + 0.25 * smooth_l1_bearing_loss
```

In the final run, the model completed two additional `dark` episodes (#10 and #12), while `hill` episode #4 changed from success to collision. The net result was one more completed route and one fewer collision than the 3×-weighted model in this comparison.

## Results

All route counts are from the same 53-route development benchmark. The validation waypoint error is a separate, offline metric in meters. Checkpoint results describe individual runs on this benchmark.

| Run | Change | Validation error | Completed | Collision episodes |
|---|---|---:|---:|---:|
| Pretrained ViNT | Course baseline | 0.763 m | 5/53 | 22/53 |
| 1 | Full fine-tuning, 1 epoch, LR 1e-4, Smooth L1 | 0.380 m | 7/53 | 14/53 |
| 2 | Run 1 with LR 3e-5 | 0.410 m | 6/53 | 15/53 |
| 3 | Run 1 with both image encoders frozen | 0.466 m | 5/53 | 16/53 |
| 4 | Run 1 extended to 4 epochs with cosine decay across the full run | 0.349 m | 8/53 | 18/53 |
| 5 | Run 4 with 3× final-waypoint lateral weighting | 0.353 m | 10/53 | 14/53 |
| 6 | Run 5 with 5× lateral weighting, epoch 4 | 0.352 m | 8/53 | 18/53 |
| 6, epoch 3 | Lowest validation error within run 6 | 0.351 m | 8/53 | 17/53 |
| 7 | Run 5 plus final-waypoint bearing loss, epoch 4 | 0.348 m | **11/53** | **13/53** |
| ONNX | Export of run 7, epoch 4 | — | **11/53** | **13/53** |

The final model improved route completion by **11.32 percentage points** and reduced collision episodes by **40.9% relative to baseline**. The ONNX export passed the course submission check and matched the selected PyTorch checkpoint on both closed-loop counts.

## Failure analysis

I reviewed the simulator videos to see where waypoint supervision still fell short. Of the 42 failed episodes, 29 ended in a sidewalk departure and 13 in a collision. Green is the predicted trajectory, orange is the commanded arc, and the yellow inset shows the goal image.

### Missed sidewalk turn (`dark` #2)

![Simulator frames at 1.8 and 2.8 seconds showing the predicted trajectory continuing toward grass](failure-dark-02.jpg)

At 1.8 s, the sidewalk and white reference route turn right, but the predicted trajectory points onto the grass. At 2.8 s the robot is facing grass and still commands almost straight motion at 1.50 m/s. The simulator ends the episode at about 2.9 s. The sequence shows how an early heading error persists even after the camera view changes.

### Insufficient clearance beside a hedge (`hill` #4)

![Simulator view at 3.0 seconds with the predicted region overlapping the hedge in the camera image](failure-hill-04.jpg)

At 3.0 s the green trajectory overlay reaches the hedge in the camera view, and the commanded arc stays close to it despite visible pavement to the left. The simulator reports a collision at 3.3 s. The hedge is the likely obstacle based on the footage. A centerline on the pavement can still place the robot's body too close to an obstacle.

### Collision near the goal (`8am` #10)

![Simulator view at 12.5 seconds with a pole near the commanded path along the curb](failure-8am-10.jpg)

At 12.5 s, the robot is about 1.8 m from the goal. A pole is close to the nearly straight commanded arc on its left, with the curb on its right. The simulator reports a collision at 13.0 s. The footage suggests that the narrow gap left insufficient clearance for the robot's full width.

The loss supervises waypoint coordinates and direction. An explicit walkable-area or footprint-clearance objective would address aspects of these failures that are only indirectly captured by trajectory imitation.

## Reproduce the final run

Start with the [UCLA CS 163 navigation starter project](https://github.com/UCLAdeepvision/CS163-Projects-2026Fall/tree/main/nav-project) and follow its setup instructions for the simulator, processed training data, and pretrained ViNT weights. Copy this repository's `train.py` into `mini-project-nav/code/`. From `mini-project-nav/` run:

```bash
python code/train.py --data /path/to/processed --out runs/exp_steering_angle --epochs 4 --lr 1e-4 --workers 2
OMP_NUM_THREADS=2 python evaluate.py --policy code/policy.py --checkpoint runs/exp_steering_angle/last.pt --out runs/exp_steering_angle/eval_full.json
```

To evaluate the exported model, place `submission.onnx` from the Release in the same directory:

```bash
python check_submission.py submission.onnx
OMP_NUM_THREADS=2 python evaluate.py --policy code/onnx_policy.py --onnx submission.onnx --out results.json
```

The notebook records commands from the earlier experiments. Use the configuration table above to restore the corresponding loss and encoder settings before rerunning an earlier experiment. The simulator, pretrained model, and training data come from the course starter project.
