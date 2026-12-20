# NeuralDrive

NeuralDrive trains an NVIDIA-style convolutional neural network to predict steering from a single front-facing camera frame in the Udacity driving simulator. The project includes data preparation, online augmentation, training logs, and a Socket.IO controller for Autonomous Mode.

## Features

- Center-camera image input and a single steering output.
- Contiguous-chunk training and validation splits.
- Smoothed steering targets combined with image-based road-center estimates.
- Keras Sequence batches with per-epoch crop, color, shift, and flip sampling.
- Configurable data-loading workers with augmentation updates tied to the training epoch.
- CSV and TensorBoard logging, training curves, and best-checkpoint saving.
- Optional simulator recording with camera snapshots, telemetry, and video.

## Setup

Create the Conda environment for your platform from the project root.

### Windows with CUDA

```powershell
conda env create -f environment-windows-gpu.yml
conda activate CVIS26_Final
```

The environment specifies Python 3.9, TensorFlow 2.10.1, CUDA Toolkit 11.2, and cuDNN 8.1.

### Apple Silicon

```bash
conda env create -f environment-mac.yml
conda activate CVIS26_Final
```

The macOS environment uses TensorFlow-MacOS 2.10.0 and TensorFlow-Metal 0.6.0.

Check the devices visible to TensorFlow:

```bash
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

`train.py` reports the detected training device and uses the CPU when no GPU is available.

## Dataset

Place a simulator recording in the project root:

```text
driving_log.csv
IMG/
    center_*.jpg
```

The loader reads a headerless CSV in recording order with these columns:

```text
center, left, right, steering, throttle, brake, speed
```

The `train.py` pipeline uses the center image in the first column and steering in the fourth column. Windows and Unix image paths are accepted; images are located by filename under `IMG/`. Keep the simulator's timestamped filenames, such as `center_2026_07_27_18_00_08_805.jpg`, because target smoothing uses capture times.

The current local recording contains 9,142 center frames, including 6,655 with zero recorded steering. With chunk size 50, validation fraction 0.20, and seed 42, the split contains 7,292 training frames and 1,850 validation frames. Grouping consecutive frames reduces leakage from adjacent images; validation still comes from the same recorded circuit.

Keep recordings and simulator binaries local. The CNN uses only the center image to predict steering. The controller uses speed to calculate throttle.

## Training

```bash
python train.py
```

Use [train.py](train.py) as the training entry point. Edit the settings at the top of the file before starting a run.

| Setting | Current default | Purpose |
| --- | ---: | --- |
| `EPOCHS` | `40` | Number of training epochs |
| `BATCH_SIZE` | `128` | Frames per batch |
| `WORKERS` | `4` | Keras data-loading workers |
| `LEARNING_RATE` | `0.00005` | Adam learning rate |
| `SEED` | `42` | Split and augmentation seed |
| `VALIDATION_SPLIT` | `0.20` | Fraction of chunks reserved for validation |
| `VALIDATION_CHUNK_SIZE` | `50` | Consecutive frames per chunk |
| `FLIP_FRACTION` | `0.25` | Fraction mirrored each epoch |
| `MAX_VERTICAL_SHIFT` | `12` | Maximum upward crop offset in source pixels |
| `HORIZONTAL_SHIFT_PROBABILITY` | `0.80` | Probability of applying a horizontal shift |
| `ONLINE_ROAD_COLOR` | `True` | Resample road-color choices each epoch |
| `ROAD_COLOR_PROBABILITY` | `0.50` | Frame selection probability before checking pavement patches |
| `COLOR_JITTER_PROBABILITY` | `0.50` | Probability of changing full-frame brightness, contrast and saturation |
| `RUN_DIR` | `PROJECT_DIR / "training_outputs"` | Base output directory; numbered suffixes preserve existing runs |

`HORIZONTAL_SHIFT_PROBABILITY` is defined near the top of [data.py](data.py). The other settings are in [train.py](train.py). The trainer prints an augmentation summary and worker count before fitting, and displays batch-level progress during each epoch.

The default output directory is `training_outputs/`. If it already exists, a new directory is created with a suffix such as `training_outputs_02/` or `training_outputs_03/`:

```text
training_outputs/
    model.h5
    training_log.csv
    training_history.png
```

The checkpoint with the lowest validation MSE is saved as that run's `model.h5`. After training, it is copied to the project-root `model.h5`, replacing the previous root checkpoint. Keep a separate copy of any model you want to preserve. CSV epoch numbers start at zero; plots and the experiment tables below start at one.

The current trainer uses equal contributions from training frames to the MSE. It runs for the configured epoch count. A LambdaCallback prepares augmentation for each training epoch; CSVLogger, TensorBoard, and ModelCheckpoint record metrics and save the best model.

To inspect the curves:

```bash
tensorboard --logdir logs
```

Open [TensorBoard](http://localhost:6006) to compare training and validation metrics.

## Training Pipeline

[train.py](train.py) loads center-camera frames through [data.py](data.py), combines the targets from [steering.py](steering.py), and passes the `TrainingBatches` sequence to the CNN built by [model.py](model.py).

1. **Smooth** — combine 20% of the recorded command with 80% of the nearby training-command mean. The window includes up to three frames on either side, each less than 0.31 seconds from the current frame.
2. **Center** — fit a line to the road midpoints, discard outliers, and use the fitted center at the farthest reliable row. The target is `0.005 × (far center - 160)`, clipped to `[-0.8, 0.8]`. Unreliable estimates are marked as unavailable.
3. **Combine** — average the smoothed and center-based targets where the road estimate is reliable; otherwise, retain the smoothed target.
4. **Vertical crop** — sample an upward offset from 0 to 12 source pixels for each training frame. Keep the crop height at 75 pixels and retain the steering target.
5. **Road color** — sample frames with the configured probability, check candidate pavement patches on the current crop, and adjust qualifying regions. Overlapping masks use their strongest value once.
6. **Color jitter** — for selected frames, adjust brightness (0.92–1.08), contrast (0.95–1.05), and saturation (0.90–1.10) in normalized YUV.
7. **Horizontal shift** — give each frame an 80% chance of a perspective-based horizontal shift. Correct steering using `0.0045 × near offset + 0.009 × far offset`, then clip it to `[-1, 1]`.
8. **Horizontal flip** — select 25% of the training frames without replacement each epoch, mirror them after the shifts, and reverse the adjusted steering sign.

Steps 1–3 run once before training. Initialization prepares the first set of augmentation parameters for Keras to inspect a sample batch. A `LambdaCallback` then calls `TrainingBatches.on_epoch_begin(epoch, logs)` with the epoch index from `model.fit()`. The sequence resamples only when this index changes, so augmentation follows training epochs rather than extra `Sequence.on_epoch_end()` calls during worker loading.

The prepared transformations are applied as Keras requests each batch. Repeated requests for the same batch within an epoch reuse the same parameters. Crop, road color, color jitter, horizontal shifts, and flip selection use separate random streams, allowing color comparisons without changing the other selections. The sequence manages its own image order, so `model.fit()` uses `shuffle=False` and `workers=WORKERS`.

Set `MAX_VERTICAL_SHIFT = 0` to use the standard crop. Set either color probability to zero to disable that adjustment. With `ONLINE_ROAD_COLOR = False`, the original fixed road-patch selection is retained across epochs.

Validation uses the original recorded steering and the simulator's standard preprocessing, without training augmentation. Road-center estimation supplies training targets; the driving controller uses the CNN's steering prediction.

## Model

[model.py](model.py) builds a network with **252,219 trainable parameters**:

```text
320 × 160 RGB image
    → Crop rows 60–134 (standard inference crop)
    → RGB to YUV
    → 3 × 3 Gaussian blur
    → Resize to 200 × 66 and divide by 255
    → Conv2D: 24 filters, 5 × 5, stride 2, ELU
    → Conv2D: 36 filters, 5 × 5, stride 2, ELU
    → Conv2D: 48 filters, 5 × 5, stride 2, ELU
    → Conv2D: 64 filters, 3 × 3, ELU
    → Conv2D: 64 filters, 3 × 3, ELU
    → Flatten: 1,152 values
    → Dense: 100 → 50 → 10 → 1
    → Steering
```

The model uses Adam, MSE loss, and MAE reporting. It maps one `66 × 200 × 3` image to one steering value.

## Baseline Comparison Scripts

The primary training entry point is `train.py`. Two earlier scripts remain available for baseline comparisons:

| Script | Training images | Model output | Logs and plots |
| --- | --- | --- | --- |
| `training.py` | Center camera | `model.h5` | `training_outputs/` |
| `training_with_side_camera.py` | Center camera plus left/right recovery examples | `model_side_camera.h5` | `training_outputs_side_camera/` |

Both comparison scripts keep validation center-camera only and use their earlier baseline architecture and settings, separately from the current `train.py` pipeline. The side-camera variant adjusts the steering labels for its left/right training examples.

```bash
python training.py --epochs 20 --batch-size 64
python training_with_side_camera.py --epochs 20 --batch-size 64
```

Use `--help` to inspect each script's options. The center-camera baseline writes to the root `model.h5` and its fixed output directory, so preserve existing checkpoints and logs before running it. The side-camera variant uses its own output paths. To record a drive with a saved side-camera checkpoint:

```bash
python drive.py model_side_camera.h5 side_camera_01 --project-controller
```

Choose an unused trial name for each recording.

## Simulator Usage

Use an image-only `model.h5` in the project root. The current root checkpoint matches `training_outputs_06/model.h5`. A checkpoint that requires both an image and speed is incompatible with this controller. Run `python train.py` to generate a compatible checkpoint, or use an existing image-only model. Start one server, then select **Autonomous Mode** in the simulator.

```bash
python TestSimulation.py
```

The simulator connects on port `4567`. The server loads `model.h5` from the current working directory, predicts steering, and calculates throttle as `1 - speed / 10`.

To record a drive with the same controller, choose an unused trial name:

```bash
python drive.py model.h5 trial_01 --project-controller
```

[drive.py](drive.py) runs inference on the CPU and saves the following under `trials/trial_01/`:

- `telemetry.csv`: frame number, elapsed time, speed, steering, throttle, and snapshot name.
- `view_*.jpg`: original camera snapshots.
- `run.avi`: camera recording when video output is available.
- `model_path.txt` and `model_sha256.txt`: checkpoint identification.

Stop with Ctrl+C. Omitting `--project-controller` uses direct model inference with the same preprocessing and throttle formula.

## Project Structure

```text
train.py                    Training settings, pipeline, checkpoints and metrics
data.py                     Image loading, preprocessing, and online augmentation
steering.py                 Steering smoothing and road-center target estimation
model.py                    NVIDIA-style CNN
training.py                 Earlier center-camera comparison baseline
training_with_side_camera.py Earlier baseline with side-camera recovery examples
TestSimulation.py           Autonomous Mode controller
drive.py                    Simulator recording tool
environment-windows-gpu.yml Windows Conda environment
environment-mac.yml         Apple Silicon Conda environment
training_outputs*/          Local checkpoints, CSV metrics and training curves
logs/                       Local TensorBoard event files
trials/                     Local simulator recordings and telemetry
```

## Development Journey

### Starting with hyperparameters

I initially focused on changing the learning rate, batch size, and number of epochs. The differences were often small, so I started looking more closely at the training data and tried data augmentation. This shifted my attention toward the examples the model actually sees, including turns and views away from the center of the road.

### From one-time augmentation to online augmentation

My first approach applied augmentation once before training. It gave me a fixed set of transformed images, but every epoch reused those same transformations. Shuffling their order did not create new variations.

Later, I learned how to use Keras for online augmentation. The current `TrainingBatches` sequence resamples transformations every epoch and applies them while preparing batches. The steering target must stay consistent with the image: mirroring reverses its sign, and a horizontal shift needs a corresponding correction. Color changes keep the target unchanged.

### Comparing horizontal flip fractions

An earlier experiment compared 50% and 25% horizontal flipping. The saved logs contain these selected checkpoints:

| Experiment | Local run suffix | Best epoch | Validation MSE | Validation MAE |
| --- | --- | ---: | ---: | ---: |
| 50% flip | `_04` | 20 | 0.015982 | 0.080410 |
| 25% flip | `_05` | 18 | 0.015626 | 0.079446 |

The 25% run had slightly lower validation errors. These results belong to the earlier pipeline and do not establish how every later augmentation setting affects driving.

### Checking online color augmentation

The later experiments compared checkpoints on the same 447 recorded camera frames from `online_shift_04`. Trial checkpoint hashes associate `online_shift_04`, `online_shift_05`, and `online_shift_06` with runs `_08`, `_09`, and `_10`, respectively.

| Recorded run | Best epoch | Validation MSE | Validation MAE |
| --- | ---: | ---: | ---: |
| Run 08: replay reference | 38 | 0.015942 | 0.079802 |
| Run 09: color jitter at 50% | 31 | 0.016491 | 0.080207 |
| Run 10: color jitter disabled | 34 | 0.016446 | 0.082037 |
| Run 11: image-only checkpoint | 31 | 0.016999 | 0.080213 |

The saved comparison identifies the jitter switch between runs 09 and 10; run 08 used a different augmentation pipeline. Turning jitter off slightly lowered validation MSE but increased MAE.

On the visually tagged subset of the same replay frames:

| Checkpoint | Positive steering near the left line | Negative steering near the right line |
| --- | ---: | ---: |
| Run 08 | 7 / 19 | 57 / 67 |
| Run 09 | 16 / 19 | 55 / 67 |
| Run 10 | 13 / 19 | 57 / 67 |

Run 10 predicted a lower steering value than run 09 on 362 of the 447 frames. Its changes favored some right-edge examples while weakening the rightward response in some left-edge examples. The labels depend on the visible yellow line, camera heading, and perspective; steering sign alone does not measure recovery. The frames include repeated visits to the same stretches, and separate drives follow different positions and timestamps.

Comparing runs 08, 09, and 10 shows why it helps to inspect both steering directions alongside average validation error.

### Recent training runs

The newer runs use the shorter `training_outputs` directory prefix. These names are separate from the older `training_outputs_smooth_center_shift_weighted_*` runs listed above.

| Local run directory | Logged epochs | Best epoch | Validation MSE | Validation MAE |
| --- | ---: | ---: | ---: | ---: |
| `training_outputs_02` | 40 | 31 | 0.017036 | 0.080331 |
| `training_outputs_03` | 40 | 30 | 0.017033 | 0.081409 |
| `training_outputs_04` | 5 | 5 | 0.018673 | 0.080812 |
| `training_outputs_05` | 35 | 31 | 0.017090 | 0.080487 |
| `training_outputs_06` | 40 | 31 | 0.017091 | 0.080488 |

Each row is calculated from that run's local `training_log.csv`, using its lowest `val_loss`. The shorter logs are reported with the number of epochs actually recorded. Historical CSV files contain metrics rather than full configuration snapshots; the current defaults above describe the current source code.

The latest root `model.h5` matches `training_outputs_06/model.h5`. That run recorded 40 epochs and selected epoch 31. To test the saved checkpoint directly, use a fresh trial name:

```bash
python drive.py training_outputs_06/model.h5 trial_06_new --project-controller
```

The recent telemetry records can also be matched to their checkpoints using the saved SHA-256 values:

| Trial directory | Matching checkpoint directory | Telemetry rows | Last logged time |
| --- | --- | ---: | ---: |
| `online_shift_07` | `training_outputs_02` | 2,727 | 284.719 s |
| `online_shift_09` | `training_outputs_06` | 2,878 | 291.250 s |

These times are elapsed timestamps from the recorded drives. Comparisons between separate drives also need to account for their different vehicle positions and camera views.

### Current implementation and lessons learned

The implementation now makes the timing of online augmentation explicit: `model.fit()` supplies the epoch number through a callback, and the sequence prepares that epoch's parameters before serving batches. This is especially relevant when using multiple data-loading workers. Startup output also lists the active augmentation probabilities, crop range, and worker count so the configuration can be checked before a run.

Training uses the combined targets, while validation uses the original recorded commands, so their curves measure different target conditions. The recent metrics continue to reinforce the need to inspect steering behavior alongside average error.

The main lesson for me has been to examine how data is prepared and when augmentation happens, as well as tune the model. I now understand why one-time augmentation and online augmentation give different training experiences, and why image changes must remain consistent with steering targets. The experiments also show why a small change in one metric needs to be checked against the model's actual steering behavior.
