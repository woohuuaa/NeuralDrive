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

The checkpoint with the lowest validation MSE is saved as that run's `model.h5`. After training, it is copied to the project-root `model.h5`, replacing the previous root checkpoint. Keep a separate copy of any model you want to preserve. CSV epoch numbers start at zero; plots start at one.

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
