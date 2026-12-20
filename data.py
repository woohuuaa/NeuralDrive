"""Load center-camera frames and prepare training and validation data."""
import csv
from math import ceil
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import Sequence

PROJECT_DIR = Path(__file__).resolve().parent
DRIVING_LOG_PATH = PROJECT_DIR / "driving_log.csv"
IMAGE_DIR = PROJECT_DIR / "IMG"
HORIZONTAL_SHIFT_PROBABILITY = 0.80

# Pavement bounds in normalized OpenCV YUV.
MIN_ROAD_YUV = np.array([50, 111, 124], dtype=np.float32) / 255
MAX_ROAD_YUV = np.array([218, 126, 146], dtype=np.float32) / 255
ROAD_PATCH_LEFTS = (66, 36, 96)
ROAD_PATCH_HEIGHT = 31
ROAD_PATCH_WIDTH = 58
ROAD_YUV_CHANGE = np.array([30, -4, 8], dtype=np.float32) / 255


def load_driving_rows(csv_path=DRIVING_LOG_PATH, image_dir=IMAGE_DIR):
    """Pair center-camera frames with recorded steering commands in capture order."""
    rows = []
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        for line, row in enumerate(csv.reader(stream), start=1):
            if len(row) < 4:
                raise ValueError(f"Row {line}: expected at least 4 columns")
            camera_path = row[0].strip()
            camera_path = camera_path.replace("\\", "/")
            name = Path(camera_path).name
            path = image_dir / name
            if not path.is_file():
                raise FileNotFoundError(f"Row {line}: missing {path}")
            try:
                steering = float(row[3])
            except ValueError as error:
                raise ValueError(f"Row {line}: invalid steering {row[3]!r}") from error
            rows.append((path, steering))
    if not rows:
        raise ValueError(f"No driving rows found in {csv_path}")
    return rows


def split_rows_by_chunk(rows, validation_split, chunk_size, seed):
    """Split contiguous frame groups to reduce leakage between training and validation."""
    chunks = []
    for start in range(0, len(rows), chunk_size):
        chunk = rows[start:start + chunk_size]
        chunks.append(chunk)

    chunk_ids = range(len(chunks))
    _, validation_ids = train_test_split(chunk_ids, test_size=validation_split, random_state=seed)
    validation_ids = set(validation_ids)

    # Keep the original time order for steering smoothing.
    train = []
    val = []
    for i, chunk in enumerate(chunks):
        if i in validation_ids:
            val.extend(chunk)
        else:
            train.extend(chunk)
    return train, val


def load_rgb_image(image_path):
    """Decode a camera frame in the RGB channel order used by the simulator."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def load_training_images(rows):
    """Keep full-resolution RGB frames for road geometry and random crops."""
    images = []
    for path, _ in rows:
        image = load_rgb_image(path)
        images.append(image)
    return images


def preProcessing(img, vertical_shift=0):
    """Move the training crop up in source pixels. Validation keeps rows 60 to 134."""
    start_row = 60 - vertical_shift
    end_row = start_row + 75
    img = img[start_row:end_row, :, :]
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.resize(img, (200, 66))
    img = img / 255

    return img


def load_validation_data(rows):
    """Return preprocessed frames and their original steering commands."""
    images = np.empty((len(rows), 66, 200, 3), dtype=np.float32)
    steering = np.empty(len(rows), dtype=np.float32)
    for i in range(len(rows)):
        path, recorded_steering = rows[i]
        img = load_rgb_image(path)
        images[i] = preProcessing(img)
        steering[i] = recorded_steering
    return images, steering


class TrainingBatches(Sequence):
    """Sample transformations per source frame before shuffling each epoch."""

    def __init__(
        self, images, combined, *, batch_size, seed, flip_fraction, max_vertical_shift,
        online_road_color=False, road_color_probability=0.5, color_jitter_probability=0.0,
    ):
        super().__init__()
        if len(images) != len(combined):
            raise ValueError("Each training image needs one steering target.")

        if not 0 <= road_color_probability <= 1:
            raise ValueError("Road color probability must be between 0 and 1.")
        if not 0 <= color_jitter_probability <= 1:
            raise ValueError("Color jitter probability must be between 0 and 1.")

        self.images = images
        self.combined = combined
        self.max_vertical_shift = max_vertical_shift
        self.image_count = len(images)
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

        self.online_road_color = online_road_color
        self.road_color_probability = road_color_probability
        self.color_jitter_probability = color_jitter_probability
        self.flip_fraction = flip_fraction
        self.shuffle_rng = np.random.default_rng(seed)
        # Keras reads a sample batch before the first epoch begins.
        self._prepare_epoch()

    def on_epoch_begin(self, epoch, logs=None):
        """Use the epoch from model.fit, since workers can trigger extra Sequence.on_epoch_end calls."""
        if epoch == self.epoch:
            return
        self.epoch = epoch
        self._prepare_epoch()

    def _prepare_epoch(self):
        # Sample in the original order so repeated batch requests give the same result.
        epoch_seed = self.seed + self.epoch
        self.shift_matrices, self.shifted_steering = sample_road_shifts(
            self.combined,
            epoch_seed,
        )

        self.vertical_shifts = sample_vertical_shifts(
            self.image_count,
            self.max_vertical_shift,
            epoch_seed,
        )

        if self.epoch == 0 or self.online_road_color:
            self.road_colors = sample_road_colors(
                self.images,
                epoch_seed,
                self.road_color_probability,
                self.online_road_color,
            )

        self.color_jitters = sample_color_jitter(
            self.image_count,
            epoch_seed,
            self.color_jitter_probability,
        )

        # Use a separate random stream for flips, independent of shifts and colors.
        flip_seed = [epoch_seed, 4]
        flip_indices = select_flip_indices(self.image_count, flip_seed, self.flip_fraction)
        self.flip_mask = np.zeros(self.image_count, dtype=bool)
        self.flip_mask[flip_indices] = True

        self.image_order = self.shuffle_rng.permutation(self.image_count)

    def __len__(self):
        # Count the last batch even if it is smaller than the others.
        return ceil(self.image_count / self.batch_size)

    def __getitem__(self, batch_index):
        start = batch_index * self.batch_size
        stop = start + self.batch_size
        batch_indices = self.image_order[start:stop]

        batch_images = np.empty((len(batch_indices), 66, 200, 3), dtype=np.float32)
        batch_steering = self.shifted_steering[batch_indices]

        for position, image_index in enumerate(batch_indices):
            # A vertical crop changes the view but leaves steering unchanged.
            vertical_shift = self.vertical_shifts[image_index]
            image = preProcessing(self.images[image_index], vertical_shift)
            image = image.astype(np.float32)

            # Check the pavement before jitter changes the full frame.
            road_color = self.road_colors[image_index]
            image = augment_road_color(image, road_color, vertical_shift, self.online_road_color)
            image = apply_color_jitter(image, self.color_jitters[image_index])

            matrix = self.shift_matrices[image_index]
            batch_images[position] = apply_road_shift(image, matrix)

        batch_flip_mask = self.flip_mask[batch_indices]
        horizontal_flip(batch_images, batch_steering, selected=batch_flip_mask)

        return batch_images, batch_steering


def find_road_patches(image, top, candidates):
    """Check all candidate patches before applying any color changes."""
    valid_lefts = []
    bottom = top + ROAD_PATCH_HEIGHT
    for left in candidates:
        right = left + ROAD_PATCH_WIDTH
        patch = image[top:bottom, left:right]
        if patch.size == 0:
            continue
        road_pixels = cv2.inRange(patch, MIN_ROAD_YUV, MAX_ROAD_YUV)
        if np.all(road_pixels):
            valid_lefts.append(left)
    return valid_lefts


def sample_road_colors(images, seed, probability=0.5, online=False):
    """Sample frames and strengths with one shared, feathered mask."""
    road_mask = np.zeros((ROAD_PATCH_HEIGHT, ROAD_PATCH_WIDTH), dtype=np.float32)
    road_mask[4:-4, 4:-4] = 1.0
    road_mask = cv2.GaussianBlur(road_mask, (9, 9), 0, borderType=cv2.BORDER_CONSTANT)

    if online:
        rng = np.random.default_rng([seed, 2])
    else:
        # Reproduce the original fixed selection for baseline comparisons.
        rng = np.random.default_rng(seed)

    road_colors = [None] * len(images)
    for i, rgb in enumerate(images):
        if rng.random() < 1.0 - probability:
            continue

        if online:
            # Keep the same random draws as the single-patch experiment.
            candidates = rng.permutation(ROAD_PATCH_LEFTS)
        else:
            image = preProcessing(rgb).astype(np.float32)
            valid_lefts = find_road_patches(image, 27, ROAD_PATCH_LEFTS)
            if not valid_lefts:
                continue
            candidates = (valid_lefts[0],)

        strength = rng.uniform(0.4, 1.0)
        road_colors[i] = (candidates, strength, road_mask)

    return road_colors


def augment_road_color(image, road_color, vertical_shift, online=False):
    """Use the strongest mask value at each pixel so overlaps never stack."""
    if road_color is None:
        return image

    candidates, strength, road_mask = road_color
    row_shift = round(vertical_shift * 66 / 75)
    top = 27 + row_shift
    if online:
        candidates = find_road_patches(image, top, candidates)
        if not candidates:
            return image

    rows = image[top:top + ROAD_PATCH_HEIGHT]
    visible_mask = road_mask[:rows.shape[0]]
    combined_mask = np.zeros(rows.shape[:2], dtype=np.float32)
    for left in candidates:
        right = left + ROAD_PATCH_WIDTH
        region = combined_mask[:, left:right]
        region[:] = np.maximum(region, visible_mask)

    # Combine the masks before applying the signed YUV offsets.
    color_change = combined_mask[:, :, None] * ROAD_YUV_CHANGE
    rows[:] = np.clip(rows + strength * color_change, 0, 1)
    return image


def sample_color_jitter(image_count, seed, probability):
    """Sample independent full-frame adjustments for the current epoch."""
    rng = np.random.default_rng([seed, 3])
    jitters = [None] * image_count
    for i in range(image_count):
        if rng.random() >= probability:
            continue
        brightness = rng.uniform(0.92, 1.08)
        contrast = rng.uniform(0.95, 1.05)
        saturation = rng.uniform(0.90, 1.10)
        jitters[i] = (brightness, contrast, saturation)
    return jitters


def apply_color_jitter(image, jitter):
    """Adjust normalized YUV without moving landmarks or changing steering."""
    if jitter is None:
        return image

    brightness, contrast, saturation = jitter
    luminance = image[:, :, 0]
    mean = luminance.mean()
    adjusted = (luminance - mean) * contrast + mean
    image[:, :, 0] = adjusted * brightness

    # OpenCV encodes neutral U and V as 128 before normalization.
    neutral = 128 / 255
    chroma = image[:, :, 1:]
    image[:, :, 1:] = (chroma - neutral) * saturation + neutral
    np.clip(image, 0, 1, out=image)
    return image


def sample_vertical_shifts(image_count, max_shift, seed):
    """Sample a crop offset from zero to max_shift for each source image."""
    # Keep crop offsets independent of horizontal shifts and batch order.
    rng = np.random.default_rng([seed, 1])
    vertical_shifts = rng.integers(
        low=0,
        high=max_shift + 1,
        size=image_count,
    )
    return vertical_shifts


def sample_road_shifts(steering, seed):
    """Choose one shift and steering target per source image for this epoch."""
    rng = np.random.default_rng(seed)
    shift_matrices = [None] * len(steering)
    shifted_steering = steering.copy()

    far_row = 9
    bottom_row = 65
    row_distance = bottom_row - far_row

    for i in range(len(steering)):
        if rng.random() >= HORIZONTAL_SHIFT_PROBABILITY:
            continue

        bottom_extra_shift = rng.uniform(-54, 54)
        far_road_shift = rng.uniform(-14, 14)

        # OpenCV measures rows from zero. Anchor the far-road shift at row 9.
        shift_per_row = bottom_extra_shift / row_distance
        top_row_shift = far_road_shift - far_row * shift_per_row
        shift_matrices[i] = np.array([
            [1, shift_per_row, top_row_shift],
            [0, 1, 0],
        ], dtype=np.float32)

        bottom_correction = 0.0045 * bottom_extra_shift
        far_correction = 0.009 * far_road_shift
        correction = bottom_correction + far_correction
        shifted_steering[i] = steering[i] + correction

    shifted_steering = np.clip(shifted_steering, -1, 1)
    return shift_matrices, shifted_steering


def apply_road_shift(image, matrix):
    """Shift a single frame without modifying the original image."""
    pixels = np.rint(image * 255)
    pixels = pixels.astype(np.uint8)

    if matrix is not None:
        pixels = cv2.warpAffine(
            pixels,
            matrix,
            (200, 66),
            borderMode=cv2.BORDER_REPLICATE,
        )

    image = pixels.astype(np.float32)
    image = image / 255
    return image


def select_flip_indices(count, seed, fraction):
    """Select distinct source frames to mirror for the current epoch."""
    rng = np.random.default_rng(seed)
    flip_count = int(count * fraction)
    selected = rng.choice(count, size=flip_count, replace=False)
    return selected


def flip_image(image, steering):
    """Mirror one frame or a batch and reverse the steering direction."""
    # Width is the second-to-last axis for both HWC and NHWC images.
    image = np.flip(image, axis=-2)
    steering = -steering
    return image, steering


def apply_road_shifts(images, transforms):
    """Apply precomputed shifts to a full image array in place."""
    for i, matrix in enumerate(transforms):
        images[i] = apply_road_shift(images[i], matrix)


def shift_road_image(images, steering, seed):
    """Shift a full set of images and targets in place for offline experiments."""
    matrices, shifted_steering = sample_road_shifts(steering, seed)
    apply_road_shifts(images, matrices)
    steering[:] = shifted_steering
    return images, steering


def horizontal_flip(images, steering, seed=None, fraction=0.25, *, selected=None):
    """Mirror the images and steering targets selected by indices or a boolean mask."""
    if selected is None:
        selected = select_flip_indices(len(images), seed, fraction)

    selected_images = images[selected]
    selected_steering = steering[selected]
    flipped_images, flipped_steering = flip_image(selected_images, selected_steering)

    images[selected] = flipped_images
    steering[selected] = flipped_steering
    return images, steering
