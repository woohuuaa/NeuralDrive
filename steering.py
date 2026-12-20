"""Generate steering targets from recorded commands and the road ahead."""
from datetime import datetime

import cv2
import numpy as np


def smooth_steering(rows):
    """Smooth recorded commands within a seven-frame window bounded by capture time."""
    times = []
    angles = []
    for path, steering in rows:
        # The filename starts with "center_" followed by the capture time.
        time_text = path.stem[7:]
        photo_time = datetime.strptime(time_text, "%Y_%m_%d_%H_%M_%S_%f")
        times.append(photo_time.timestamp())
        angles.append(steering)

    times = np.asarray(times, dtype=np.float64)
    angles = np.asarray(angles, dtype=np.float32)
    smoothed = angles.copy()

    # Use up to three frames before and after the current frame.
    for i in range(len(rows)):
        start = max(0, i - 3)
        stop = min(len(rows), i + 4)
        window_times = times[start:stop]
        window_angles = angles[start:stop]

        # Exclude frames separated by a gap in the recording.
        seconds_apart = np.abs(window_times - times[i])
        close_in_time = seconds_apart < 0.31
        nearby_angles = window_angles[close_in_time]

        average = np.mean(nearby_angles)
        recorded_part = 0.2 * angles[i]
        average_part = 0.8 * average
        smoothed[i] = recorded_part + average_part

    return smoothed


def estimate_road_centers(images):
    """Return one center-based steering estimate per frame, in capture order."""
    center = np.empty(len(images), dtype=np.float32)
    for i, rgb in enumerate(images):
        center[i] = road_center_steering(rgb)
    return center


def _road_mask(rgb):
    """Estimate a pavement mask from a near-field sample in each frame."""
    lab = cv2.GaussianBlur(rgb, (5, 5), 0)
    lab = cv2.cvtColor(lab, cv2.COLOR_RGB2LAB)
    lab = lab.astype(np.float32)
    sample = lab[104:127, 123:197, :]
    sample = sample.reshape(-1, 3)
    asphalt_color = np.median(sample, axis=0)

    # Allow more variation in lightness than in the two Lab color channels.
    delta = lab - asphalt_color
    lightness = delta[:, :, 0] / 47
    green_red = delta[:, :, 1] / 4.2
    blue_yellow = delta[:, :, 2] / 6.5
    distance = lightness**2 + green_red**2 + blue_yellow**2
    asphalt = distance < 1.5
    asphalt = asphalt.astype(np.uint8)
    kernel = np.ones((3, 5), dtype=np.uint8)
    asphalt = cv2.morphologyEx(asphalt, cv2.MORPH_CLOSE, kernel)

    return asphalt


def _road_midpoints(asphalt):
    """Select a plausible road span at each sampled row using width and position."""
    points = []
    for y in range(75, 103, 3):
        three_rows = asphalt[y - 1:y + 2]
        road_votes = three_rows.sum(axis=0)
        road = road_votes >= 2

        # Mark both ends as off-road so each left edge has a matching right edge.
        padded = np.pad(road, 1, constant_values=False)
        changes = padded[1:] != padded[:-1]
        edge_positions = np.flatnonzero(changes)
        edges = edge_positions.reshape(-1, 2)

        expected_width = np.clip((y - 59) * 6, 40, 280)
        min_width = 0.48 * expected_width
        max_width = 1.7 * expected_width
        best_score = float("inf")
        best_middle = None
        for left, right in edges:
            width = right - left
            if width < min_width or width > max_width:
                continue
            if left <= 1 or right >= 319:
                continue
            middle = (left + right) / 2
            width_error = abs(width - expected_width) / expected_width
            center_error = abs(middle - 160) / 160
            score = width_error + 0.5 * center_error
            if score < best_score:
                best_score = score
                best_middle = middle

        if best_middle is not None:
            points.append((y, best_middle))
    return points


def road_center_steering(rgb):
    """Estimate steering from the fitted road center at the farthest reliable row."""
    asphalt = _road_mask(rgb)
    points = _road_midpoints(asphalt)
    if len(points) < 4:
        return np.nan

    points = np.asarray(points)
    rows = points[:, 0]
    centers = points[:, 1]
    line = np.polyfit(rows, centers, 1)
    fitted_centers = np.polyval(line, rows)

    # Discard outliers and fit again using the remaining road points.
    errors = centers - fitted_centers
    median_error = np.median(errors)
    deviations = np.abs(errors - median_error)
    deviations = np.round(deviations, 10)
    keep = deviations < 9
    kept_rows = rows[keep]
    if len(kept_rows) < 4:
        return np.nan

    near_row = np.max(kept_rows)
    far_row = np.min(kept_rows)
    if near_row - far_row < 8:
        return np.nan

    kept_centers = centers[keep]
    slope, intercept = np.polyfit(kept_rows, kept_centers, 1)
    if abs(slope) > 7:
        return np.nan

    far_center = slope * far_row + intercept
    center_offset = far_center - 160
    steering = 0.005 * center_offset
    steering = np.clip(steering, -0.8, 0.8)
    return float(steering)
