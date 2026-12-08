"""Reconocimiento de caracteres de matrículas usando UC3M-LP, HOG y SVM."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from time import perf_counter
from typing import TypedDict

import joblib
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage
from sklearn.metrics import accuracy_score
from sklearn.svm import LinearSVC

from plate_ocr_visualization import (
    plot_dataset_info,
    plot_example_steps,
    plot_evaluation,
    plot_image_prediction,
)


PROJECT_DIR = Path(__file__).parent
DATASET_DIR = PROJECT_DIR.parent / "datasets" / "UC3M-LP"
OUTPUT_DIR = PROJECT_DIR / "outputs"
MODEL_PATH = PROJECT_DIR / "artifacts" / "plate_character_svm.joblib"

CHAR_WIDTH = 24
CHAR_HEIGHT = 32
CELL_SIZE = 4
ORIENTATION_BINS = 9
DETECTION_MAX_SIDE = 1000
PLATE_FEATURE_WIDTH = 64
PLATE_FEATURE_HEIGHT = 16
PLATE_ASPECT_RATIOS = (1.2, 2.2, 3.2, 4.2, 5.0)
DETECTOR_SCORE_THRESHOLD = 0.0
CHARACTER_CENTER_FRACTIONS = (0.14, 0.28, 0.48, 0.72, 0.88)


class PlateDetection(TypedDict):
    box: tuple[int, int, int, int]
    score: float


def _hog_features(
    image: Image.Image,
    width: int,
    height: int,
) -> np.ndarray:
    gray = ImageOps.grayscale(image).resize(
        (width, height), Image.Resampling.LANCZOS
    )
    pixels = np.asarray(gray, dtype=np.float32) / 255.0
    gradient_y, gradient_x = np.gradient(pixels)
    magnitude = np.hypot(gradient_x, gradient_y)
    angle = np.degrees(np.arctan2(gradient_y, gradient_x)) % 180

    cell_rows = height // CELL_SIZE
    cell_columns = width // CELL_SIZE
    cell_y, cell_x = np.indices((height, width))
    bins = np.floor(angle * ORIENTATION_BINS / 180).astype(int)
    bins = np.minimum(bins, ORIENTATION_BINS - 1)
    histogram_indices = (
        (cell_y // CELL_SIZE * cell_columns + cell_x // CELL_SIZE)
        * ORIENTATION_BINS
        + bins
    )
    histograms = np.bincount(
        histogram_indices.ravel(),
        weights=magnitude.ravel(),
        minlength=cell_rows * cell_columns * ORIENTATION_BINS,
    ).reshape(cell_rows, cell_columns, ORIENTATION_BINS)

    blocks: list[np.ndarray] = []
    for row in range(cell_rows - 1):
        for column in range(cell_columns - 1):
            block = histograms[row : row + 2, column : column + 2].ravel().copy()
            block /= np.sqrt(np.dot(block, block) + 1e-6)
            block = np.minimum(block, 0.2)
            block /= np.sqrt(np.dot(block, block) + 1e-6)
            blocks.append(block)
    return np.concatenate(blocks)


def hog_features(character: Image.Image) -> np.ndarray:
    """Calcula HOG para clasificar un recorte de carácter."""
    return _hog_features(character, CHAR_WIDTH, CHAR_HEIGHT)


def plate_hog_features(plate: Image.Image) -> np.ndarray:
    """Calcula HOG para decidir si una ventana de imagen contiene una matrícula."""
    normalized = ImageOps.autocontrast(ImageOps.grayscale(plate), cutoff=1)
    return _hog_features(normalized, PLATE_FEATURE_WIDTH, PLATE_FEATURE_HEIGHT)


def _plate_box(polygon: list[list[int]], image: Image.Image) -> tuple[int, int, int, int]:
    points = np.asarray(polygon, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError("La anotación de matrícula necesita al menos 3 puntos.")
    padding_x = round(float(np.ptp(points[:, 0])) * 0.06)
    padding_y = round(float(np.ptp(points[:, 1])) * 0.12)
    return (
        max(0, int(points[:, 0].min()) - padding_x),
        max(0, int(points[:, 1].min()) - padding_y),
        min(image.width, int(points[:, 0].max()) + padding_x),
        min(image.height, int(points[:, 1].max()) + padding_y),
    )


def _plate_crop(image: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    return image.crop(box)


def detect_plate(
    source: Image.Image,
    detector: LinearSVC,
) -> PlateDetection | None:
    """Localiza una región de matrícula antes de segmentar sus caracteres."""
    scale = min(1.0, DETECTION_MAX_SIDE / max(source.size))
    detection_size = (
        max(1, round(source.width * scale)),
        max(1, round(source.height * scale)),
    )
    image = ImageOps.autocontrast(
        ImageOps.grayscale(source).resize(
            detection_size, Image.Resampling.LANCZOS
        ),
        cutoff=1,
    )
    gray = np.asarray(image)
    if gray.std() < 5:
        return None

    image_height, image_width = gray.shape
    short_side = min(image_height, image_width)
    window_size = max(15, min(61, round(short_side / 15)))
    if window_size % 2 == 0:
        window_size += 1
    local_mean = ndimage.uniform_filter(gray.astype(np.float32), size=window_size)
    text_mask = gray < local_mean - max(8.0, float(gray.std()) * 0.06)
    integral = np.pad(
        text_mask.astype(np.int64).cumsum(axis=0).cumsum(axis=1),
        ((1, 0), (1, 0)),
    )
    components, component_count = ndimage.label(
        text_mask, structure=np.ones((3, 3), dtype=bool)
    )
    if component_count == 0:
        return None
    component_sizes = np.bincount(components.ravel())
    min_component_height = max(4, round(short_side * 0.006))
    max_component_height = max(
        min_component_height + 1, round(short_side * 0.16)
    )
    anchors: list[tuple[int, int, int, int]] = []
    for component_id, bounds in enumerate(ndimage.find_objects(components), start=1):
        if bounds is None:
            continue
        y_slice, x_slice = bounds
        x1, x2 = x_slice.start, x_slice.stop
        y1, y2 = y_slice.start, y_slice.stop
        width, height = x2 - x1, y2 - y1
        area = component_sizes[component_id]
        if (
            min_component_height <= height <= max_component_height
            and width <= 1.2 * height
            and area >= max(3, round(width * height * 0.03))
        ):
            anchors.append((x1, y1, x2, y2))
    anchors.sort(
        key=lambda box: component_sizes[components[box[1], box[0]]],
        reverse=True,
    )
    anchors = anchors[:60]

    character_components: list[tuple[int, int, int, int, int]] = []
    for component_id, bounds in enumerate(ndimage.find_objects(components), start=1):
        if bounds is None:
            continue
        y_slice, x_slice = bounds
        x1, x2 = x_slice.start, x_slice.stop
        y1, y2 = y_slice.start, y_slice.stop
        width, height = x2 - x1, y2 - y1
        if (
            max(7, round(image_height * 0.008)) <= height
            <= max(8, round(image_height * 0.13))
            and 0.12 * height <= width <= 1.05 * height
            and component_sizes[component_id]
            >= max(6, round(width * height * 0.04))
        ):
            character_components.append((x1, y1, x2, y2, component_id))

    grouped_proposals: dict[tuple[int, int, int, int], float] = {}
    seen_groups: set[tuple[int, ...]] = set()
    for seed in character_components:
        seed_height = seed[3] - seed[1]
        seed_center_y = (seed[1] + seed[3]) / 2
        nearby = [
            item
            for item in character_components
            if 0.55 * seed_height <= item[3] - item[1] <= 1.7 * seed_height
            and abs((item[1] + item[3]) / 2 - seed_center_y) <= 1.8 * seed_height
            and abs((item[0] + item[2]) / 2 - (seed[0] + seed[2]) / 2)
            <= 10 * seed_height
        ]
        nearby.sort(key=lambda item: item[0])
        component_groups: list[list[tuple[int, int, int, int, int]]] = []
        current_group: list[tuple[int, int, int, int, int]] = []
        for item in nearby:
            if current_group:
                typical_height = float(
                    np.median(
                        [member[3] - member[1] for member in current_group]
                    )
                )
                if item[0] - current_group[-1][2] > 1.8 * typical_height:
                    component_groups.append(current_group)
                    current_group = []
            current_group.append(item)
        if current_group:
            component_groups.append(current_group)

        for component_group in component_groups:
            for start in range(max(0, len(component_group) - 4)):
                group = component_group[start : start + 5]
                group_key = tuple(sorted(item[4] for item in group))
                if group_key in seen_groups:
                    continue
                seen_groups.add(group_key)
                heights = np.asarray([item[3] - item[1] for item in group])
                centers_x = np.asarray(
                    [(item[0] + item[2]) / 2 for item in group]
                )
                centers_y = np.asarray(
                    [(item[1] + item[3]) / 2 for item in group]
                )
                if np.any(np.diff(centers_x) <= 0):
                    continue
                gaps = np.asarray(
                    [right[0] - left[2] for left, right in zip(group, group[1:])]
                )
                row_fit = np.polyval(
                    np.polyfit(centers_x, centers_y, 1), centers_x
                )
                height_score = max(
                    0.0, 1.0 - float(heights.std() / max(heights.mean(), 1))
                )
                row_score = max(
                    0.0,
                    1.0
                    - float(np.std(centers_y - row_fit) / max(heights.mean(), 1)),
                )
                gap_score = max(
                    0.0, 1.0 - float(gaps.std() / max(heights.mean(), 1))
                )
                group_width = group[-1][2] - group[0][0]
                aspect_ratio = group_width / max(float(heights.mean()), 1)
                if not 2.0 <= aspect_ratio <= 7.5:
                    continue
                aspect_score = max(
                    0.0, 1.0 - abs(aspect_ratio - 4.8) / 4.8
                )
                geometry_score = (
                    0.25 * height_score
                    + 0.2 * row_score
                    + 0.15 * gap_score
                    + 0.1 * aspect_score
                )
                padding_x = round(0.6 * float(heights.mean()))
                padding_y = round(0.3 * float(heights.mean()))
                box = (
                    max(0, group[0][0] - padding_x),
                    max(0, min(item[1] for item in group) - padding_y),
                    min(image_width, group[-1][2] + padding_x),
                    min(image_height, max(item[3] for item in group) + padding_y),
                )
                grouped_proposals[box] = max(
                    grouped_proposals.get(box, 0.0), geometry_score
                )

    candidate_boxes = sorted(
        grouped_proposals,
        key=grouped_proposals.__getitem__,
        reverse=True,
    )[:120]

    proposals_by_anchor: list[list[tuple[tuple[int, int, int, int], float]]] = []
    for anchor_x1, anchor_y1, anchor_x2, anchor_y2 in anchors:
        anchor_height = anchor_y2 - anchor_y1
        center_x = (anchor_x1 + anchor_x2) / 2
        center_y = (anchor_y1 + anchor_y2) / 2
        anchor_proposals: dict[tuple[int, int, int, int], float] = {}
        for height_multiplier in (1.5, 2.0, 2.5):
            candidate_height = max(12, round(anchor_height * height_multiplier))
            if candidate_height > round(short_side * 0.55):
                continue
            for aspect_ratio in PLATE_ASPECT_RATIOS:
                candidate_width = round(candidate_height * aspect_ratio)
                if candidate_width > image_width or candidate_height > image_height:
                    continue
                area = candidate_width * candidate_height
                for horizontal_fraction in (0.1, 0.3, 0.5, 0.7, 0.9):
                    for vertical_offset in (-0.12, 0.0, 0.12):
                        x1 = round(center_x - candidate_width * horizontal_fraction)
                        y1 = round(center_y - candidate_height * (0.5 - vertical_offset))
                        x1 = min(max(x1, 0), image_width - candidate_width)
                        y1 = min(max(y1, 0), image_height - candidate_height)
                        x2 = x1 + candidate_width
                        y2 = y1 + candidate_height
                        dark_pixels = int(
                            integral[y2, x2]
                            - integral[y1, x2]
                            - integral[y2, x1]
                            + integral[y1, x1]
                        )
                        density = float(dark_pixels) / area
                        if density < 0.015 or density > 0.5:
                            continue
                        density_score = min(density / 0.08, 1.0) * max(
                            0.0, 1.0 - density / 0.5
                        )
                        box = (x1, y1, x2, y2)
                        anchor_proposals[box] = max(
                            anchor_proposals.get(box, 0.0), density_score
                        )
        proposals_by_anchor.append(
            sorted(
                anchor_proposals.items(),
                key=lambda proposal: proposal[1],
                reverse=True,
            )[:8]
        )

    if not proposals_by_anchor and not candidate_boxes:
        return None
    anchor_candidate_count = 0
    for proposal_index in range(8):
        for anchor_proposals in proposals_by_anchor:
            if proposal_index >= len(anchor_proposals):
                continue
            box = anchor_proposals[proposal_index][0]
            if any(
                box == accepted for accepted in candidate_boxes
            ):
                continue
            candidate_boxes.append(box)
            anchor_candidate_count += 1
            if anchor_candidate_count == 120:
                break
        if anchor_candidate_count == 120:
            break
    if not candidate_boxes:
        return None

    features = np.asarray(
        [plate_hog_features(image.crop(box)) for box in candidate_boxes],
        dtype=np.float32,
    )
    scores = detector.decision_function(features)
    best_index = int(np.argmax(scores))
    best_score = float(scores[best_index])
    best_box = candidate_boxes[best_index]
    if best_score <= DETECTOR_SCORE_THRESHOLD:
        return None

    return {
        "box": tuple(round(value / scale) for value in best_box),
        "score": best_score,
    }


def _segment_plate_characters(
    plate: Image.Image,
    plate_box: tuple[int, int, int, int],
    character_model: LinearSVC,
) -> list[tuple[int, int, int, int]]:
    """Segmenta cinco caracteres dentro de una región ya localizada."""
    gray = np.asarray(
        ImageOps.autocontrast(ImageOps.grayscale(plate), cutoff=1)
    )
    if gray.size == 0 or gray.std() < 5:
        return []

    window_size = max(3, min(15, round(min(gray.shape) / 3)))
    if window_size % 2 == 0:
        window_size += 1
    local_mean = ndimage.uniform_filter(gray.astype(np.float32), size=window_size)
    mask = gray < local_mean - max(6.0, float(gray.std()) * 0.04)
    mask = ndimage.binary_closing(mask, structure=np.ones((1, 3), dtype=bool))
    components, component_count = ndimage.label(
        mask, structure=np.ones((3, 3), dtype=bool)
    )
    if component_count == 0:
        return []

    plate_height, plate_width = gray.shape
    sizes = np.bincount(components.ravel())
    candidates: list[tuple[int, int, int, int, int]] = []
    for component_id, bounds in enumerate(ndimage.find_objects(components), start=1):
        if bounds is None:
            continue
        y_slice, x_slice = bounds
        x1, x2 = x_slice.start, x_slice.stop
        y1, y2 = y_slice.start, y_slice.stop
        width, height = x2 - x1, y2 - y1
        area = sizes[component_id]
        if (
            0.28 * plate_height <= height <= 0.98 * plate_height
            and 0.035 * plate_width <= width <= 0.24 * plate_width
            and area >= max(3, round(width * height * 0.05))
        ):
            candidates.append((x1, y1, x2, y2, component_id))

    candidates.sort(key=lambda item: sizes[item[4]], reverse=True)
    candidates = sorted(candidates[:12], key=lambda item: item[0])
    candidate_crops: list[Image.Image] = []
    for x1, y1, x2, y2, _ in candidates:
        padding = round(0.05 * (y2 - y1))
        candidate_crops.append(
            plate.crop(
                (
                    max(0, x1 - padding),
                    max(0, y1 - padding),
                    min(plate_width, x2 + padding),
                    min(plate_height, y2 + padding),
                )
            )
        )
    if candidate_crops:
        candidate_features = np.asarray(
            [hog_features(crop) for crop in candidate_crops], dtype=np.float32
        )
        decision_scores = character_model.decision_function(candidate_features)
        candidate_confidence = (
            np.max(decision_scores, axis=1)
            if decision_scores.ndim > 1
            else np.abs(decision_scores)
        )
    else:
        candidate_confidence = np.asarray([], dtype=np.float32)

    best_group: tuple[int, ...] | None = None
    best_cost = float("inf")
    for group_indices in combinations(range(len(candidates)), 5):
        group = [candidates[index] for index in group_indices]
        heights = np.asarray([item[3] - item[1] for item in group], dtype=float)
        centers_x = np.asarray([(item[0] + item[2]) / 2 for item in group])
        centers_y = np.asarray([(item[1] + item[3]) / 2 for item in group])
        gaps = np.asarray([right[0] - left[2] for left, right in zip(group, group[1:])])
        if np.any(np.diff(centers_x) <= 0):
            continue
        if np.any(gaps < -0.1 * heights.mean()):
            continue
        row_fit = np.polyval(np.polyfit(centers_x, centers_y, 1), centers_x)
        position_cost = float(
            np.mean(
                (
                    centers_x / plate_width
                    - np.asarray(CHARACTER_CENTER_FRACTIONS)
                )
                ** 2
            )
        )
        height_cost = float(heights.std() / max(heights.mean(), 1))
        row_cost = float(
            np.std(centers_y - row_fit) / max(heights.mean(), 1)
        )
        confidence = float(np.mean(candidate_confidence[list(group_indices)]))
        cost = (
            position_cost
            + 0.01 * height_cost
            + 0.01 * row_cost
            - 0.02 * confidence
        )
        if cost < best_cost:
            best_cost = cost
            best_group = group_indices

    if best_group is not None:
        average_height = float(
            np.mean(
                [candidates[index][3] - candidates[index][1] for index in best_group]
            )
        )
        padding_x = round(0.05 * average_height)
        padding_y = round(0.05 * average_height)
        local_boxes = [
            (
                max(0, candidates[index][0] - padding_x),
                max(0, candidates[index][1] - padding_y),
                min(plate_width, candidates[index][2] + padding_x),
                min(plate_height, candidates[index][3] + padding_y),
            )
            for index in best_group
        ]
    else:
        column_ink = mask.sum(axis=0)
        boundaries = [0]
        minimum_width = max(1, plate_width // 15)
        for segment in range(1, 5):
            target = round(plate_width * segment / 5)
            radius = max(1, round(plate_width * 0.08))
            lower = max(boundaries[-1] + minimum_width, target - radius)
            upper = min(
                plate_width - (5 - segment) * minimum_width,
                target + radius,
            )
            if lower >= upper:
                return []
            boundaries.append(
                min(range(lower, upper), key=lambda column: column_ink[column])
            )
        boundaries.append(plate_width)
        local_boxes = []
        for left, right in zip(boundaries, boundaries[1:]):
            rows, columns = np.nonzero(mask[:, left:right])
            if not len(columns):
                return []
            x1 = left + int(columns.min())
            x2 = left + int(columns.max()) + 1
            y1, y2 = int(rows.min()), int(rows.max()) + 1
            local_boxes.append((x1, y1, x2, y2))

    x_offset, y_offset = plate_box[:2]
    return [
        (
            x_offset + x1,
            y_offset + y1,
            x_offset + x2,
            y_offset + y2,
        )
        for x1, y1, x2, y2 in local_boxes
    ]


def predict_image(
    source: Image.Image,
    character_model: LinearSVC,
    plate_detector: LinearSVC,
) -> dict[str, object]:
    """Localiza una región y luego segmenta y reconoce sus caracteres."""
    detection = detect_plate(source, plate_detector)
    if detection is None:
        return {"detected": False, "text": "", "score": None}

    plate_box = detection["box"]
    character_boxes = _segment_plate_characters(
        source.crop(plate_box), plate_box, character_model
    )
    crops = [source.crop(box) for box in character_boxes]
    features = np.asarray([hog_features(crop) for crop in crops], dtype=np.float32)
    return {
        **detection,
        "detected": True,
        "character_boxes": character_boxes,
        "text": "".join(character_model.predict(features)) if crops else "",
    }


def _intersection_over_union(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
) -> float:
    intersection_width = max(0, min(first[2], second[2]) - max(first[0], second[0]))
    intersection_height = max(0, min(first[3], second[3]) - max(first[1], second[1]))
    intersection = intersection_width * intersection_height
    first_area = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    second_area = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def evaluate_full_pipeline(
    test: dict[str, object],
    character_model: LinearSVC,
    plate_detector: LinearSVC,
    iou_threshold: float = 0.5,
) -> dict[str, object]:
    """Evalúa detección y lectura automática sobre fotos completas de test."""
    image_results: list[dict[str, object]] = []
    groups = test["image_groups"]
    evaluation_start = perf_counter()
    for image_index, group in enumerate(groups, start=1):
        with Image.open(group["image_path"]) as image_file:
            prediction = predict_image(
                image_file.convert("RGB"), character_model, plate_detector
            )
        if image_index % 25 == 0 or image_index == len(groups):
            elapsed = perf_counter() - evaluation_start
            print(
                f"Evaluación del flujo completo: {image_index}/{len(groups)} fotos "
                f"({elapsed:.1f} s)",
                flush=True,
            )

        plates = group["plates"]
        overlaps = [
            _intersection_over_union(prediction["box"], plate["box"])
            for plate in plates
        ] if prediction["detected"] else []
        best_index = int(np.argmax(overlaps)) if overlaps else None
        best_iou = overlaps[best_index] if best_index is not None else 0.0
        localized = best_iou >= iou_threshold
        matched_plate = plates[best_index] if best_index is not None else None
        truth = matched_plate["truth"] if matched_plate is not None else ""
        exact = bool(localized and prediction["text"] == truth)
        image_results.append(
            {
                "image": group["image"],
                "image_path": group["image_path"],
                "plates": plates,
                "prediction": prediction,
                "iou": best_iou,
                "localized": localized,
                "truth": truth,
                "matched_plate": matched_plate,
                "exact": exact,
            }
        )

    image_count = len(image_results)
    annotated_results = [item for item in image_results if item["plates"]]
    localized_results = [
        item for item in annotated_results if item["localized"]
    ]
    predicted_count = sum(
        item["prediction"]["detected"] for item in image_results
    )
    precision = len(localized_results) / predicted_count if predicted_count else 0.0
    recall = (
        len(localized_results) / len(annotated_results) if annotated_results else 0.0
    )
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    exact_count = sum(item["exact"] for item in image_results)
    return {
        "image_results": image_results,
        "image_count": image_count,
        "localized_count": len(localized_results),
        "annotated_image_count": len(annotated_results),
        "predicted_count": predicted_count,
        "detector_precision": precision,
        "detector_recall": recall,
        "detector_f1": f1,
        "mean_iou": (
            float(np.mean([item["iou"] for item in localized_results]))
            if localized_results
            else 0.0
        ),
        "exact_count": exact_count,
        "end_to_end_rate": (
            exact_count / len(annotated_results) if annotated_results else 0.0
        ),
        "exact_given_localized": (
            exact_count / len(localized_results) if localized_results else 0.0
        ),
        "iou_threshold": iou_threshold,
    }


def read_split(split: str) -> dict[str, object]:
    """Carga las cajas de caracteres anotadas en un split y extrae sus HOG."""
    split_dir = DATASET_DIR / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"No existe la carpeta del split: {split_dir}")

    features: list[np.ndarray] = []
    labels: list[str] = []
    crops: list[np.ndarray] = []
    plate_groups: list[dict[str, object]] = []
    image_groups: list[dict[str, object]] = []
    detector_features: list[np.ndarray] = []
    detector_labels: list[int] = []
    skipped_images = 0
    plate_count = 0

    annotation_paths = sorted(split_dir.glob("*.json"))
    print(f"\nCargando {split}: {len(annotation_paths)} anotaciones...", flush=True)
    for annotation_path in annotation_paths:
        # En esta copia de UC3M-LP, el JPG correcto comparte nombre con el JSON;
        # el campo imagePath puede señalar al siguiente fichero.
        image_path = annotation_path.with_suffix(".jpg")
        if not image_path.is_file():
            print(f"Aviso: falta la imagen asociada: {image_path}")
            skipped_images += 1
            continue

        with annotation_path.open("r", encoding="utf-8") as file:
            annotation = json.load(file)

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            plates = annotation.get("lps", [])
            image_plates: list[dict[str, object]] = []
            detector_boxes: list[tuple[int, int, int, int]] = []
            positive_boxes: list[tuple[int, int, int, int]] = []
            for plate_index, plate in enumerate(plates):
                polygon = plate.get("poly_coord", [])
                if len(polygon) >= 3:
                    plate_box = _plate_box(polygon, image)
                    if plate_box[2] > plate_box[0] and plate_box[3] > plate_box[1]:
                        sorted_labels = sorted(
                            plate.get("characters", []),
                            key=lambda character: sum(
                                point[0] for point in character["bbox_coord"]
                            )
                            / len(character["bbox_coord"]),
                        )
                        image_plates.append(
                            {
                                "box": plate_box,
                                "truth": "".join(
                                    str(character["char_id"]).upper()
                                    for character in sorted_labels
                                ),
                                "polygon": [
                                    (int(point[0]), int(point[1]))
                                    for point in polygon
                                ],
                            }
                        )
                        detector_boxes.append(plate_box)
                        if split == "train":
                            positive_boxes.append(plate_box)
                            detector_features.append(
                                plate_hog_features(_plate_crop(image, plate_box))
                            )
                            detector_labels.append(1)

                ordered_characters = sorted(
                    plate.get("characters", []),
                    key=lambda character: sum(
                        point[0] for point in character["bbox_coord"]
                    )
                    / len(character["bbox_coord"]),
                )
                group_indices: list[int] = []
                group_labels: list[str] = []
                group_boxes: list[tuple[int, int, int, int]] = []

                for character in ordered_characters:
                    points = character["bbox_coord"]
                    x1 = max(0, min(point[0] for point in points))
                    y1 = max(0, min(point[1] for point in points))
                    x2 = min(image.width, max(point[0] for point in points))
                    y2 = min(image.height, max(point[1] for point in points))
                    if x2 <= x1 or y2 <= y1:
                        continue

                    crop = image.crop((x1, y1, x2, y2))
                    label = str(character["char_id"]).upper()
                    group_indices.append(len(features))
                    group_labels.append(label)
                    group_boxes.append((x1, y1, x2, y2))
                    gray_crop = ImageOps.grayscale(crop).resize(
                        (CHAR_WIDTH, CHAR_HEIGHT), Image.Resampling.LANCZOS
                    )
                    features.append(hog_features(crop))
                    labels.append(label)
                    crops.append(np.asarray(gray_crop))

                if group_indices:
                    plate_groups.append(
                        {
                            "indices": group_indices,
                            "truth": "".join(group_labels),
                            "image": annotation_path.stem,
                            "image_path": str(image_path),
                            "number": plate_index + 1,
                            "boxes": group_boxes,
                            "polygon": [(int(point[0]), int(point[1])) for point in polygon],
                        }
                    )
                    plate_count += 1

            if split == "train" and positive_boxes:
                rng = np.random.default_rng(
                    sum(ord(character) for character in annotation_path.stem)
                )
                for positive_box in positive_boxes:
                    x1, y1, x2, y2 = positive_box
                    positive_width = x2 - x1
                    positive_height = y2 - y1
                    aspect_ratio = positive_width / positive_height
                    for _ in range(2):
                        for _ in range(30):
                            candidate_width = round(
                                positive_width * rng.uniform(0.75, 1.25)
                            )
                            candidate_height = round(candidate_width / aspect_ratio)
                            if (
                                candidate_width >= image.width
                                or candidate_height >= image.height
                            ):
                                continue
                            candidate_x = int(
                                rng.integers(0, image.width - candidate_width)
                            )
                            candidate_y = int(
                                rng.integers(0, image.height - candidate_height)
                            )
                            candidate = (
                                candidate_x,
                                candidate_y,
                                candidate_x + candidate_width,
                                candidate_y + candidate_height,
                            )
                            overlaps_plate = False
                            for plate_x1, plate_y1, plate_x2, plate_y2 in detector_boxes:
                                intersection = max(
                                    0, min(candidate[2], plate_x2) - max(candidate[0], plate_x1)
                                ) * max(
                                    0, min(candidate[3], plate_y2) - max(candidate[1], plate_y1)
                                )
                                if intersection / max(candidate_width * candidate_height, 1) > 0.1:
                                    overlaps_plate = True
                                    break
                            if not overlaps_plate:
                                detector_features.append(
                                    plate_hog_features(_plate_crop(image, candidate))
                                )
                                detector_labels.append(0)
                                break

            image_groups.append(
                {
                    "image": annotation_path.stem,
                    "image_path": str(image_path),
                    "plates": image_plates,
                }
            )

    if not features:
        raise ValueError(f"No se han encontrado caracteres etiquetados en {split_dir}")

    print(
        f"{split}: {len(annotation_paths)} anotaciones, "
        f"{plate_count} matrículas, {len(labels)} caracteres, "
        f"{skipped_images} imágenes no encontradas."
    )
    return {
        "features": np.asarray(features, dtype=np.float32),
        "labels": np.asarray(labels),
        "crops": np.asarray(crops),
        "plate_groups": plate_groups,
        "image_groups": image_groups,
        "detector_features": np.asarray(detector_features, dtype=np.float32),
        "detector_labels": np.asarray(detector_labels, dtype=np.int8),
    }


def evaluate_model(
    model: LinearSVC,
    test: dict[str, object],
) -> dict[str, object]:
    y_test = test["labels"]
    predictions = model.predict(test["features"])
    plate_results: list[dict[str, object]] = []
    for group in test["plate_groups"]:
        plate_prediction = "".join(
            predictions[index] for index in group["indices"]
        )
        plate_results.append(
            {
                "image": group["image"],
                "number": group["number"],
                "truth": group["truth"],
                "prediction": plate_prediction,
                "correct": plate_prediction == group["truth"],
            }
        )

    return {
        "predictions": predictions,
        "character_accuracy": accuracy_score(y_test, predictions),
        "plate_accuracy": np.mean(
            [result["correct"] for result in plate_results]
        ),
        "plate_results": plate_results,
    }


def save_plate_predictions(
    character_result: dict[str, object],
    full_pipeline_result: dict[str, object],
    elapsed_seconds: float,
) -> None:
    plate_results = character_result["plate_results"]
    correct_count = sum(item["correct"] for item in plate_results)
    minutes, seconds = divmod(elapsed_seconds, 60)
    with (OUTPUT_DIR / "lecturas_matriculas.txt").open(
        "w", encoding="utf-8"
    ) as file:
        file.write("ESTADÍSTICAS PLATE OCR — UC3M-LP TEST\n")
        file.write("=" * 72 + "\n")
        file.write("1. RECONOCEDOR AISLADO (recortes/cajas del JSON)\n")
        file.write(
            "Evalúa HOG + SVM de caracteres con los recortes correctos del dataset; "
            "no incluye detección automática.\n"
        )
        file.write(
            f"Acierto por carácter: {character_result['character_accuracy']:.2%}\n"
            f"Matrículas exactas con cajas anotadas: {correct_count}/{len(plate_results)} "
            f"({character_result['plate_accuracy']:.2%})\n\n"
        )
        file.write("2. DETECTOR AISLADO (foto completa)\n")
        file.write(
            "Cuenta una detección como localizada si IoU con alguna anotación "
            f"es >= {full_pipeline_result['iou_threshold']:.2f}.\n"
            f"Precisión: {full_pipeline_result['detector_precision']:.2%} | "
            f"Recall: {full_pipeline_result['detector_recall']:.2%} | "
            f"F1: {full_pipeline_result['detector_f1']:.2%}\n"
            f"Localizaciones correctas: {full_pipeline_result['localized_count']}/"
            f"{full_pipeline_result['annotated_image_count']} fotos anotadas; "
            f"predicciones: {full_pipeline_result['predicted_count']}\n"
            f"IoU medio entre localizaciones correctas: "
            f"{full_pipeline_result['mean_iou']:.3f}\n\n"
        )
        file.write("3. FLUJO COMPLETO (detección + lectura automática)\n")
        file.write(
            f"Lecturas exactas de foto a texto: {full_pipeline_result['exact_count']}/"
            f"{full_pipeline_result['annotated_image_count']} "
            f"({full_pipeline_result['end_to_end_rate']:.2%} de fotos anotadas)\n"
            f"Lectura exacta cuando la localización acierta: "
            f"{full_pipeline_result['exact_given_localized']:.2%}\n"
            "Se usa la ventana de mayor puntuación (una matrícula predicha por foto); "
            "si hay varias anotadas, se asocia a la de mayor IoU.\n\n"
        )
        file.write(f"Tiempo total de ejecución: {int(minutes)} min {seconds:.1f} s\n\n")
        file.write("LECTURAS AISLADAS POR MATRÍCULA (cajas del JSON)\n")
        file.write(f"{'IMAGEN':<14} {'REAL':<16} {'PREDICCIÓN':<16} RESULTADO\n")
        file.write("-" * 72 + "\n")
        for item in plate_results:
            status = "CORRECTA" if item["correct"] else "INCORRECTA"
            image_name = f"{item['image']}#{item['number']}"
            file.write(
                f"{image_name:<14} {item['truth']:<16} "
                f"{item['prediction']:<16} {status}\n"
            )
        file.write("\nRESULTADO DEL FLUJO COMPLETO POR FOTO\n")
        file.write(f"{'IMAGEN':<14} {'REAL ASOCIADA':<16} {'PREDICCIÓN':<16} IoU  RESULTADO\n")
        file.write("-" * 80 + "\n")
        for item in full_pipeline_result["image_results"]:
            prediction = item["prediction"]
            status = "CORRECTA" if item["exact"] else "FALLO"
            file.write(
                f"{item['image']:<14} {item['truth'] or '-':<16} "
                f"{prediction['text'] or '-':<16} {item['iou']:.2f} {status}\n"
            )


def main() -> None:
    start_time = perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 66)
    print("LECTURA DE MATRÍCULAS — UC3M-LP")
    print("=" * 66)
    print(f"Dataset: {DATASET_DIR}")
    train = read_split("train")
    test = read_split("test")
    print(f"Clases de caracteres: {len(set(train['labels']))}")
    print(f"Representación: recortes en gris de {CHAR_WIDTH} × {CHAR_HEIGHT} píxeles.")
    plot_dataset_info(train, test, OUTPUT_DIR)

    model = LinearSVC(
        C=1.0, class_weight="balanced", max_iter=5000, random_state=21
    )
    print("\nEntrenando el modelo HOG + SVM lineal...", flush=True)
    model.fit(train["features"], train["labels"])
    detector = LinearSVC(
        C=0.1,
        class_weight="balanced",
        dual=False,
        tol=1e-3,
        max_iter=3000,
        random_state=21,
    )
    print("Entrenando el detector HOG + SVM de matrículas...", flush=True)
    detector.fit(train["detector_features"], train["detector_labels"])
    result = evaluate_model(model, test)
    full_pipeline_result = evaluate_full_pipeline(test, model, detector)
    print("\n" + "=" * 58)
    print("RESULTADOS EN TEST — HOG + SVM LINEAL")
    print("=" * 58)
    print(f"Acierto por carácter: {result['character_accuracy']:.2%}")
    print(
        f"Matrículas completas correctas: "
        f"{sum(item['correct'] for item in result['plate_results'])}/"
        f"{len(result['plate_results'])} ({result['plate_accuracy']:.2%})"
    )
    print("\nRESULTADOS DE DETECCIÓN Y FLUJO COMPLETO — TEST")
    print(
        f"Detector (IoU >= {full_pipeline_result['iou_threshold']:.2f}) — "
        f"precisión {full_pipeline_result['detector_precision']:.2%}, "
        f"recall {full_pipeline_result['detector_recall']:.2%}, "
        f"F1 {full_pipeline_result['detector_f1']:.2%}"
    )
    print(
        f"Lectura exacta de foto a texto: {full_pipeline_result['exact_count']}/"
        f"{full_pipeline_result['annotated_image_count']} "
        f"({full_pipeline_result['end_to_end_rate']:.2%})"
    )
    plot_evaluation(test, result, OUTPUT_DIR)
    plot_example_steps(test, result, OUTPUT_DIR)
    example_result = next(
        (
            item
            for item in full_pipeline_result["image_results"]
            if not item["exact"]
        ),
        full_pipeline_result["image_results"][0],
    )
    example_path = Path(example_result["image_path"])
    matched_polygon = (
        max(
            example_result["plates"],
            key=lambda plate: _intersection_over_union(
                example_result["prediction"]["box"], plate["box"]
            ),
        )["polygon"]
        if example_result["prediction"]["detected"] and example_result["plates"]
        else None
    )
    plot_image_prediction(
        example_path,
        example_result["prediction"],
        OUTPUT_DIR,
        expected_text=example_result["truth"] or None,
        reference_polygon=matched_polygon,
    )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "detector": detector,
            "image_size": (CHAR_WIDTH, CHAR_HEIGHT),
            "feature": "HOG",
            "detector_feature_size": (
                PLATE_FEATURE_WIDTH,
                PLATE_FEATURE_HEIGHT,
            ),
        },
        MODEL_PATH,
    )
    print(f"Modelo guardado en: {MODEL_PATH}")
    print(f"Gráficas guardadas en: {OUTPUT_DIR}")
    elapsed_seconds = perf_counter() - start_time
    minutes, seconds = divmod(elapsed_seconds, 60)
    save_plate_predictions(result, full_pipeline_result, elapsed_seconds)
    print(f"Listado de lecturas: {OUTPUT_DIR / 'lecturas_matriculas.txt'}")
    print(f"Tiempo total de ejecución: {int(minutes)} min {seconds:.1f} s")


if __name__ == "__main__":
    main()