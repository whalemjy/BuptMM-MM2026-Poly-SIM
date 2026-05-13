import csv
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "ds"
DEFAULT_ENGLISH_CSV = DATA_DIR / "v1_train_English.csv"
DEFAULT_URDU_CSV = DATA_DIR / "v1_train_Urdu.csv"
DEFAULT_MODEL_DIR = PROJECT_DIR / "artifacts" / "prototype_baseline"


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    norm = np.linalg.norm(x)
    if norm < eps:
        return x
    return x / norm


def l2_normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps)


def resolve_data_path(path_value: str, csv_path: Path) -> Path:
    path = Path(str(path_value).replace("\\", "/"))
    if path.is_absolute():
        return path
    if str(path).startswith("v1/"):
        return DATA_DIR / path
    if str(path).startswith("./"):
        return DATA_DIR / str(path)[2:]
    return csv_path.parent / path


def hashed_cache_path(cache_dir: Path, source_path: Path, suffix: str = ".npy") -> Path:
    digest = hashlib.sha1(str(source_path.resolve()).encode("utf-8")).hexdigest()
    return cache_dir / f"{digest}{suffix}"


def load_existing_feature(row: pd.Series, column: str, csv_path: Path) -> np.ndarray | None:
    value = row.get(column)
    if not isinstance(value, str) or not value:
        return None
    path = resolve_data_path(value, csv_path)
    if path.exists():
        return l2_normalize(np.load(path))
    return None


def get_audio_path_value(row: pd.Series) -> str:
    if "audio_path" in row:
        return row["audio_path"]
    return row["voices"]


def get_face_path_value(row: pd.Series) -> str:
    if "face_path" in row:
        return row["face_path"]
    return row["faces"]


def format_prediction_label(identity: str) -> str:
    identity = str(identity)
    if identity.startswith("id") and identity[2:].isdigit():
        return str(int(identity[2:]) - 1)
    return identity


class AudioEncoder:
    def __init__(self, device: str | None = None):
        try:
            import soundfile as sf
            import torch
            from speechbrain.inference.speaker import EncoderClassifier
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Audio extraction needs torch, speechbrain, and soundfile. "
                "Install them or provide existing ecappa_feats_path files."
            ) from exc

        self.sf = sf
        self.torch = torch
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            run_opts={"device": self.device},
        )

    def encode(self, wav_path: Path) -> np.ndarray:
        return self.encode_batch([wav_path])[0]

    def encode_batch(self, wav_paths: list[Path]) -> np.ndarray:
        signals = []
        lengths = []
        for wav_path in wav_paths:
            signal, _ = self.sf.read(str(wav_path), dtype="float32")
            if signal.ndim > 1:
                signal = signal.mean(axis=1)
            signals.append(signal)
            lengths.append(len(signal))

        max_length = max(lengths)
        batch = np.zeros((len(signals), max_length), dtype=np.float32)
        for index, signal in enumerate(signals):
            batch[index, : len(signal)] = signal

        tensors = self.torch.from_numpy(batch).to(self.device)
        wav_lens = self.torch.tensor(
            [length / max_length for length in lengths],
            dtype=self.torch.float32,
            device=self.device,
        )
        with self.torch.inference_mode():
            embeddings = self.classifier.encode_batch(tensors, wav_lens).detach().cpu().numpy()
        return l2_normalize_rows(embeddings.reshape(len(wav_paths), -1))


class FaceEncoder:
    """InsightFace buffalo_l face descriptor."""

    def __init__(
        self,
        model_name: str = "buffalo_l",
        det_size: tuple[int, int] = (640, 640),
        det_thresh: float = 0.3,
    ):
        try:
            import cv2
            import onnxruntime as ort
            from insightface.app import FaceAnalysis
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Face extraction needs insightface, onnxruntime, and opencv-python. "
                "Install them, then rebuild the prototype model."
            ) from exc

        available_providers = ort.get_available_providers()
        if "CUDAExecutionProvider" in available_providers:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            ctx_id = 0
        else:
            providers = ["CPUExecutionProvider"]
            ctx_id = -1

        self.cv2 = cv2
        self.app = FaceAnalysis(name=model_name, providers=providers)
        self.app.prepare(ctx_id=ctx_id, det_thresh=det_thresh, det_size=det_size)
        self.thread_safe = False

    def encode(self, image_path: Path) -> np.ndarray:
        image = self.cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"failed to read face image: {image_path}")

        candidates = self._candidate_images(image)
        faces = []
        for candidate in candidates:
            faces = self.app.get(candidate)
            if faces:
                image = candidate
                break

        if not faces:
            return self._encode_center_crop(candidates[-1], image_path)

        face = max(
            faces,
            key=lambda item: (item.bbox[2] - item.bbox[0]) * (item.bbox[3] - item.bbox[1]),
        )
        return l2_normalize(np.asarray(face.embedding, dtype=np.float32))

    def _candidate_images(self, image: np.ndarray) -> list[np.ndarray]:
        trimmed = self._trim_dark_border(image)
        candidates = [image]
        if trimmed.shape[:2] != image.shape[:2]:
            candidates.append(trimmed)

        base = candidates[-1]
        height, width = base.shape[:2]
        if min(height, width) < 384:
            candidates.append(
                self.cv2.resize(base, None, fx=2.0, fy=2.0, interpolation=self.cv2.INTER_CUBIC)
            )
        return candidates

    def _trim_dark_border(self, image: np.ndarray, threshold: int = 8, min_keep_ratio: float = 0.35) -> np.ndarray:
        gray = self.cv2.cvtColor(image, self.cv2.COLOR_BGR2GRAY)
        coords = self.cv2.findNonZero((gray > threshold).astype(np.uint8))
        if coords is None:
            return image

        x, y, width, height = self.cv2.boundingRect(coords)
        image_height, image_width = image.shape[:2]
        if width * height < image_width * image_height * min_keep_ratio:
            return image

        pad = 4
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(image_width, x + width + pad)
        y1 = min(image_height, y + height + pad)
        return image[y0:y1, x0:x1]

    def _encode_center_crop(self, image: np.ndarray, image_path: Path) -> np.ndarray:
        recognition = self.app.models.get("recognition")
        if recognition is None or not hasattr(recognition, "get_feat"):
            raise RuntimeError(f"no face detected in image and recognition model is unavailable: {image_path}")

        height, width = image.shape[:2]
        side = min(height, width)
        x0 = max(0, (width - side) // 2)
        y0 = max(0, (height - side) // 2)
        crop = image[y0 : y0 + side, x0 : x0 + side]
        embedding = recognition.get_feat(crop).reshape(-1)
        return l2_normalize(np.asarray(embedding, dtype=np.float32))


def read_manifest(csv_paths: list[Path]) -> pd.DataFrame:
    frames = []
    for csv_path in tqdm(csv_paths, desc="Reading manifests", unit="file"):
        frame = pd.read_csv(csv_path)
        frame["manifest_path"] = str(csv_path)
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    data["identity"] = data["identity"].astype(str)
    return data


def split_by_video(data: pd.DataFrame, val_ratio: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if val_ratio <= 0:
        return data, data.iloc[0:0].copy()

    rng = np.random.default_rng(seed)
    train_indices = []
    val_indices = []
    video_key = data["audio_path"].astype(str).str.replace("\\", "/", regex=False).str.split("/").str[-2]
    work = data.assign(video_key=video_key)

    speaker_groups = list(work.groupby("identity"))
    for _, speaker_rows in tqdm(speaker_groups, desc="Splitting by speaker", unit="speaker"):
        keys = speaker_rows["video_key"].drop_duplicates().to_numpy()
        if len(keys) <= 1:
            train_indices.extend(speaker_rows.index.tolist())
            continue
        rng.shuffle(keys)
        val_count = min(len(keys) - 1, max(1, int(round(len(keys) * val_ratio))))
        val_keys = set(keys[:val_count])
        is_val = speaker_rows["video_key"].isin(val_keys)
        val_indices.extend(speaker_rows[is_val].index.tolist())
        train_indices.extend(speaker_rows[~is_val].index.tolist())

    return data.loc[train_indices].reset_index(drop=True), data.loc[val_indices].reset_index(drop=True)


def extract_audio_feature(
    row: pd.Series,
    csv_path: Path,
    cache_dir: Path,
    encoder_holder: dict[str, AudioEncoder],
    device: str | None,
) -> np.ndarray:
    existing = load_existing_feature(row, "ecappa_feats_path", csv_path)
    if existing is not None:
        return existing

    wav_path = resolve_data_path(get_audio_path_value(row), csv_path)
    cache_path = hashed_cache_path(cache_dir, wav_path)
    if cache_path.exists():
        return l2_normalize(np.load(cache_path))

    if "encoder" not in encoder_holder:
        encoder_holder["encoder"] = AudioEncoder(device=device)
    feat = encoder_holder["encoder"].encode(wav_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, feat)
    return feat


def extract_face_feature(row: pd.Series, csv_path: Path, cache_dir: Path, encoder: FaceEncoder) -> np.ndarray:
    existing = load_existing_feature(row, "insightface_feats_path", csv_path)
    if existing is not None:
        return existing

    image_path = resolve_data_path(get_face_path_value(row), csv_path)
    cache_path = hashed_cache_path(cache_dir, image_path)
    if cache_path.exists():
        return l2_normalize(np.load(cache_path))

    feat = encoder.encode(image_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, feat)
    return feat


def _extract_audio_features_for_rows(
    rows: list[pd.Series],
    cache_dir: Path,
    encoder_holder: dict[str, AudioEncoder],
    device: str | None,
) -> list[np.ndarray]:
    features: list[np.ndarray | None] = []
    missing_items: list[tuple[int, Path, Path]] = []

    for index, row in enumerate(rows):
        csv_path = Path(row["manifest_path"])
        existing = load_existing_feature(row, "ecappa_feats_path", csv_path)
        if existing is not None:
            features.append(existing)
            continue

        wav_path = resolve_data_path(get_audio_path_value(row), csv_path)
        cache_path = hashed_cache_path(cache_dir, wav_path)
        if cache_path.exists():
            features.append(l2_normalize(np.load(cache_path)))
        else:
            features.append(None)
            missing_items.append((index, wav_path, cache_path))

    if missing_items:
        if "encoder" not in encoder_holder:
            encoder_holder["encoder"] = AudioEncoder(device=device)
        wav_paths = [item[1] for item in missing_items]
        batch_features = encoder_holder["encoder"].encode_batch(wav_paths)
        for (index, _, cache_path), feature in zip(missing_items, batch_features):
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, feature)
            features[index] = feature

    return [feature for feature in features if feature is not None]


def _extract_face_features_for_rows(
    rows: list[pd.Series],
    cache_dir: Path,
    encoder: FaceEncoder,
    max_workers: int,
) -> list[np.ndarray]:
    def extract(row: pd.Series) -> np.ndarray:
        return extract_face_feature(row, Path(row["manifest_path"]), cache_dir, encoder)

    if max_workers <= 1 or not getattr(encoder, "thread_safe", True):
        return [extract(row) for row in rows]
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(extract, rows))


def _chunk_rows(data: pd.DataFrame, batch_size: int):
    for start in range(0, len(data), batch_size):
        yield [row for _, row in data.iloc[start : start + batch_size].iterrows()]


def build_prototypes(
    data: pd.DataFrame,
    model_dir: Path,
    use_audio: bool = True,
    use_face: bool = True,
    device: str | None = None,
    batch_size: int = 16,
    face_workers: int = 4,
) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    audio_cache = model_dir / "cache" / "audio_ecapa"
    face_cache = model_dir / "cache" / "face_insightface_buffalo_l"
    active_modalities = "+".join(
        modality for modality, enabled in [("audio", use_audio), ("face", use_face)] if enabled
    )
    print(f"Building prototypes from {len(data)} rows ({active_modalities})")

    audio_by_id: dict[str, list[np.ndarray]] = defaultdict(list)
    face_by_id: dict[str, list[np.ndarray]] = defaultdict(list)
    audio_holder: dict[str, AudioEncoder] = {}
    face_encoder = FaceEncoder()

    batch_size = max(1, batch_size)
    batches = list(_chunk_rows(data, batch_size))
    for rows in tqdm(batches, desc="Extracting train features", unit="batch"):
        speaker_ids_for_rows = [row["identity"] for row in rows]
        if use_audio:
            audio_features = _extract_audio_features_for_rows(rows, audio_cache, audio_holder, device)
            for speaker_id, feature in zip(speaker_ids_for_rows, audio_features):
                audio_by_id[speaker_id].append(feature)
        if use_face:
            face_features = _extract_face_features_for_rows(rows, face_cache, face_encoder, face_workers)
            for speaker_id, feature in zip(speaker_ids_for_rows, face_features):
                face_by_id[speaker_id].append(feature)

    speaker_ids = sorted(set(audio_by_id) | set(face_by_id))
    metadata = {"speaker_ids": speaker_ids, "has_audio": use_audio, "has_face": use_face}

    if use_audio:
        audio_matrix = np.stack(
            [
                l2_normalize(np.mean(audio_by_id[s], axis=0))
                for s in tqdm(speaker_ids, desc="Averaging audio prototypes", unit="speaker")
            ]
        )
        np.save(model_dir / "audio_prototypes.npy", audio_matrix.astype(np.float32))
    if use_face:
        face_matrix = np.stack(
            [
                l2_normalize(np.mean(face_by_id[s], axis=0))
                for s in tqdm(speaker_ids, desc="Averaging face prototypes", unit="speaker")
            ]
        )
        np.save(model_dir / "face_prototypes.npy", face_matrix.astype(np.float32))

    with (model_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"saved prototype model to {model_dir}")


class PrototypeModel:
    def __init__(self, model_dir: Path, device: str | None = None):
        self.model_dir = model_dir
        with (model_dir / "metadata.json").open("r", encoding="utf-8") as f:
            metadata = json.load(f)
        self.speaker_ids = metadata["speaker_ids"]
        self.audio_prototypes = self._load_optional("audio_prototypes.npy")
        self.face_prototypes = self._load_optional("face_prototypes.npy")
        self.audio_cache = model_dir / "cache" / "audio_ecapa"
        self.face_cache = model_dir / "cache" / "face_insightface_buffalo_l"
        self.audio_holder: dict[str, AudioEncoder] = {}
        self.face_encoder = FaceEncoder()
        self.device = device

    def _load_optional(self, name: str) -> np.ndarray | None:
        path = self.model_dir / name
        return np.load(path) if path.exists() else None

    def score_row(self, row: pd.Series, audio_weight: float = 0.6, mode: str = "multimodal") -> np.ndarray:
        csv_path = Path(row["manifest_path"])
        scores = []
        weights = []

        if mode in {"multimodal", "audio"}:
            if self.audio_prototypes is None:
                raise RuntimeError("audio prototypes are missing")
            audio_feat = extract_audio_feature(row, csv_path, self.audio_cache, self.audio_holder, self.device)
            scores.append(self.audio_prototypes @ audio_feat)
            weights.append(audio_weight if mode == "multimodal" else 1.0)

        if mode == "multimodal":
            if self.face_prototypes is None:
                raise RuntimeError("face prototypes are missing")
            face_feat = extract_face_feature(row, csv_path, self.face_cache, self.face_encoder)
            scores.append(self.face_prototypes @ face_feat)
            weights.append(1.0 - audio_weight)

        total = np.zeros(len(self.speaker_ids), dtype=np.float32)
        for score, weight in zip(scores, weights):
            total += float(weight) * score
        return total

    def predict_row(self, row: pd.Series, audio_weight: float = 0.6, mode: str = "multimodal") -> str:
        scores = self.score_row(row, audio_weight=audio_weight, mode=mode)
        return self.speaker_ids[int(np.argmax(scores))]

    def predict_rows(
        self,
        rows: list[pd.Series],
        audio_weight: float = 0.6,
        mode: str = "multimodal",
        face_workers: int = 4,
    ) -> list[str]:
        total_scores = np.zeros((len(rows), len(self.speaker_ids)), dtype=np.float32)

        if mode in {"multimodal", "audio"}:
            if self.audio_prototypes is None:
                raise RuntimeError("audio prototypes are missing")
            audio_features = _extract_audio_features_for_rows(rows, self.audio_cache, self.audio_holder, self.device)
            audio_scores = np.asarray(audio_features, dtype=np.float32) @ self.audio_prototypes.T
            total_scores += (audio_weight if mode == "multimodal" else 1.0) * audio_scores

        if mode == "multimodal":
            if self.face_prototypes is None:
                raise RuntimeError("face prototypes are missing")
            face_features = _extract_face_features_for_rows(rows, self.face_cache, self.face_encoder, face_workers)
            face_scores = np.asarray(face_features, dtype=np.float32) @ self.face_prototypes.T
            total_scores += (1.0 - audio_weight) * face_scores

        best_indices = np.argmax(total_scores, axis=1)
        return [self.speaker_ids[int(index)] for index in best_indices]


def evaluate(
    data: pd.DataFrame,
    model_dir: Path,
    audio_weight: float,
    device: str | None,
    batch_size: int = 16,
    face_workers: int = 4,
) -> None:
    model = PrototypeModel(model_dir, device=device)
    settings = {
        "P3_in_language_multimodal": ("English", "multimodal"),
        "P4_in_language_audio_only": ("English", "audio"),
        "P5_cross_lingual_multimodal": ("Urdu", "multimodal"),
        "P6_cross_lingual_audio_only": ("Urdu", "audio"),
    }

    for name, (language, mode) in tqdm(settings.items(), desc="Evaluating settings", unit="setting"):
        subset = data[data["audio_path"].astype(str).str.contains(f"/{language}/|\\\\{language}\\\\", regex=True)]
        if subset.empty:
            print(f"{name}: skipped, no {language} rows")
            continue
        correct = 0
        batches = list(_chunk_rows(subset, max(1, batch_size)))
        for rows in tqdm(batches, desc=name, unit="batch", leave=False):
            predictions = model.predict_rows(rows, audio_weight=audio_weight, mode=mode, face_workers=face_workers)
            correct += sum(int(prediction == row["identity"]) for prediction, row in zip(predictions, rows))
        accuracy = correct / len(subset)
        print(f"{name}: top1={accuracy:.4f} ({correct}/{len(subset)})")


def predict_csv(
    input_csv: Path,
    output_csv: Path,
    model_dir: Path,
    mode: str,
    audio_weight: float,
    device: str | None,
    batch_size: int = 16,
    face_workers: int = 4,
) -> None:
    data = pd.read_csv(input_csv)
    data["manifest_path"] = str(input_csv)
    model = PrototypeModel(model_dir, device=device)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "prediction"])
        batches = list(_chunk_rows(data, max(1, batch_size)))
        row_offset = 0
        for rows in tqdm(batches, desc=f"Predicting {mode}", unit="batch"):
            predictions = model.predict_rows(rows, audio_weight=audio_weight, mode=mode, face_workers=face_workers)
            for prediction in predictions:
                writer.writerow([row_offset, format_prediction_label(prediction)])
                row_offset += 1
    print(f"saved predictions to {output_csv}")
