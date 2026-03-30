import base64
import json
import re
import tempfile
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import cv2
import librosa
import numpy as np
from django.conf import settings

try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None


def _clamp(value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    return float(max(minimum, min(maximum, value)))


def _safe_float(raw: Any, default: float = 0.0) -> float:
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def _safe_int(raw: Any, default: int = 0) -> int:
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


def _parse_json(payload: str | None) -> dict[str, Any]:
    if not payload:
        return {}
    try:
        parsed = json.loads(payload)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def _content_type_from_filename(name: str | None, fallback: str) -> str:
    if not name:
        return fallback

    lower = name.lower()
    if lower.endswith(".wav"):
        return "audio/wav"
    if lower.endswith(".mp3"):
        return "audio/mpeg"
    if lower.endswith(".m4a"):
        return "audio/mp4"
    if lower.endswith(".ogg"):
        return "audio/ogg"
    if lower.endswith(".webm"):
        return "audio/webm"
    if lower.endswith(".jpg") or lower.endswith(".jpeg"):
        return "image/jpeg"
    if lower.endswith(".png"):
        return "image/png"
    if lower.endswith(".webp"):
        return "image/webp"
    return fallback


def _decode_data_url(data_url: str | None) -> tuple[str, str] | None:
    if not data_url or not data_url.startswith("data:") or "," not in data_url:
        return None

    try:
        header, encoded = data_url.split(",", 1)
        mime = "image/jpeg"
        if ";base64" in header:
            mime = header[5:].split(";", 1)[0] or "image/jpeg"
        return mime, encoded
    except Exception:
        return None


def _json_from_markdown_text(raw_text: str) -> dict[str, Any]:
    cleaned = (raw_text or "").strip()
    if not cleaned:
        return {}

    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        while lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def _ensure_str_list(value: Any) -> list[str]:
    if isinstance(value, list):
        normalized: list[str] = []
        for item in value:
            text = str(item).strip()
            if text:
                normalized.append(text)
        return normalized

    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []

    return []


def _bounded_score(raw: Any, fallback: float) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return round(float(fallback), 1)
    return round(max(0.0, min(100.0, value)), 1)


def _default_gemini_report(module_scores: dict[str, float], overall_score: float, confidence: float) -> dict[str, Any]:
    return {
        "summary": "Gemini diagnosis unavailable. Showing local fusion result.",
        "risk_level": "LOW" if overall_score < 35 else "MEDIUM" if overall_score < 65 else "HIGH",
        "confidence": round(confidence, 1),
        "overall_score": round(overall_score, 1),
        "key_findings": [
            f"Speech module score: {module_scores.get('speech', 0):.1f}",
            f"Face module score: {module_scores.get('face', 0):.1f}",
            f"Text/Q&A module score: {module_scores.get('text', 0):.1f}",
            f"Cognitive game module score: {module_scores.get('cognitive', 0):.1f}",
        ],
        "recommendations": [
            "Repeat the prototype test after ensuring good lighting and clear voice recording.",
            "Use this as screening support only; seek clinical follow-up for persistent concerns.",
        ],
        "red_flags": [],
        "disclaimer": "Prototype output only. Not a medical diagnosis.",
    }


def diagnose_with_gemini(
    *,
    text_input: str,
    qa_payload: str | None,
    audio_file: Any,
    image_files: list[Any] | None,
    face_snapshot: str | None,
    speech_features: dict[str, Any],
    face_features: dict[str, Any],
    text_features: dict[str, Any],
    cognitive_features: dict[str, Any],
    module_scores: dict[str, float],
    overall_score: float,
    confidence: float,
) -> dict[str, Any]:
    api_key = getattr(settings, "GEMINI_API_KEY", "")
    model_name = getattr(settings, "GEMINI_MODEL", "gemini-1.5-flash")

    fallback = _default_gemini_report(module_scores, overall_score, confidence)
    if not api_key:
        fallback["status"] = "disabled"
        fallback["error"] = "GEMINI_API_KEY is not configured"
        return fallback

    parts: list[dict[str, Any]] = []
    prompt = {
        "task": "You are a clinical AI assistant for a hackathon prototype. Analyze multimodal cognitive screening input and return a concise JSON report only.",
        "response_format": {
            "summary": "short paragraph",
            "risk_level": "LOW|MEDIUM|HIGH",
            "confidence": "number 0-100",
            "overall_score": "number 0-100",
            "key_findings": ["string"],
            "recommendations": ["string"],
            "red_flags": ["string"],
            "disclaimer": "string"
        },
        "input": {
            "text_input": text_input,
            "qa_payload": _parse_json(qa_payload),
            "extracted_features": {
                "speech": speech_features,
                "face": face_features,
                "text": text_features,
                "cognitive": cognitive_features,
            },
            "local_fusion": {
                "module_scores": module_scores,
                "overall_score": overall_score,
                "confidence": confidence,
            },
        },
        "constraints": [
            "Output strict JSON only with the required keys.",
            "Do not claim medical certainty.",
            "Use cautious language and actionable next steps.",
        ],
    }
    parts.append({"text": json.dumps(prompt)})

    if audio_file:
        try:
            audio_file.seek(0)
            audio_bytes = audio_file.read()
            if audio_bytes:
                parts.append(
                    {
                        "inline_data": {
                            "mime_type": _content_type_from_filename(
                                getattr(audio_file, "name", None), "audio/wav"
                            ),
                            "data": base64.b64encode(audio_bytes).decode("ascii"),
                        }
                    }
                )
        except Exception:
            pass

    face_inline = _decode_data_url(face_snapshot)
    if face_inline:
        parts.append(
            {
                "inline_data": {
                    "mime_type": face_inline[0],
                    "data": face_inline[1],
                }
            }
        )

    if image_files:
        for image_file in image_files[:3]:
            try:
                image_file.seek(0)
                image_bytes = image_file.read()
                if not image_bytes:
                    continue

                mime_type = getattr(image_file, "content_type", "") or _content_type_from_filename(
                    getattr(image_file, "name", None), "image/jpeg"
                )
                if not str(mime_type).startswith("image/"):
                    mime_type = _content_type_from_filename(getattr(image_file, "name", None), "image/jpeg")

                parts.append(
                    {
                        "inline_data": {
                            "mime_type": mime_type,
                            "data": base64.b64encode(image_bytes).decode("ascii"),
                        }
                    }
                )
            except Exception:
                continue

    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 1024,
            "responseMimeType": "application/json",
        },
    }

    endpoint = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        f"?key={api_key}"
    )

    request = Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=35) as response:
            raw = response.read().decode("utf-8")
        parsed = json.loads(raw)

        candidates = parsed.get("candidates") or []
        if not candidates:
            raise ValueError("No candidates in Gemini response")

        content = candidates[0].get("content", {})
        candidate_parts = content.get("parts") or []
        if not candidate_parts:
            raise ValueError("No content parts in Gemini response")

        text_output = ""
        for part in candidate_parts:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                text_output = part["text"]
                break
        if not text_output:
            raise ValueError("Gemini response has no text part")

        result = _json_from_markdown_text(text_output)
        if not result:
            raise ValueError("Gemini response was not valid JSON")

        summary = str(result.get("summary", fallback["summary"]) or fallback["summary"]).strip()
        risk_level = str(result.get("risk_level", fallback["risk_level"]) or fallback["risk_level"]).upper()
        if risk_level not in {"LOW", "MEDIUM", "HIGH"}:
            risk_level = fallback["risk_level"]

        result["summary"] = summary
        result["risk_level"] = risk_level
        result["confidence"] = _bounded_score(result.get("confidence"), fallback["confidence"])
        result["overall_score"] = _bounded_score(result.get("overall_score"), fallback["overall_score"])
        result["key_findings"] = _ensure_str_list(result.get("key_findings")) or fallback["key_findings"]
        result["recommendations"] = _ensure_str_list(result.get("recommendations")) or fallback["recommendations"]
        result["red_flags"] = _ensure_str_list(result.get("red_flags"))
        result["disclaimer"] = str(
            result.get("disclaimer", "Prototype output only. Not a medical diagnosis.")
            or "Prototype output only. Not a medical diagnosis."
        )
        result["status"] = "ok"
        return result
    except (HTTPError, URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
        fallback["status"] = "error"
        fallback["error"] = str(exc)
        return fallback


def process_audio(audio_file: Any) -> dict[str, Any]:
    features = {
        "duration": 0.0,
        "energy": 0.0,
        "pause_ratio": 0.0,
        "speech_rate_proxy": 0.0,
        "mfcc_variance": 0.0,
        "decode_ok": False,
        "error": None,
    }

    if not audio_file:
        features["error"] = "No audio uploaded"
        return features

    temp_path: Path | None = None
    suffix = Path(getattr(audio_file, "name", "sample.wav")).suffix or ".wav"

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            for chunk in audio_file.chunks():
                tmp.write(chunk)
            temp_path = Path(tmp.name)

        y, sr = librosa.load(temp_path, sr=16000, mono=True)
        if y.size == 0:
            raise ValueError("Audio stream was empty")

        duration = float(librosa.get_duration(y=y, sr=sr))
        rms = librosa.feature.rms(y=y)[0]
        energy = float(np.mean(rms))

        intervals = librosa.effects.split(y, top_db=25)
        speech_duration = float(sum((end - start) / sr for start, end in intervals))
        pause_ratio = _clamp(1.0 - (speech_duration / max(duration, 1e-6)))

        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        tempo = float(librosa.feature.tempo(onset_envelope=onset_env, sr=sr)[0]) if onset_env.size else 0.0
        speech_rate_proxy = _clamp(tempo / 95.0, 0.0, 2.0)

        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc_variance = float(np.mean(np.var(mfcc, axis=1)))

        features.update(
            {
                "duration": duration,
                "energy": energy,
                "pause_ratio": pause_ratio,
                "speech_rate_proxy": speech_rate_proxy,
                "mfcc_variance": mfcc_variance,
                "decode_ok": True,
            }
        )
    except Exception as exc:
        features["error"] = str(exc)
    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink(missing_ok=True)

    return features


def process_face(face_snapshot: str | None, face_metrics_payload: str | None) -> dict[str, Any]:
    metrics = _parse_json(face_metrics_payload)
    movement_avg = _safe_float(metrics.get("movement_avg"), 0.0)
    expression_client = _safe_float(metrics.get("expression_variability"), 0.0)

    face_detected = False
    brightness = 0.0
    sharpness = 0.0
    expression_backend = 0.0

    if face_snapshot:
        try:
            encoded = face_snapshot.split(",", 1)[1] if "," in face_snapshot else face_snapshot
            image_bytes = base64.b64decode(encoded)
            frame = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)

            if frame is not None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                brightness = float(np.mean(gray))
                sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

                detector = cv2.CascadeClassifier(
                    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                )
                faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
                face_detected = len(faces) > 0

                region = gray
                if face_detected:
                    x, y, w, h = faces[0]
                    region = gray[y : y + h, x : x + w]
                expression_backend = float(np.std(region) / 255.0)
        except Exception:
            face_detected = False

    expression_variability = max(expression_client, expression_backend)
    return {
        "face_detected": face_detected,
        "expression_variability": expression_variability,
        "expression_variability_norm": _clamp(expression_variability / 0.35),
        "brightness": brightness,
        "brightness_norm": _clamp((brightness - 35.0) / 145.0),
        "sharpness": sharpness,
        "sharpness_norm": _clamp(sharpness / 380.0),
        "movement_avg": movement_avg,
    }


def analyze_text(text_input: str | None, qa_payload: str | None) -> dict[str, Any]:
    text = (text_input or "").strip()
    qa = _parse_json(qa_payload)

    tokens = [tok for tok in re.split(r"[^a-zA-Z']+", text.lower()) if tok]
    word_count = len(tokens)
    sentence_count = len([seg for seg in re.split(r"[.!?]+", text) if seg.strip()])
    lexical_diversity = len(set(tokens)) / word_count if word_count else 0.0

    hesitation_terms = {"um", "uh", "hmm", "maybe", "perhaps"}
    hesitation_ratio = (
        sum(1 for token in tokens if token in hesitation_terms) / word_count if word_count else 0.0
    )

    forgetfulness = _safe_int(qa.get("forgetfulness"), 0)
    confusion = _safe_int(qa.get("confusion"), 0)
    sleep = _safe_int(qa.get("sleep_change"), 0)
    mood = _safe_int(qa.get("mood_change"), 0)
    qa_symptom_score = _clamp((forgetfulness + confusion + sleep + mood) / 8.0)

    text_markers = ["forgot", "confused", "lost", "difficult", "tired", "anxious"]
    marker_score = _clamp(sum(1 for marker in text_markers if marker in text.lower()) / 4.0)

    symptom_score = _clamp((0.65 * qa_symptom_score) + (0.35 * marker_score))
    response_depth = _clamp(word_count / 70.0)

    return {
        "word_count": word_count,
        "sentence_count": sentence_count,
        "lexical_diversity": lexical_diversity,
        "hesitation_ratio": hesitation_ratio,
        "symptom_score": symptom_score,
        "response_depth": response_depth,
    }


def score_cognitive(memory_score: int, reaction_time_ms: float, pattern_score: int) -> dict[str, Any]:
    memory_norm = _clamp(memory_score / 5.0)

    if reaction_time_ms <= 0:
        reaction_norm = 0.35
    else:
        reaction_norm = _clamp((1500.0 - reaction_time_ms) / 1200.0)

    pattern_norm = _clamp(pattern_score / 4.0)

    strength = (0.4 * memory_norm) + (0.3 * reaction_norm) + (0.3 * pattern_norm)
    risk = _clamp(1.0 - strength) * 100.0

    return {
        "memory_score": memory_score,
        "pattern_score": pattern_score,
        "reaction_time_ms": reaction_time_ms,
        "memory_norm": memory_norm,
        "reaction_norm": reaction_norm,
        "pattern_norm": pattern_norm,
        "risk": risk,
    }


def _build_synthetic_training_data(size: int = 900) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)

    pause_ratio = rng.beta(2.0, 5.0, size)
    energy = rng.uniform(0.005, 0.12, size)
    speech_rate = rng.uniform(0.4, 1.8, size)
    face_detected = rng.integers(0, 2, size)
    expression_var_norm = rng.uniform(0.05, 1.0, size)
    response_depth = rng.uniform(0.05, 1.0, size)
    lexical_diversity = rng.uniform(0.25, 0.95, size)
    symptom_score = rng.uniform(0.0, 1.0, size)
    memory_norm = rng.uniform(0.0, 1.0, size)
    reaction_norm = rng.uniform(0.0, 1.0, size)
    pattern_norm = rng.uniform(0.0, 1.0, size)

    energy_norm = np.clip((energy - 0.005) / 0.115, 0.0, 1.0)
    speech_rate_stability = 1.0 - np.clip(np.abs(speech_rate - 1.0), 0.0, 1.0)

    risk_raw = (
        0.21 * pause_ratio
        + 0.12 * (1.0 - energy_norm)
        + 0.08 * (1.0 - speech_rate_stability)
        + 0.12 * (1.0 - face_detected)
        + 0.10 * (1.0 - expression_var_norm)
        + 0.09 * (1.0 - response_depth)
        + 0.07 * (1.0 - lexical_diversity)
        + 0.11 * symptom_score
        + 0.06 * (1.0 - memory_norm)
        + 0.07 * (1.0 - reaction_norm)
        + 0.07 * (1.0 - pattern_norm)
    )
    risk_raw = np.clip(risk_raw + rng.normal(0.0, 0.03, size), 0.0, 1.0)

    labels = np.digitize(risk_raw, bins=np.array([0.37, 0.64]))

    features = np.column_stack(
        [
            pause_ratio,
            energy_norm,
            speech_rate,
            face_detected,
            expression_var_norm,
            response_depth,
            lexical_diversity,
            symptom_score,
            memory_norm,
            reaction_norm,
            pattern_norm,
        ]
    ).astype(np.float32)

    return features, labels.astype(np.int32)


@lru_cache(maxsize=1)
def get_fusion_model() -> Any:
    if XGBClassifier is None:
        return None

    try:
        x_train, y_train = _build_synthetic_training_data()
        model = XGBClassifier(
            n_estimators=160,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            random_state=42,
        )
        model.fit(x_train, y_train)
        return model
    except Exception:
        return None


def _module_risk_scores(
    speech: dict[str, Any],
    face: dict[str, Any],
    text: dict[str, Any],
    cognitive: dict[str, Any],
) -> dict[str, float]:
    energy_norm = _clamp((speech["energy"] - 0.005) / 0.115)
    speech_rate_stability = 1.0 - _clamp(abs(speech["speech_rate_proxy"] - 1.0), 0.0, 1.0)

    speech_risk = (
        (speech["pause_ratio"] * 55.0)
        + ((1.0 - energy_norm) * 25.0)
        + ((1.0 - speech_rate_stability) * 15.0)
    )
    if speech["duration"] < 4.0:
        speech_risk += 10.0
    if not speech["decode_ok"]:
        speech_risk += 8.0

    face_risk = (0.0 if face["face_detected"] else 28.0) + ((1.0 - face["expression_variability_norm"]) * 40.0)
    face_risk += (1.0 - face["sharpness_norm"]) * 10.0
    if face["brightness_norm"] < 0.2 or face["brightness_norm"] > 0.9:
        face_risk += 8.0
    if face["movement_avg"] < 2.0:
        face_risk += 8.0

    text_risk = (
        ((1.0 - text["response_depth"]) * 30.0)
        + ((1.0 - text["lexical_diversity"]) * 20.0)
        + (text["symptom_score"] * 45.0)
        + (text["hesitation_ratio"] * 10.0)
    )

    cognitive_risk = cognitive["risk"]

    return {
        "speech": _clamp(speech_risk, 0.0, 100.0),
        "face": _clamp(face_risk, 0.0, 100.0),
        "text": _clamp(text_risk, 0.0, 100.0),
        "cognitive": _clamp(cognitive_risk, 0.0, 100.0),
    }


def _fusion_features(
    speech: dict[str, Any],
    face: dict[str, Any],
    text: dict[str, Any],
    cognitive: dict[str, Any],
) -> np.ndarray:
    energy_norm = _clamp((speech["energy"] - 0.005) / 0.115)
    return np.array(
        [
            [
                speech["pause_ratio"],
                energy_norm,
                speech["speech_rate_proxy"],
                1.0 if face["face_detected"] else 0.0,
                face["expression_variability_norm"],
                text["response_depth"],
                text["lexical_diversity"],
                text["symptom_score"],
                cognitive["memory_norm"],
                cognitive["reaction_norm"],
                cognitive["pattern_norm"],
            ]
        ],
        dtype=np.float32,
    )


def _build_insights(
    speech: dict[str, Any],
    face: dict[str, Any],
    text: dict[str, Any],
    cognitive: dict[str, Any],
) -> list[str]:
    insights: list[str] = []

    if speech["pause_ratio"] > 0.38:
        insights.append("Speech pause ratio is elevated, suggesting reduced fluency.")
    if speech["energy"] < 0.02:
        insights.append("Voice energy is lower than baseline conversational levels.")
    if speech["speech_rate_proxy"] < 0.7:
        insights.append("Speech tempo appears slower than expected.")

    if not face["face_detected"]:
        insights.append("Face detection confidence was low; ask user to recapture in good lighting.")
    if face["expression_variability_norm"] < 0.35:
        insights.append("Low facial variability detected during response window.")

    if text["word_count"] < 18:
        insights.append("Text response length was short for narrative recall.")
    if text["symptom_score"] > 0.55:
        insights.append("Symptom questionnaire indicates notable cognitive concern markers.")

    if cognitive["memory_norm"] < 0.45:
        insights.append("Memory recall game score was below expected level.")
    if cognitive["reaction_norm"] < 0.4:
        insights.append("Reaction latency was slower than target threshold.")
    if cognitive["pattern_norm"] < 0.5:
        insights.append("Pattern matching consistency was reduced.")

    if not insights:
        insights.append("No major red flags detected in the current screening window.")

    return insights


def compute_risk(
    speech: dict[str, Any],
    face: dict[str, Any],
    text: dict[str, Any],
    cognitive: dict[str, Any],
) -> dict[str, Any]:
    module_scores = _module_risk_scores(speech, face, text, cognitive)
    model = get_fusion_model()

    if model is not None:
        probabilities_array = model.predict_proba(_fusion_features(speech, face, text, cognitive))[0]
        probabilities = {
            "low": float(probabilities_array[0]),
            "medium": float(probabilities_array[1]),
            "high": float(probabilities_array[2]),
        }
        overall_score = float(np.dot(probabilities_array, np.array([18.0, 55.0, 86.0])))
        confidence = float(np.max(probabilities_array))
    else:
        overall_score = (
            (0.3 * module_scores["speech"])
            + (0.2 * module_scores["face"])
            + (0.2 * module_scores["text"])
            + (0.3 * module_scores["cognitive"])
        )
        low = _clamp((45.0 - overall_score) / 45.0)
        high = _clamp((overall_score - 55.0) / 45.0)
        medium = _clamp(1.0 - max(low, high))
        total = max(low + medium + high, 1e-6)
        probabilities = {
            "low": low / total,
            "medium": medium / total,
            "high": high / total,
        }
        confidence = max(probabilities.values())

    if overall_score < 35.0:
        risk_level = "LOW"
    elif overall_score < 65.0:
        risk_level = "MEDIUM"
    else:
        risk_level = "HIGH"

    return {
        "risk_level": risk_level,
        "overall_score": round(overall_score, 1),
        "confidence": round(confidence * 100.0, 1),
        "probabilities": {
            "low": round(probabilities["low"] * 100.0, 1),
            "medium": round(probabilities["medium"] * 100.0, 1),
            "high": round(probabilities["high"] * 100.0, 1),
        },
        "module_scores": {k: round(v, 1) for k, v in module_scores.items()},
        "insights": _build_insights(speech, face, text, cognitive),
    }


def _history_path() -> Path:
    data_dir = Path(settings.BASE_DIR) / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir / "assessments.json"


def _load_history() -> list[dict[str, Any]]:
    path = _history_path()
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, list) else []
    except json.JSONDecodeError:
        return []


def save_assessment(record: dict[str, Any]) -> None:
    history = _load_history()
    history.append(record)
    history = history[-180:]
    _history_path().write_text(json.dumps(history, indent=2), encoding="utf-8")


def get_recent_history(days: int = 7) -> list[dict[str, Any]]:
    history = _load_history()
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    selected: list[dict[str, Any]] = []

    for record in history:
        stamp_raw = record.get("timestamp")
        if not stamp_raw:
            continue
        try:
            stamp = datetime.fromisoformat(stamp_raw)
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=timezone.utc)
        except ValueError:
            continue

        if stamp >= cutoff:
            selected.append(
                {
                    "date": stamp.strftime("%d %b"),
                    "score": float(record.get("overall_score", 0.0)),
                    "risk_level": record.get("risk_level", "LOW"),
                }
            )

    if not selected and history:
        fallback = history[-7:]
        for record in fallback:
            stamp_raw = record.get("timestamp", "")
            try:
                stamp = datetime.fromisoformat(stamp_raw)
            except ValueError:
                stamp = datetime.now(timezone.utc)
            selected.append(
                {
                    "date": stamp.strftime("%d %b"),
                    "score": float(record.get("overall_score", 0.0)),
                    "risk_level": record.get("risk_level", "LOW"),
                }
            )

    return selected[-7:]


def build_caregiver_alert(record: dict[str, Any], insights: list[str]) -> tuple[str, str]:
    subject = f"Cogniscan {record['risk_level']} Risk Alert"
    message = "\n".join(
        [
            "Cogniscan automated screening alert",
            f"Risk level: {record['risk_level']}",
            f"Composite score: {record['overall_score']}",
            f"Confidence: {record['confidence']}%",
            "",
            "Top insights:",
            *[f"- {item}" for item in insights[:4]],
            "",
            "This screening is not a diagnosis. Clinical follow-up is advised for repeated medium/high scores.",
        ]
    )
    return subject, message
