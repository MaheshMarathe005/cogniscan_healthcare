import json
from datetime import datetime, timezone
from pathlib import Path

from django.conf import settings
from django.core.mail import send_mail
from django.http import HttpResponse, JsonResponse
from django.shortcuts import redirect, render

from .utils import (
	analyze_text,
	build_caregiver_alert,
	compute_risk,
	diagnose_with_gemini,
	get_recent_history,
	process_audio,
	process_face,
	save_assessment,
	score_cognitive,
)

MEMORY_WORDS = ["Apple", "Car", "Tree", "River", "Clock"]


def _safe_int(raw: str | None, default: int = 0) -> int:
	try:
		return int(raw) if raw is not None else default
	except (TypeError, ValueError):
		return default


def _safe_float(raw: str | None, default: float = 0.0) -> float:
	try:
		return float(raw) if raw is not None else default
	except (TypeError, ValueError):
		return default


def index(request):
	return render(request, "index.html")


def test(request):
	return render(request, "test.html", {"memory_words": MEMORY_WORDS})


def result(request):
	if request.method != "POST":
		return redirect("test")

	audio_file = request.FILES.get("audio")
	image_files = request.FILES.getlist("image_files")
	text_input = (request.POST.get("text_input") or "").strip()
	qa_payload = request.POST.get("qa_payload")
	face_snapshot = request.POST.get("face_snapshot")
	face_metrics_payload = request.POST.get("face_metrics")

	memory_score = _safe_int(request.POST.get("memory_score"), 0)
	reaction_time = _safe_float(request.POST.get("reaction_time"), 0.0)
	pattern_score = _safe_int(request.POST.get("pattern_score"), 0)
	caregiver_email = (request.POST.get("caregiver_email") or "").strip()

	speech_features = process_audio(audio_file)
	face_features = process_face(face_snapshot, face_metrics_payload)
	text_features = analyze_text(text_input, qa_payload)
	cognitive_features = score_cognitive(memory_score, reaction_time, pattern_score)

	fusion_result = compute_risk(speech_features, face_features, text_features, cognitive_features)
	gemini_report = diagnose_with_gemini(
		text_input=text_input,
		qa_payload=qa_payload,
		audio_file=audio_file,
		image_files=image_files,
		face_snapshot=face_snapshot,
		speech_features=speech_features,
		face_features=face_features,
		text_features=text_features,
		cognitive_features=cognitive_features,
		module_scores=fusion_result["module_scores"],
		overall_score=fusion_result["overall_score"],
		confidence=fusion_result["confidence"],
	)

	assessment_record = {
		"timestamp": datetime.now(timezone.utc).isoformat(),
		"risk_level": fusion_result["risk_level"],
		"overall_score": fusion_result["overall_score"],
		"confidence": fusion_result["confidence"],
		"module_scores": fusion_result["module_scores"],
		"gemini_status": gemini_report.get("status", "unknown"),
	}
	save_assessment(assessment_record)

	caregiver_status = "No caregiver alert triggered."
	if caregiver_email and fusion_result["risk_level"] in {"MEDIUM", "HIGH"}:
		subject, message = build_caregiver_alert(assessment_record, fusion_result["insights"])
		send_mail(
			subject,
			message,
			settings.DEFAULT_FROM_EMAIL,
			[caregiver_email],
			fail_silently=True,
		)
		caregiver_status = f"Alert generated for {caregiver_email}."

	history = get_recent_history(days=7)

	return render(
		request,
		"result.html",
		{
			"risk": fusion_result["risk_level"],
			"overall_score": fusion_result["overall_score"],
			"confidence": fusion_result["confidence"],
			"insights": fusion_result["insights"],
			"gemini_report": gemini_report,
			"module_scores": fusion_result["module_scores"],
			"probabilities": fusion_result["probabilities"],
			"caregiver_status": caregiver_status,
			"history_json": json.dumps(history),
			"speech_features": speech_features,
		},
	)


def history_api(request):
	return JsonResponse({"history": get_recent_history(days=7)})


def service_worker(request):
	worker_path = Path(settings.BASE_DIR) / "static" / "sw.js"
	if not worker_path.exists():
		return HttpResponse("", content_type="application/javascript")
	return HttpResponse(worker_path.read_text(encoding="utf-8"), content_type="application/javascript")
