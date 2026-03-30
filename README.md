# Cogniscan

Cogniscan is a multimodal cognitive decline screening prototype built for hackathons.

It combines:
- Voice biomarkers
- Camera-based face capture metrics
- Optional uploaded images
- Symptom/cognitive text Q&A
- Mini cognitive game suite
- Gemini multimodal diagnosis + local fusion fallback

## Why This Can Win A Hackathon

### Problem
Cognitive decline is often detected late because specialist-led tests are expensive, slow, and inaccessible for daily monitoring.

### Prototype Value
Cogniscan offers a low-cost, explainable, rapid pre-screening experience that runs in a browser and produces actionable risk narratives.

### What Judges See
- Real microphone capture and feature extraction
- Real camera capture and basic face metrics
- Optional image upload for richer multimodal context
- Structured cognitive game scoring
- Gemini multimodal diagnosis using image + audio + text
- AI-style fusion fallback (XGBoost on synthetic training patterns)
- Explainable result cards + probability bars + trend chart
- Caregiver alert workflow
- Offline-ready PWA behavior for cached UI

## Architecture

1. Input Layer
- Voice recording
- Face capture
- Text narrative + symptom questionnaire
- Cognitive micro-games

2. Processing Layer
- Speech analysis: pause ratio, energy, cadence proxy, MFCC variance
- Face analysis: face detection, brightness, sharpness, expression variability
- Text analysis: lexical diversity, response depth, symptom indicators
- Cognitive analysis: memory, reaction, pattern consistency

3. Fusion Layer
- Gemini multimodal API diagnosis from audio + image + text
- Synthetic dataset generation for hackathon-safe demo training
- XGBoost multiclass probability output (Low/Medium/High)
- Rule-based/local fallback if Gemini or model is unavailable

4. Output Layer
- Risk level + score + confidence
- Explainability insights
- Weekly trend graph
- Optional caregiver alert

## Project Structure

```text
cogniscan/
├── backend/
│   ├── urls.py
│   ├── views.py
│   └── utils.py
├── config/
├── templates/
│   ├── index.html
│   ├── test.html
│   └── result.html
├── static/
│   ├── script.js
│   ├── style.css
│   └── sw.js
├── requirements.txt
└── manage.py
```

## Setup

```bash
cd cogniscan
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
```

### Gemini API Setup (Image + Audio + Text Diagnosis)

Set your API key before running the server:

```bash
export GEMINI_API_KEY="your_google_ai_studio_key"
export GEMINI_MODEL="gemini-2.5-flash"
```

If the key is missing or API call fails, Cogniscan automatically falls back to local fusion scoring so the demo still works.

Open:
- http://127.0.0.1:8000/

## Demo Flow

1. Open landing page and click Start Screening Test
2. Record voice sample (6 sec)
3. Capture face and optionally upload extra images
4. Fill text response + symptom Q&A
5. Complete memory/reaction/pattern mini-games
6. Submit to generate fusion report + Gemini multimodal diagnosis

## Important Disclaimer

This project is an AI-assisted screening prototype for hackathon demonstration only.
It is not a medical diagnosis system and must not replace professional clinical evaluation.
