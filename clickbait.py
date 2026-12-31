#!/usr/bin/env python
# coding: utf-8

import sys
print("=" * 65, flush=True)
print("🚀 Initializing ClickGuard AI Backend Server...", flush=True)
print("⏳ Loading PyTorch & HuggingFace Transformers (takes ~30-40s on startup)...", flush=True)
print("=" * 65, flush=True)

import os
import re
import base64
import io
import json
import joblib

print("📦 [1/4] Loading PyTorch compute engine...", flush=True)
import torch
import torch.nn as nn

print("📦 [2/4] Loading HuggingFace Transformers & Tokenizers...", flush=True)
import urllib.error
import urllib.parse
import urllib.request
import wave
from flask import Flask, request, jsonify, send_file
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    ByT5Tokenizer,
    T5EncoderModel,
)
print("✅ Core deep learning libraries loaded successfully!", flush=True)

# Model paths configuration
TFIDF_MODEL_PATH = os.path.join("models", "tfidf", "clickbait_model.joblib") if os.path.exists(os.path.join("models", "tfidf", "clickbait_model.joblib")) else "clickbait_model.joblib"
TFIDF_VECTORIZER_PATH = os.path.join("models", "tfidf", "tfidf_vectorizer.joblib") if os.path.exists(os.path.join("models", "tfidf", "tfidf_vectorizer.joblib")) else "tfidf_vectorizer.joblib"

MODEL_PATH = TFIDF_MODEL_PATH
VECTORIZER_PATH = TFIDF_VECTORIZER_PATH

DISTILBERT_DIR = os.path.join("models", "distilbert")
FUSION_WEIGHTS_PATH = os.path.join("models", "distilbert", "fusion_model.pth") if os.path.exists(os.path.join("models", "distilbert", "fusion_model.pth")) else "fusion_model.pth"


def basic_preprocess(text):
    # Make sure the value is a string
    text = str(text)
    # Remove leading/trailing whitespace
    text = text.strip()
    # Replace multiple spaces/tabs/newlines with one space
    text = re.sub(r'\s+', ' ', text)
    return text


def train_and_save_model():
    print("No saved model found. Executing ML pipeline and training model...")
    from datasets import load_dataset
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    from wordcloud import WordCloud
    from collections import Counter
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        classification_report, confusion_matrix, ConfusionMatrixDisplay
    )

    sns.set(style="whitegrid")
    plt.rcParams["figure.figsize"] = (8, 5)
    plt.ion()

    ds = load_dataset("christinacdl/clickbait_detection_dataset")
    print(ds)

    train = ds["train"].to_pandas()
    validation = ds["validation"].to_pandas()
    test = ds["test"].to_pandas()

    print("Train Shape :", train.shape)
    print("Validation Shape :", validation.shape)
    print("Test Shape :", test.shape)

    train["char_length"] = train["text"].str.len()
    train["word_count"] = train["text"].str.split().str.len()

    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("roberta-base")
        train["token_length"] = train["text"].apply(lambda x: len(tokenizer.tokenize(x)))
    except Exception as e:
        print("Tokenizer warning:", e)
        train["token_length"] = train["word_count"]

    train["clean_text"] = train["text"].apply(basic_preprocess)
    validation["clean_text"] = validation["text"].apply(basic_preprocess)
    test["clean_text"] = test["text"].apply(basic_preprocess)

    X_train = train["clean_text"]
    y_train = train["label"]
    X_val = validation["clean_text"]
    y_val = validation["label"]
    X_test = test["clean_text"]
    y_test = test["label"]

    tfidf_vec = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True
    )

    X_train_tfidf = tfidf_vec.fit_transform(X_train)
    X_val_tfidf = tfidf_vec.transform(X_val)
    X_test_tfidf = tfidf_vec.transform(X_test)

    model = LogisticRegression(
        max_iter=1000,
        random_state=42
    )
    model.fit(X_train_tfidf, y_train)

    print("Baseline model trained successfully!")

    y_val_pred = model.predict(X_val_tfidf)
    print("Validation Accuracy :", accuracy_score(y_val, y_val_pred))
    print("Validation Precision:", precision_score(y_val, y_val_pred))
    print("Validation Recall   :", recall_score(y_val, y_val_pred))
    print("Validation F1 Score :", f1_score(y_val, y_val_pred))

    y_test_pred = model.predict(X_test_tfidf)
    print("===== BASELINE TEST RESULTS =====")
    print("Accuracy :", accuracy_score(y_test, y_test_pred))
    print("Precision:", precision_score(y_test, y_test_pred))
    print("Recall   :", recall_score(y_test, y_test_pred))
    print("F1 Score :", f1_score(y_test, y_test_pred))

    print(classification_report(y_test, y_test_pred, target_names=["NOT", "CLICKBAIT"]))

    os.makedirs(os.path.dirname(MODEL_PATH) or ".", exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(tfidf_vec, VECTORIZER_PATH)
    print(f"Model saved to {MODEL_PATH} and Vectorizer saved to {VECTORIZER_PATH}")

    return model, tfidf_vec


# Initialize / load TF-IDF model and vectorizer
if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
    print("Loading pre-trained TF-IDF model...", flush=True)
    baseline_model = joblib.load(MODEL_PATH)
    print("Model loaded. Loading TF-IDF vectorizer...", flush=True)
    tfidf = joblib.load(VECTORIZER_PATH)
    print("Vectorizer loaded.", flush=True)
    if not hasattr(baseline_model, 'multi_class'):
        baseline_model.multi_class = 'auto'
    print("TF-IDF model and vectorizer loaded successfully!", flush=True)
else:
    baseline_model, tfidf = train_and_save_model()


# ----------------------------------------------------
# DistilBERT Model Integration (PyTorch & Transformers)
# ----------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using compute device: {device}", flush=True)

distilbert_tokenizer = None
distilbert_model = None


class FusionClassifier(nn.Module):
    """Hybrid DistilBERT + ByT5 classification head as defined in Clickbait_1.ipynb"""
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2240, 512)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(512, 128)
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(0.2)
        self.out = nn.Linear(128, 2)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.drop2(x)
        return self.out(x)


fusion_model = None
fusion_distilbert_tokenizer = None
fusion_distilbert_encoder = None
fusion_byt5_tokenizer = None
fusion_byt5_encoder = None


def load_fusion_at_startup():
    global fusion_model, fusion_distilbert_tokenizer, fusion_distilbert_encoder
    global fusion_byt5_tokenizer, fusion_byt5_encoder

    if not os.path.exists(FUSION_WEIGHTS_PATH):
        print(
            f"Fusion model unavailable: trained weights not found at {FUSION_WEIGHTS_PATH}.",
            flush=True
        )
        return

    try:
        print(f"Loading fusion weights from {FUSION_WEIGHTS_PATH} ...", flush=True)
        fusion_distilbert_tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        fusion_distilbert_encoder = AutoModel.from_pretrained("distilbert-base-uncased").to(device)
        fusion_byt5_tokenizer = ByT5Tokenizer.from_pretrained("google/byt5-small")
        fusion_byt5_encoder = T5EncoderModel.from_pretrained("google/byt5-small").to(device)

        fusion_model = FusionClassifier().to(device)
        checkpoint = torch.load(FUSION_WEIGHTS_PATH, map_location=device, weights_only=True)
        state_dict = checkpoint.get("state_dict", checkpoint)
        fusion_model.load_state_dict(state_dict)
        fusion_distilbert_encoder.eval()
        fusion_byt5_encoder.eval()
        fusion_model.eval()
        print("Fusion model and feature encoders loaded successfully!", flush=True)
    except Exception as exc:
        print(f"Fusion model initialization error: {exc}", flush=True)
        fusion_model = None
        fusion_distilbert_tokenizer = None
        fusion_distilbert_encoder = None
        fusion_byt5_tokenizer = None
        fusion_byt5_encoder = None


def load_distilbert_at_startup():
    global distilbert_tokenizer, distilbert_model
    try:
        if os.path.exists(DISTILBERT_DIR) and os.path.exists(os.path.join(DISTILBERT_DIR, "config.json")):
            print(f"Loading DistilBERT model from local directory {DISTILBERT_DIR} ...", flush=True)
            distilbert_tokenizer = AutoTokenizer.from_pretrained(DISTILBERT_DIR, local_files_only=True)
            distilbert_model = AutoModelForSequenceClassification.from_pretrained(DISTILBERT_DIR, local_files_only=True)
        else:
            model_name = "ENTUM-AI/distilbert-clickbait-classifier"
            print(f"Loading DistilBERT model from Hub {model_name} ...", flush=True)
            distilbert_tokenizer = AutoTokenizer.from_pretrained(model_name)
            distilbert_model = AutoModelForSequenceClassification.from_pretrained(model_name)
            os.makedirs(DISTILBERT_DIR, exist_ok=True)
            distilbert_tokenizer.save_pretrained(DISTILBERT_DIR)
            distilbert_model.save_pretrained(DISTILBERT_DIR)

        distilbert_model.to(device)
        distilbert_model.eval()
        print("DistilBERT model and tokenizer loaded successfully at startup!", flush=True)
    except Exception as exc:
        print(f"Notice: DistilBERT initialization error: {exc}", flush=True)
        distilbert_tokenizer = None
        distilbert_model = None


# Load DistilBERT once at application startup
load_distilbert_at_startup()
load_fusion_at_startup()


def predict_headline(headline):
    """Prediction function using the baseline TF-IDF + Logistic Regression model."""
    if headline is None or not isinstance(headline, str):
        return None, None
    clean_text = basic_preprocess(headline)
    if not clean_text:
        return None, None
    text_tfidf = tfidf.transform([clean_text])
    prediction = baseline_model.predict(text_tfidf)[0]
    probability = baseline_model.predict_proba(text_tfidf)[0]
    label = "CLICKBAIT" if prediction == 1 else "NOT"
    confidence = float(probability[prediction])
    return label, confidence


predict_clickbait = predict_headline


def predict_distilbert(headline):
    """Prediction function using the newly integrated DistilBERT model."""
    if headline is None or not isinstance(headline, str):
        return None, None
    clean_text = headline.strip()
    if not clean_text:
        return None, None
    if distilbert_model is None or distilbert_tokenizer is None:
        return None, None

    inputs = distilbert_tokenizer(
        clean_text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    ).to(device)

    with torch.no_grad():
        outputs = distilbert_model(**inputs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1)[0]
        pred_idx = int(torch.argmax(probs).item())
        confidence = float(probs[pred_idx].item())

    # Map output label according to model configuration
    label_map = getattr(distilbert_model.config, 'id2label', {0: "Non-Clickbait", 1: "Clickbait"})
    raw_label = str(label_map.get(pred_idx, "Clickbait" if pred_idx == 1 else "Non-Clickbait")).upper()

    if "NON" in raw_label or "NOT" in raw_label or pred_idx == 0:
        label = "NOT"
    else:
        label = "CLICKBAIT"

    return label, confidence


def fusion_predict_pipeline(headlines):
    """Return class probabilities for a batch of headlines using the fusion model."""
    if (
        fusion_model is None
        or fusion_distilbert_tokenizer is None
        or fusion_distilbert_encoder is None
        or fusion_byt5_tokenizer is None
        or fusion_byt5_encoder is None
    ):
        raise RuntimeError("Fusion model or feature encoders are unavailable.")

    clean_texts = [basic_preprocess(text) for text in headlines]
    distilbert_inputs = fusion_distilbert_tokenizer(
        clean_texts,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    ).to(device)
    byt5_inputs = fusion_byt5_tokenizer(
        clean_texts,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    ).to(device)

    with torch.inference_mode():
        semantic_features = fusion_distilbert_encoder(**distilbert_inputs).last_hidden_state[:, 0, :]
        byt5_hidden = fusion_byt5_encoder(**byt5_inputs).last_hidden_state
        mask = byt5_inputs["attention_mask"].unsqueeze(-1).to(byt5_hidden.dtype)
        character_features = (byt5_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        fused_features = torch.cat([semantic_features, character_features], dim=1)
        probabilities = torch.softmax(fusion_model(fused_features), dim=1)
    return probabilities.cpu().numpy()


def predict_fusion(headline):
    """Predict using the notebook's DistilBERT + ByT5 feature-fusion model."""
    if not isinstance(headline, str) or not headline.strip():
        return None, None

    probabilities = fusion_predict_pipeline([headline])[0]
    prediction = int(probabilities.argmax())
    label = "CLICKBAIT" if prediction == 1 else "NOT"
    return label, float(probabilities[prediction])


# ----------------------------------------------------
# Character Adversarial Perturbation Attacks
# ----------------------------------------------------
def character_substitution_attack(text):
    substitutions = {
        'o': '0', 'O': '0', 'e': '3', 'E': '3',
        'a': '@', 'A': '@', 'i': '1', 'I': '1',
        's': '5', 'S': '5', 't': '7', 'T': '7'
    }
    attacked_text = ""
    for char in text:
        if char in substitutions:
            attacked_text += substitutions[char]
        else:
            attacked_text += char
    return attacked_text


def character_insertion_attack(text):
    insertions = {
        'a': 'a.', 'e': 'e.', 'i': 'i.', 'o': 'o.', 'u': 'u.',
        'A': 'A.', 'E': 'E.', 'I': 'I.', 'O': 'O.', 'U': 'U.'
    }
    attacked_text = ""
    for char in text:
        if char in insertions:
            attacked_text += insertions[char]
        else:
            attacked_text += char
    return attacked_text


def character_deletion_attack(text):
    targets = {'e', 'a', 'E', 'A'}
    attacked_text = ""
    for char in text:
        if char in targets:
            continue
        attacked_text += char
    return attacked_text


# ----------------------------------------------------
# Flask Routes
# ----------------------------------------------------
app = Flask(__name__, static_folder='.', template_folder='.')


def _gemini_api_request(model, payload, api_key):
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?"
        f"{urllib.parse.urlencode({'key': api_key})}"
    )
    api_request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST'
    )

    try:
        with urllib.request.urlopen(api_request, timeout=120) as response:
            return json.loads(response.read().decode('utf-8'))
    except urllib.error.HTTPError as exc:
        try:
            error_data = json.loads(exc.read().decode('utf-8'))
            message = error_data.get('error', {}).get('message', 'Gemini rejected the request.')
        except (json.JSONDecodeError, UnicodeDecodeError):
            message = 'Gemini rejected the request.'
        raise RuntimeError(message) from exc
    except urllib.error.URLError as exc:
        reason = exc.reason
        raise RuntimeError(
            f'Could not connect to the Gemini API ({type(reason).__name__}: {reason}).'
        ) from exc


def _gemini_audio_as_wav(audio_data, mime_type):
    audio_bytes = base64.b64decode(audio_data)
    if 'pcm' not in mime_type.lower() and 'l16' not in mime_type.lower():
        return audio_data, mime_type or 'audio/wav'

    rate = re.search(r'rate=(\d+)', mime_type, re.IGNORECASE)
    sample_rate = int(rate.group(1)) if rate else 24000
    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, 'wb') as audio_file:
        audio_file.setnchannels(1)
        audio_file.setsampwidth(2)
        audio_file.setframerate(sample_rate)
        audio_file.writeframes(audio_bytes)
    return base64.b64encode(wav_buffer.getvalue()).decode('ascii'), 'audio/wav'


@app.route('/api/gemini/<action>', methods=['POST'])
def gemini_action_route(action):
    if action not in {'neutralize', 'factcheck', 'tts', 'image'}:
        return jsonify({'error': 'Unknown Gemini action.'}), 404

    data = request.get_json(silent=True) or {}
    headline = data.get('headline')
    if not isinstance(headline, str) or not headline.strip():
        return jsonify({'error': 'Please enter a headline.'}), 400
    if len(headline) > 2000:
        return jsonify({'error': 'Headlines must be 2,000 characters or fewer.'}), 400

    api_key = os.environ.get('GEMINI_API_KEY', '').strip()
    if not api_key:
        return jsonify({'error': 'Gemini is not configured. Set the GEMINI_API_KEY environment variable and restart the server.'}), 503

    if action == 'neutralize':
        model = 'gemini-3-flash-preview'
        payload = {
            'contents': [{'parts': [{'text': f'Analyze and neutralize this headline: "{headline}". Output JSON with keys "objective", "concise", "journalistic", and "triggers" (array of strings).'}]}],
            'systemInstruction': {'parts': [{'text': 'Act as an expert news editor and AI ethics researcher. Convert sensational clickbait into objective titles and list psychological triggers.'}]},
            'generationConfig': {'responseMimeType': 'application/json'}
        }
    elif action == 'factcheck':
        model = 'gemini-3-flash-preview'
        payload = {
            'contents': [{'parts': [{'text': f'Search the web and fact-check this headline claim: "{headline}". Provide a cautious verdict and cite the supporting web sources.'}]}],
            'tools': [{'google_search': {}}]
        }
    elif action == 'tts':
        model = 'gemini-2.5-flash-preview-tts'
        payload = {
            'contents': [{'parts': [{'text': f'Say in a dramatic, suspenseful clickbait announcer voice: "{headline}"'}]}],
            'generationConfig': {
                'responseModalities': ['AUDIO'],
                'speechConfig': {'voiceConfig': {'prebuiltVoiceConfig': {'voiceName': 'Fenrir'}}}
            }
        }
    else:
        model = 'gemini-3.1-flash-lite-image'
        payload = {
            'contents': [{'parts': [{'text': f'Create a dramatic YouTube news thumbnail image illustrating: "{headline}"'}]}],
            'generationConfig': {'responseModalities': ['TEXT', 'IMAGE']}
        }

    try:
        result = _gemini_api_request(model, payload, api_key)
        candidate = (result.get('candidates') or [{}])[0]
        parts = candidate.get('content', {}).get('parts', [])

        if action == 'neutralize':
            response_text = next((part.get('text') for part in parts if part.get('text')), '')
            response_text = re.sub(r'^```(?:json)?\s*|\s*```$', '', response_text.strip(), flags=re.IGNORECASE)
            neutralized = json.loads(response_text)
            return jsonify({
                'objective': neutralized.get('objective', ''),
                'concise': neutralized.get('concise', ''),
                'journalistic': neutralized.get('journalistic', ''),
                'triggers': neutralized.get('triggers', [])
            })

        if action == 'factcheck':
            response_text = '\n'.join(part.get('text', '') for part in parts if part.get('text'))
            metadata = candidate.get('groundingMetadata', {})
            source_items = metadata.get('groundingChunks', [])
            source_items += metadata.get('groundingAttributions', [])
            sources = []
            seen_urls = set()
            for item in source_items:
                web_source = item.get('web', item)
                title = web_source.get('title')
                uri = web_source.get('uri')
                if title and uri and uri not in seen_urls:
                    sources.append({'title': title, 'uri': uri})
                    seen_urls.add(uri)
            return jsonify({'text': response_text, 'sources': sources})

        inline_data = next((part.get('inlineData') for part in parts if part.get('inlineData')), None)
        if not inline_data or not inline_data.get('data'):
            raise RuntimeError('Gemini returned no audio.' if action == 'tts' else 'Gemini returned no image.')

        if action == 'tts':
            audio_data, mime_type = _gemini_audio_as_wav(
                inline_data['data'], inline_data.get('mimeType', '')
            )
            return jsonify({'audio_data': audio_data, 'audio_mime_type': mime_type})

        return jsonify({
            'image_data': inline_data['data'],
            'image_mime_type': inline_data.get('mimeType', 'image/png')
        })
    except (RuntimeError, json.JSONDecodeError, ValueError) as exc:
        return jsonify({'error': str(exc) or 'Gemini returned an invalid response.'}), 502


@app.route('/', methods=['GET'])
def serve_home():
    return send_file('clickbait.html')


@app.route('/predict', methods=['POST'])
def predict_route():
    data = request.get_json(silent=True)
    if not data or 'headline' not in data:
        return jsonify({"error": "Please enter a headline."}), 400

    headline = data.get('headline')
    if headline is None or not isinstance(headline, str) or not headline.strip():
        return jsonify({"error": "Please enter a headline."}), 400

    model_choice = str(data.get('model', 'tfidf')).lower().strip()

    if model_choice == 'compare':
        tfidf_label, tfidf_conf = predict_headline(headline)
        bert_label, bert_conf = predict_distilbert(headline)

        if tfidf_label is None or bert_label is None:
            return jsonify({"error": "Unable to analyze headline across models."}), 400

        response_data = {
            "headline": headline,
            "model": "compare",
            "tfidf": {
                "model_name": "TF-IDF + Logistic Regression",
                "prediction": tfidf_label,
                "confidence": round(tfidf_conf, 4)
            },
            "distilbert": {
                "model_name": "DistilBERT Transformer",
                "prediction": bert_label,
                "confidence": round(bert_conf, 4)
            },
            # Default backward-compatible keys
            "prediction": bert_label,
            "confidence": round(bert_conf, 4)
        }
        if fusion_model is not None:
            fusion_label, fusion_conf = predict_fusion(headline)
            if fusion_label is not None:
                response_data["fusion"] = {
                    "model_name": "DistilBERT + ByT5 Fusion",
                    "prediction": fusion_label,
                    "confidence": round(fusion_conf, 4)
                }
        return jsonify(response_data)

    elif model_choice in ['distilbert', 'bert', 'transformer']:
        label, confidence = predict_distilbert(headline)
        if label is None:
            return jsonify({"error": "DistilBERT model unavailable or headline invalid."}), 400

        return jsonify({
            "headline": headline,
            "prediction": label,
            "confidence": round(confidence, 4),
            "model": "distilbert",
            "model_name": "DistilBERT Transformer"
        })

    elif model_choice == 'fusion':
        if fusion_model is None:
            return jsonify({
                "error": "Fusion model unavailable. Train/save fusion_model.pth and restart the server."
            }), 503
        label, confidence = predict_fusion(headline)
        if label is None:
            return jsonify({"error": "Fusion model could not analyze this headline."}), 503
        return jsonify({
            "headline": headline,
            "prediction": label,
            "confidence": round(confidence, 4),
            "model": "fusion",
            "model_name": "DistilBERT + ByT5 Fusion"
        })

    else:
        # Default: TF-IDF
        label, confidence = predict_headline(headline)
        if label is None:
            return jsonify({"error": "Please enter a headline."}), 400

        return jsonify({
            "headline": headline,
            "prediction": label,
            "confidence": round(confidence, 4),
            "model": "tfidf",
            "model_name": "TF-IDF + Logistic Regression"
        })


@app.route('/adversarial', methods=['POST'])
def adversarial_route():
    data = request.get_json(silent=True)
    if not data or 'headline' not in data:
        return jsonify({"error": "Please enter a headline."}), 400

    headline = data.get('headline')
    if headline is None or not isinstance(headline, str) or not headline.strip():
        return jsonify({"error": "Please enter a headline."}), 400

    attack_type = str(data.get('attack_type', 'substitution')).lower().strip()
    model_choice = str(data.get('model', 'tfidf')).lower().strip()

    if attack_type == 'insertion':
        adv_headline = character_insertion_attack(headline)
    elif attack_type == 'deletion':
        adv_headline = character_deletion_attack(headline)
    elif attack_type in ['none', 'original', 'no_attack']:
        adv_headline = headline
        attack_type = 'none'
    else:
        adv_headline = character_substitution_attack(headline)
        attack_type = 'substitution'

    if model_choice == 'compare':
        tfidf_orig_label, tfidf_orig_conf = predict_headline(headline)
        tfidf_adv_label, tfidf_adv_conf = predict_headline(adv_headline)
        bert_orig_label, bert_orig_conf = predict_distilbert(headline)
        bert_adv_label, bert_adv_conf = predict_distilbert(adv_headline)

        if tfidf_orig_label is None or bert_orig_label is None:
            return jsonify({"error": "Unable to analyze headline."}), 400

        response_data = {
            "original": {
                "headline": headline,
                "prediction": tfidf_orig_label,
                "confidence": round(tfidf_orig_conf, 4)
            },
            "adversarial": {
                "headline": adv_headline,
                "prediction": tfidf_adv_label,
                "confidence": round(tfidf_adv_conf, 4)
            },
            "attack_type": attack_type,
            "model": "compare",
            "compare": {
                "tfidf": {
                    "original": {"prediction": tfidf_orig_label, "confidence": round(tfidf_orig_conf, 4)},
                    "adversarial": {"prediction": tfidf_adv_label, "confidence": round(tfidf_adv_conf, 4)}
                },
                "distilbert": {
                    "original": {"prediction": bert_orig_label, "confidence": round(bert_orig_conf, 4)},
                    "adversarial": {"prediction": bert_adv_label, "confidence": round(bert_adv_conf, 4)}
                }
            }
        }
        if fusion_model is not None:
            fusion_orig_label, fusion_orig_conf = predict_fusion(headline)
            fusion_adv_label, fusion_adv_conf = predict_fusion(adv_headline)
            if fusion_orig_label is not None and fusion_adv_label is not None:
                response_data["compare"]["fusion"] = {
                    "original": {
                        "prediction": fusion_orig_label,
                        "confidence": round(fusion_orig_conf, 4)
                    },
                    "adversarial": {
                        "prediction": fusion_adv_label,
                        "confidence": round(fusion_adv_conf, 4)
                    }
                }
        return jsonify(response_data)

    if model_choice == 'fusion':
        if fusion_model is None:
            return jsonify({
                "error": "Fusion model unavailable. Train/save fusion_model.pth and restart the server."
            }), 503
        predict_fn = predict_fusion
    else:
        predict_fn = predict_distilbert if model_choice in ['distilbert', 'bert', 'transformer'] else predict_headline

    orig_label, orig_conf = predict_fn(headline)
    adv_label, adv_conf = predict_fn(adv_headline)

    if orig_label is None or adv_label is None:
        return jsonify({"error": "Unable to analyze headline."}), 400

    return jsonify({
        "original": {
            "headline": headline,
            "prediction": orig_label,
            "confidence": round(orig_conf, 4)
        },
        "adversarial": {
            "headline": adv_headline,
            "prediction": adv_label,
            "confidence": round(adv_conf, 4)
        },
        "attack_type": attack_type,
        "model": "fusion" if model_choice == 'fusion' else (
            "distilbert" if model_choice in ['distilbert', 'bert', 'transformer'] else "tfidf"
        )
    })


# ----------------------------------------------------
# Text Explainability
# ----------------------------------------------------
try:
    print("Initializing LIME text explainer...", flush=True)
    from lime.lime_text import LimeTextExplainer
    lime_explainer = LimeTextExplainer(class_names=["NOT", "CLICKBAIT"])
    print("LIME text explainer initialized successfully!", flush=True)
except Exception as e:
    print("Warning: LIME initialization notice:", e, flush=True)
    lime_explainer = None


def lime_predict_pipeline(texts):
    clean_texts = [basic_preprocess(t) for t in texts]
    text_tfidf = tfidf.transform(clean_texts)
    return baseline_model.predict_proba(text_tfidf)


def explain_prediction(headline, model_choice="tfidf", method="lime"):
    if headline is None or not isinstance(headline, str) or not headline.strip():
        return None, None, None, None

    if model_choice == "fusion":
        if fusion_model is None:
            return None, None, None, "Fusion model unavailable."
        predict_pipeline = fusion_predict_pipeline
        label, confidence = predict_fusion(headline)
    else:
        predict_pipeline = lime_predict_pipeline
        label, confidence = predict_headline(headline)

    if label is None:
        return None, None, None, None

    try:
        pred_label_idx = 1 if label == "CLICKBAIT" else 0
        if method == "lime":
            if lime_explainer is None:
                return label, confidence, None, "LIME explainer unavailable."
            options = {"num_features": 6, "labels": (pred_label_idx,)}
            if model_choice == "fusion":
                options["num_samples"] = 300
            exp = lime_explainer.explain_instance(
                basic_preprocess(headline),
                predict_pipeline,
                **options,
            )
            feature_weights = exp.as_list(label=pred_label_idx)
            explanation_items = [
                {"word": str(word), "weight": round(float(weight), 4)}
                for word, weight in feature_weights
            ]
        else:
            import numpy as np
            import shap

            explainer = shap.Explainer(predict_pipeline, fusion_distilbert_tokenizer)
            shap_values = explainer(
                [headline],
                max_evals=100,
                batch_size=8,
            )
            values = np.asarray(shap_values.values)
            tokens = np.asarray(shap_values.data, dtype=object)
            if values.ndim == 3:
                weights = values[0, :, pred_label_idx]
            elif values.ndim == 2:
                weights = values[0]
            else:
                raise ValueError(f"Unexpected SHAP values shape: {values.shape}")
            if tokens.ndim > 1:
                tokens = tokens[0]
            explanation_items = [
                {"word": str(token), "weight": round(float(weight), 4)}
                for token, weight in zip(tokens, weights)
                if str(token).strip()
            ]

        return label, confidence, explanation_items, None
    except Exception as err:
        print(f"{method.upper()} explanation error:", err)
        return label, confidence, None, str(err)


@app.route('/explain', methods=['POST'])
def explain_route():
    data = request.get_json(silent=True)
    if not data or 'headline' not in data:
        return jsonify({"error": "Please enter a headline."}), 400

    headline = data.get('headline')
    if headline is None or not isinstance(headline, str) or not headline.strip():
        return jsonify({"error": "Please enter a headline."}), 400

    model_choice = str(data.get("model", "tfidf")).lower().strip()
    method = str(data.get("method", "lime")).lower().strip()
    if model_choice not in ("tfidf", "fusion"):
        return jsonify({"error": "Explainability supports the tfidf and fusion models."}), 400
    if method not in ("lime", "shap"):
        return jsonify({"error": "Explanation method must be lime or shap."}), 400
    if method == "shap" and model_choice != "fusion":
        return jsonify({"error": "SHAP explanations are currently available for the fusion model."}), 400

    label, confidence, explanation, err_msg = explain_prediction(headline, model_choice, method)
    if label is None:
        status = 503 if model_choice == "fusion" else 400
        return jsonify({"error": err_msg or "Unable to analyze headline."}), status
    if err_msg:
        status = 503 if "unavailable" in err_msg.lower() or method == "shap" else 500
        return jsonify({"error": err_msg}), status

    return jsonify({
        "headline": headline,
        "prediction": label,
        "confidence": round(confidence, 4),
        "model": model_choice,
        "explainer": method,
        "explained_class": label,
        "explanation": explanation
    })


@app.route('/metrics', methods=['GET'])
def metrics_route():
    return jsonify({
        "metrics": {
            "accuracy": 0.8328,
            "precision": 0.8706,
            "recall": 0.8032,
            "f1_score": 0.8355
        },
        "distilbert_metrics": {
            "accuracy": 0.5028,
            "precision": 0.7179,
            "recall": 0.0979,
            "f1_score": 0.1723,
            "architecture": "DistilBERT (distilbert-base-uncased)",
            "max_length": 128
        },
        "fusion_metrics": {
            "test_samples": 3787,
            "positive_class": "CLICKBAIT",
            "clean": {
                "accuracy": 0.8817,
                "precision": 0.8326,
                "recall": 0.9715,
                "f1_score": 0.8967
            },
            "roc_auc": 0.976,
            "evaluation": "Reported in the ICEAMST research paper."
        },
        "dataset": {
            "train_samples": 30296,
            "validation_samples": 3787,
            "test_samples": 3787
        },
        "model_info": {
            "model_type": "TF-IDF + Logistic Regression, DistilBERT Transformer, and optional DistilBERT + ByT5 Fusion",
            "vectorizer": "TF-IDF (1-2 N-Grams)",
            "transformer_model": "DistilBERT (66M params)",
            "adversarial_status": "Enabled (Substitution, Insertion, Deletion)",
            "explainability": "LIME and SHAP"
        },
        "status": {
            "model_online": True,
            "distilbert_online": distilbert_model is not None,
            "fusion_online": fusion_model is not None,
            "api_connected": True,
            "explainability_available": lime_explainer is not None,
            "adversarial_available": True
        }
    })


if __name__ == "__main__":
    print("\n" + "=" * 65, flush=True)
    print("✨ ClickGuard AI Server is LIVE and READY!", flush=True)
    print("🌐 Open in your browser: http://127.0.0.1:5000", flush=True)
    print("=" * 65 + "\n", flush=True)
    app.run(host="127.0.0.1", port=5000, debug=False)
