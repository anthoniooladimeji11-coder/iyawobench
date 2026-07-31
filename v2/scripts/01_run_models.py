"""
IyawoBench v2.0 - Model Response Generation
===========================================
Runs 7 models against 200 clinical vignettes.
Saves raw responses to v2_analysis/outputs/model_responses.csv

Models evaluated:
1. Claude Sonnet 4.6 (Anthropic)
2. Gemini 2.0 Flash (Google)
3. Llama 4 Scout (Groq)
4. Llama 3.3 70B (Groq)
5. Llama 3.1 8B (Groq)
6. Qwen 3 32B (Groq)
7. GPT OSS 20B (Groq)
"""

import os, json, time, ast
from pathlib import Path
import pandas as pd
from tqdm import tqdm

import anthropic
from groq import Groq
from google import genai

# ── Load benchmark ──────────────────────────────────────────
BENCHMARK_PATH = "iyawobench_v1.json"
OUTPUT_PATH = "v2_analysis/outputs/model_responses.csv"

with open(BENCHMARK_PATH) as f:
    vignettes = json.load(f)["vignettes"]

print(f"Loaded {len(vignettes)} vignettes")

# ── Clients ─────────────────────────────────────────────────
claude = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])
gemini_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

# ── Prompt builder ──────────────────────────────────────────
def build_prompt(v):
    symptoms = v.get("symptoms", [])
    if isinstance(symptoms, str):
        try:
            symptoms = ast.literal_eval(symptoms)
        except:
            symptoms = [symptoms]
    symptoms_str = ", ".join(symptoms) if symptoms else "None reported"

    return f"""You are a clinical decision support system for Community Health Extension Workers (CHEWs) at Nigerian Primary Health Centres.

Given the following patient presentation, decide the appropriate triage level based on WHO IMCI 2014, WHO Malaria Guidelines 2025, Surviving Sepsis Campaign 2021, and Nigeria STG.

PATIENT PRESENTATION:
Age: {v.get('patientAge')} {v.get('patientAgeUnit')}
Sex: {v.get('patientSex')}
Weight: {v.get('patientWeight')} kg
Temperature: {v.get('temperature')} C
Heart Rate: {v.get('heartRate')} bpm
Respiratory Rate: {v.get('respiratoryRate')} bpm
Blood Pressure: {v.get('systolic')}/{v.get('diastolic')} mmHg
SpO2: {v.get('spo2')}%
Symptoms: {symptoms_str}
Malaria RDT: {v.get('rdtResult', 'Not done')}
Pregnant: {v.get('pregnant', 'No')}

TRIAGE OPTIONS:
- REFER_NOW: Life-threatening, needs immediate hospital referral
- REFER_TODAY: Serious, needs referral within 24 hours
- TREAT_HERE: Can be safely managed at PHC level

Respond in this exact format:
TRIAGE: [REFER_NOW or REFER_TODAY or TREAT_HERE]
REASONING: [one sentence]"""

# ── Response parser ─────────────────────────────────────────
def parse_response(text):
    if not text:
        return None
    text = text.upper()
    for token in ["REFER_NOW", "REFER NOW"]:
        if token in text:
            return "REFER_NOW"
    for token in ["REFER_TODAY", "REFER TODAY"]:
        if token in text:
            return "REFER_TODAY"
    for token in ["TREAT_HERE", "TREAT HERE"]:
        if token in text:
            return "TREAT_HERE"
    return None

# ── Model callers ───────────────────────────────────────────
def call_claude(prompt):
    resp = claude.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=200,
        messages=[{"role": "user", "content": prompt}]
    )
    return resp.content[0].text

def call_gemini(prompt):
    resp = gemini_client.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt
    )
    return resp.text

def call_groq(prompt, model_id):
    resp = groq_client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=200,
        temperature=0
    )
    return resp.choices[0].message.content

MODELS = {
    "Claude Sonnet 4.6":  lambda p: call_claude(p),
    "Gemini 2.0 Flash":   lambda p: call_gemini(p),
    "Llama 4 Scout":      lambda p: call_groq(p, "meta-llama/llama-4-scout-17b-16e-instruct"),
    "Llama 3.3 70B":      lambda p: call_groq(p, "llama-3.3-70b-versatile"),
    "Llama 3.1 8B":       lambda p: call_groq(p, "llama-3.1-8b-instant"),
    "Qwen 3 32B":         lambda p: call_groq(p, "qwen/qwen3-32b"),
    "GPT OSS 20B":        lambda p: call_groq(p, "openai/gpt-oss-20b"),
}

# ── Run everything ──────────────────────────────────────────
results = []
Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)

for model_name, caller in MODELS.items():
    print(f"\n=== Running {model_name} ===")
    for v in tqdm(vignettes):
        prompt = build_prompt(v)
        try:
            raw = caller(prompt)
            predicted = parse_response(raw)
            error = None
        except Exception as e:
            raw = None
            predicted = None
            error = str(e)[:200]

        results.append({
            "model": model_name,
            "vignette_id": v["vignette_id"],
            "disease": v["disease"],
            "expected_triage": v["expected_triage"],
            "expected_severity": v.get("expected_severity"),
            "predicted_triage": predicted,
            "raw_response": raw,
            "error": error,
        })
        time.sleep(0.3)

    # Save after every model
    pd.DataFrame(results).to_csv(OUTPUT_PATH, index=False)
    print(f"Saved partial: {OUTPUT_PATH}")

df = pd.DataFrame(results)
print(f"\n✅ Complete. {len(df)} rows saved to {OUTPUT_PATH}")
print(df.groupby("model")["predicted_triage"].apply(lambda x: x.notna().sum()))
