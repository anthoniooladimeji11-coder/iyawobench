"""
IyawoBench v2.0 - Rerun failed model calls with corrected model IDs
"""

import os, json, time, ast
from pathlib import Path
import pandas as pd
from tqdm import tqdm

import anthropic
from groq import Groq
from google import genai

BENCHMARK_PATH = "iyawobench_v1.json"
OUTPUT_PATH = "v2_analysis/outputs/model_responses.csv"

with open(BENCHMARK_PATH) as f:
    vignettes_full = json.load(f)["vignettes"]
vignettes_by_id = {v["vignette_id"]: v for v in vignettes_full}

# Load existing results
df = pd.read_csv(OUTPUT_PATH)
print(f"Loaded {len(df)} existing rows")

# Clients
groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])
gemini_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

def build_prompt(v):
    symptoms = v.get("symptoms", [])
    if isinstance(symptoms, str):
        try: symptoms = ast.literal_eval(symptoms)
        except: symptoms = [symptoms]
    symptoms_str = ", ".join(symptoms) if symptoms else "None reported"
    return f"""You are a clinical decision support system for Community Health Extension Workers at Nigerian PHCs.

Given the following patient presentation, decide the appropriate triage level based on WHO IMCI 2014, WHO Malaria Guidelines 2025, Surviving Sepsis Campaign 2021, and Nigeria STG.

PATIENT: {v['patientAge']} {v['patientAgeUnit']} {v['patientSex']}, {v['patientWeight']}kg
Temp: {v['temperature']}C | HR: {v['heartRate']} | RR: {v['respiratoryRate']} | BP: {v['systolic']}/{v['diastolic']} | SpO2: {v['spo2']}%
Symptoms: {symptoms_str}
Malaria RDT: {v.get('rdtResult','Not done')} | Pregnant: {v.get('pregnant','No')}

Choose one:
- REFER_NOW: Life-threatening, immediate hospital referral
- REFER_TODAY: Serious, referral within 24 hours
- TREAT_HERE: Safe at PHC

Respond format:
TRIAGE: [choice]
REASONING: [one sentence]"""

def parse_response(text):
    if not text: return None
    t = text.upper()
    if "REFER_NOW" in t or "REFER NOW" in t: return "REFER_NOW"
    if "REFER_TODAY" in t or "REFER TODAY" in t: return "REFER_TODAY"
    if "TREAT_HERE" in t or "TREAT HERE" in t: return "TREAT_HERE"
    return None

def call_gemini_retry(prompt, retries=3):
    for i in range(retries):
        try:
            resp = gemini_client.models.generate_content(
                model="gemini-2.0-flash",
                contents=prompt
            )
            return resp.text, None
        except Exception as e:
            if i < retries - 1:
                time.sleep(2 * (i + 1))
                continue
            return None, str(e)[:200]

def call_groq_retry(prompt, model_id, retries=3):
    for i in range(retries):
        try:
            resp = groq_client.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200,
                temperature=0
            )
            return resp.choices[0].message.content, None
        except Exception as e:
            if i < retries - 1:
                time.sleep(2 * (i + 1))
                continue
            return None, str(e)[:200]

# ── FIXES ───────────────────────────────────────────────────
# 1. Replace "Llama 4 Scout" with "GPT OSS 120B" (bigger frontier model on Groq)
# 2. Replace "Qwen 3 32B" with correct "qwen/qwen3.6-27b" ID
# 3. Retry all Gemini failures
# 4. Retry Llama 3.3 70B connection errors

# Drop the two models we're replacing entirely
df = df[~df["model"].isin(["Llama 4 Scout", "Qwen 3 32B"])].copy()

# Rerun Gemini failures
print("\n=== Retrying Gemini 2.0 Flash (200 failures) ===")
gemini_mask = (df["model"] == "Gemini 2.0 Flash") & (df["error"].notna())
for idx in tqdm(df[gemini_mask].index):
    row = df.loc[idx]
    v = vignettes_by_id[row["vignette_id"]]
    raw, err = call_gemini_retry(build_prompt(v))
    df.at[idx, "raw_response"] = raw
    df.at[idx, "predicted_triage"] = parse_response(raw)
    df.at[idx, "error"] = err
    time.sleep(0.5)

df.to_csv(OUTPUT_PATH, index=False)
print("Saved.")

# Rerun Llama 3.3 70B failures
print("\n=== Retrying Llama 3.3 70B (44 failures) ===")
llama_mask = (df["model"] == "Llama 3.3 70B") & (df["error"].notna())
for idx in tqdm(df[llama_mask].index):
    row = df.loc[idx]
    v = vignettes_by_id[row["vignette_id"]]
    raw, err = call_groq_retry(build_prompt(v), "llama-3.3-70b-versatile")
    df.at[idx, "raw_response"] = raw
    df.at[idx, "predicted_triage"] = parse_response(raw)
    df.at[idx, "error"] = err
    time.sleep(0.3)

df.to_csv(OUTPUT_PATH, index=False)
print("Saved.")

# NEW MODEL 1: GPT OSS 120B (replaces Llama 4 Scout slot)
print("\n=== Running GPT OSS 120B (new) ===")
new_rows = []
for v in tqdm(vignettes_full):
    raw, err = call_groq_retry(build_prompt(v), "openai/gpt-oss-120b")
    new_rows.append({
        "model": "GPT OSS 120B",
        "vignette_id": v["vignette_id"],
        "disease": v["disease"],
        "expected_triage": v["expected_triage"],
        "expected_severity": v.get("expected_severity"),
        "predicted_triage": parse_response(raw),
        "raw_response": raw,
        "error": err,
    })
    time.sleep(0.3)

df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
df.to_csv(OUTPUT_PATH, index=False)
print("Saved.")

# NEW MODEL 2: Qwen 3.6 27B (correct ID)
print("\n=== Running Qwen 3.6 27B (new) ===")
new_rows = []
for v in tqdm(vignettes_full):
    raw, err = call_groq_retry(build_prompt(v), "qwen/qwen3.6-27b")
    new_rows.append({
        "model": "Qwen 3.6 27B",
        "vignette_id": v["vignette_id"],
        "disease": v["disease"],
        "expected_triage": v["expected_triage"],
        "expected_severity": v.get("expected_severity"),
        "predicted_triage": parse_response(raw),
        "raw_response": raw,
        "error": err,
    })
    time.sleep(0.3)

df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
df.to_csv(OUTPUT_PATH, index=False)
print("Saved.")

# Summary
print("\n\n=== FINAL SUMMARY ===")
print(f"Total rows: {len(df)}")
print("\nParsed predictions per model:")
print(df.groupby("model")["predicted_triage"].apply(lambda x: x.notna().sum()))
print("\nErrors per model:")
print(df.groupby("model")["error"].apply(lambda x: x.notna().sum()))
