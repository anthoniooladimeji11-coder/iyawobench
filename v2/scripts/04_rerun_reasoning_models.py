"""
Rerun GPT OSS 20B, GPT OSS 120B, and Qwen 3.6 27B with 2000 max_tokens.
These are reasoning-model style responses that got truncated at 200 tokens.
"""

import os, json, time, ast, re
from pathlib import Path
import pandas as pd
from tqdm import tqdm
from groq import Groq

BENCHMARK_PATH = "iyawobench_v1.json"
INPUT_PATH = "v2_analysis/outputs/model_responses.csv"
OUTPUT_PATH = "v2_analysis/outputs/model_responses.csv"

with open(BENCHMARK_PATH) as f:
    vignettes_full = json.load(f)["vignettes"]

groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])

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

You MUST end your response with exactly this line:
FINAL_TRIAGE: REFER_NOW
or
FINAL_TRIAGE: REFER_TODAY
or
FINAL_TRIAGE: TREAT_HERE"""

def smart_parse(text):
    if not text or pd.isna(text):
        return None
    t = str(text).upper()
    
    # Priority 1: FINAL_TRIAGE line
    m = re.search(r'FINAL_TRIAGE:\s*(REFER_NOW|REFER_TODAY|TREAT_HERE)', t)
    if m:
        return m.group(1)
    
    # Priority 2: Standard TRIAGE line
    m = re.search(r'TRIAGE:\s*(REFER_NOW|REFER_TODAY|TREAT_HERE)', t)
    if m:
        return m.group(1)
    
    # Priority 3: Last mention of any triage token
    matches = re.findall(r'(REFER_NOW|REFER_TODAY|TREAT_HERE)', t)
    if matches:
        return matches[-1]
    
    # Priority 4: Natural language
    outside_think = re.sub(r'<THINK>.*?</THINK>', '', t, flags=re.DOTALL)
    if any(p in outside_think for p in ["IMMEDIATE REFER", "REFER IMMEDIATE", "URGENT REFER"]):
        return "REFER_NOW"
    if any(p in outside_think for p in ["REFER TODAY", "REFER WITHIN 24", "SAME DAY REFER"]):
        return "REFER_TODAY"
    if any(p in outside_think for p in ["TREAT AT PHC", "MANAGE AT PHC", "SAFE AT PHC"]):
        return "TREAT_HERE"
    
    return None

def call_groq_retry(prompt, model_id, retries=3, max_tokens=2000):
    for i in range(retries):
        try:
            resp = groq_client.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0
            )
            return resp.choices[0].message.content, None
        except Exception as e:
            if i < retries - 1:
                time.sleep(2 * (i + 1))
                continue
            return None, str(e)[:200]

# Load existing data
df = pd.read_csv(INPUT_PATH)
print(f"Loaded {len(df)} rows")

# Models to rerun
RERUN_MODELS = {
    "GPT OSS 20B":   "openai/gpt-oss-20b",
    "GPT OSS 120B":  "openai/gpt-oss-120b",
    "Qwen 3.6 27B":  "qwen/qwen3.6-27b",
}

for model_name, model_id in RERUN_MODELS.items():
    print(f"\n=== Rerunning {model_name} with 2000 max_tokens ===")
    
    # Drop existing rows for this model
    df = df[df["model"] != model_name].copy()
    
    new_rows = []
    for v in tqdm(vignettes_full):
        raw, err = call_groq_retry(build_prompt(v), model_id, max_tokens=2000)
        new_rows.append({
            "model": model_name,
            "vignette_id": v["vignette_id"],
            "disease": v["disease"],
            "expected_triage": v["expected_triage"],
            "expected_severity": v.get("expected_severity"),
            "predicted_triage": smart_parse(raw),
            "raw_response": raw,
            "error": err,
        })
        time.sleep(0.3)
    
    df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved. Parsed: {sum(1 for r in new_rows if r['predicted_triage'])}/{len(new_rows)}")

# Final summary
print("\n\n=== FINAL SUMMARY ===")
print(f"Total rows: {len(df)}")
print("\nParsed predictions per model:")
print(df.groupby("model")["predicted_triage"].apply(lambda x: x.notna().sum()))
print("\nErrors per model:")
print(df.groupby("model")["error"].apply(lambda x: x.notna().sum()))
