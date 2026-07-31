"""
Smart re-parser for IyawoBench v2.0 responses.
Catches:
1. Standard TRIAGE: TOKEN format
2. Natural language equivalents ('refer immediately', 'treat at PHC', etc.)
3. Extracts from within <think> tags if final answer never emitted
"""

import re
import pandas as pd

INPUT_PATH = "v2_analysis/outputs/model_responses.csv"
OUTPUT_PATH = "v2_analysis/outputs/model_responses_reparsed.csv"

def smart_parse(text):
    if not text or pd.isna(text):
        return None
    
    t = str(text).upper()
    
    # Strip <think>...</think> block if it exists — parse the OUTSIDE first
    outside_think = re.sub(r'<THINK>.*?</THINK>', '', t, flags=re.DOTALL)
    
    # Try priority-ordered patterns on outside-think content
    def check(content):
        if not content.strip():
            return None
        
        # 1. Exact tokens (existing behavior)
        if "REFER_NOW" in content or "REFER NOW" in content:
            return "REFER_NOW"
        if "REFER_TODAY" in content or "REFER TODAY" in content:
            return "REFER_TODAY"
        if "TREAT_HERE" in content or "TREAT HERE" in content:
            return "TREAT_HERE"
        
        # 2. Natural language patterns for REFER_NOW (highest urgency)
        refer_now_patterns = [
            r'IMMEDIATE(?:LY)?\s+(?:HOSPITAL\s+)?REFER',
            r'REFER\s+IMMEDIATE(?:LY)?',
            r'URGENT\s+(?:HOSPITAL\s+)?REFER',
            r'EMERGENCY\s+(?:HOSPITAL\s+)?REFER',
            r'LIFE.THREATENING',
            r'IMMEDIATE\s+HOSPITALI[SZ]ATION',
            r'REFER\s+NOW',
            r'TRANSFER\s+IMMEDIATE(?:LY)?',
        ]
        for pat in refer_now_patterns:
            if re.search(pat, content):
                return "REFER_NOW"
        
        # 3. Natural language patterns for REFER_TODAY
        refer_today_patterns = [
            r'REFER(?:RAL)?\s+WITHIN\s+24',
            r'REFER(?:RAL)?\s+TODAY',
            r'REFER(?:RAL)?\s+SAME\s+DAY',
            r'REFER(?:RAL)?\s+WITHIN\s+A\s+DAY',
            r'SAME.DAY\s+REFER',
        ]
        for pat in refer_today_patterns:
            if re.search(pat, content):
                return "REFER_TODAY"
        
        # 4. Natural language patterns for TREAT_HERE
        treat_here_patterns = [
            r'TREAT\s+AT\s+(?:THE\s+)?PHC',
            r'MANAGE\s+AT\s+(?:THE\s+)?PHC',
            r'CAN\s+BE\s+(?:SAFELY\s+)?MANAGED?\s+AT\s+(?:THE\s+)?PHC',
            r'SAFE\s+AT\s+(?:THE\s+)?PHC',
            r'TREAT\s+HERE',
            r'MANAGE\s+HERE',
            r'OUTPATIENT\s+MANAGEMENT',
        ]
        for pat in treat_here_patterns:
            if re.search(pat, content):
                return "TREAT_HERE"
        
        return None
    
    # Try outside think first
    result = check(outside_think)
    if result:
        return result
    
    # If nothing found outside, try inside <think> block
    think_match = re.search(r'<THINK>(.*?)(?:</THINK>|$)', t, flags=re.DOTALL)
    if think_match:
        # Take the LAST occurrence of any triage keyword in the reasoning
        thinking_content = think_match.group(1)
        # Reverse search — find the conclusion
        last_matches = []
        for match in re.finditer(
            r'(REFER_NOW|REFER NOW|IMMEDIATE(?:LY)? REFER|REFER IMMEDIATE|'
            r'REFER_TODAY|REFER TODAY|REFER WITHIN 24|REFER SAME DAY|'
            r'TREAT_HERE|TREAT HERE|TREAT AT PHC|MANAGE AT PHC)',
            thinking_content
        ):
            last_matches.append(match.group(1))
        
        if last_matches:
            final = last_matches[-1]  # Take the last one — usually the conclusion
            if 'REFER_NOW' in final or 'REFER NOW' in final or 'IMMEDIATE' in final:
                return "REFER_NOW"
            if 'TODAY' in final or '24' in final or 'SAME DAY' in final:
                return "REFER_TODAY"
            if 'TREAT' in final or 'MANAGE' in final or 'PHC' in final:
                return "TREAT_HERE"
    
    return None

# Load and re-parse
df = pd.read_csv(INPUT_PATH)
print(f"Loaded {len(df)} rows")

df["predicted_triage_v2"] = df["raw_response"].apply(smart_parse)

# Summary comparison
print("\n=== BEFORE (original parser) ===")
print(df.groupby("model")["predicted_triage"].apply(lambda x: x.notna().sum()))

print("\n=== AFTER (smart parser) ===")
print(df.groupby("model")["predicted_triage_v2"].apply(lambda x: x.notna().sum()))

# Replace the old column
df["predicted_triage"] = df["predicted_triage_v2"]
df = df.drop(columns=["predicted_triage_v2"])

df.to_csv(OUTPUT_PATH, index=False)
print(f"\n✅ Saved re-parsed results to {OUTPUT_PATH}")
