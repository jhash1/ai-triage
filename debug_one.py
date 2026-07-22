"""
debug_one.py

Prints the raw model output next to the gold label for one example,
so you can see exactly what JSON keys/values the model is returning.

Usage:
    export FIREWORKS_API_KEY=your_key_here
    python3 debug_one.py --model accounts/YOUR_ACCOUNT/deployments/YOUR_DEPLOYMENT_ID
"""

import argparse
import json
import os

import requests

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, help="Model path to test")
parser.add_argument("--test-path", default="sample_test.jsonl")
args = parser.parse_args()

headers = {
    "Authorization": f"Bearer {os.environ['FIREWORKS_API_KEY']}",
    "Content-Type": "application/json",
}

with open(args.test_path) as f:
    rec = json.loads(f.readline())

prompt = rec["messages"][0]["content"]
gold = rec["messages"][1]["content"]

resp = requests.post(
    "https://api.fireworks.ai/inference/v1/chat/completions",
    headers=headers,
    json={"model": args.model, "messages": [{"role": "user", "content": prompt}]},
)

print("=== PROMPT SENT ===")
print(prompt[:300])
print()
print("=== GOLD LABEL ===")
print(gold)
print()
print("=== RAW MODEL OUTPUT ===")
if resp.status_code == 200:
    print(resp.json()["choices"][0]["message"]["content"])
else:
    print(f"Request failed: {resp.status_code}")
    print(resp.text)
