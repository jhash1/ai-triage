"""
test_tightened_prompt.py

Tests whether explicitly listing the valid queue values in the prompt
fixes the model inventing its own category names, without any retraining.

Usage:
    export FIREWORKS_API_KEY=your_key_here
    python3 test_tightened_prompt.py --model accounts/YOUR_ACCOUNT/deployments/YOUR_DEPLOYMENT_ID
"""

import argparse
import json
import os

import requests

VALID_QUEUES = [
    "Billing and Payments", "Customer Service", "General Inquiry",
    "Human Resources", "IT Support", "Product Support",
    "Returns and Exchanges", "Sales and Pre-Sales",
    "Service Outages and Maintenance", "Technical Support",
]
VALID_TYPES = ["Incident", "Request", "Problem", "Change"]
VALID_PRIORITIES = ["low", "medium", "high"]

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--test-path", default="sample_test.jsonl")
args = parser.parse_args()

headers = {
    "Authorization": f"Bearer {os.environ['FIREWORKS_API_KEY']}",
    "Content-Type": "application/json",
}

with open(args.test_path) as f:
    rec = json.loads(f.readline())

original_prompt = rec["messages"][0]["content"]
gold = rec["messages"][1]["content"]

# Extract just the ticket text portion (before "Classify this ticket")
ticket_body = original_prompt.split("Classify this ticket")[0].strip()

tightened_prompt = f"""{ticket_body}

Classify this ticket. Respond with JSON using EXACTLY these values:
- "type" must be exactly one of: {VALID_TYPES}
- "queue" must be exactly one of: {VALID_QUEUES}
- "priority" must be exactly one of: {VALID_PRIORITIES}

Do not invent new category names. Pick the closest match from the lists above."""


def call(prompt):
    resp = requests.post(
        "https://api.fireworks.ai/inference/v1/chat/completions",
        headers=headers,
        json={"model": args.model, "messages": [{"role": "user", "content": prompt}]},
    )
    if resp.status_code == 200:
        return resp.json()["choices"][0]["message"]["content"]
    return f"FAILED: {resp.status_code} {resp.text}"


print("=== GOLD LABEL ===")
print(gold)
print()

print("=== ORIGINAL PROMPT OUTPUT ===")
print(call(original_prompt))
print()

print("=== TIGHTENED PROMPT OUTPUT ===")
print(call(tightened_prompt))
