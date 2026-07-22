"""
sanity_check.py

Quick smoke test: confirms your Fireworks API key, network access, and the
OpenAI-compatible client all work -- before you touch fine-tuning or the
full eval. Run this first when setting up, and again any time something
in the pipeline seems broken, to isolate "auth/network" from "model/data"
issues.

Usage:
    export FIREWORKS_API_KEY=your_key_here
    python sanity_check.py
    python sanity_check.py --model accounts/YOUR_ACCOUNT/models/ai-triage-classifier-v1
"""

import argparse
import json
import os
import sys

from openai import OpenAI

TEST_TICKET = (
    'Ticket:\nSubject: Urgent: server down\n\n'
    'Our production server has been down for 20 minutes.\n\n'
    'Classify this ticket. Respond with JSON: '
    '{"type": ..., "queue": ..., "priority": ...}'
)


def check_api_key():
    key = os.environ.get("FIREWORKS_API_KEY")
    if not key:
        print("FAIL: FIREWORKS_API_KEY is not set in your environment.")
        print("  Fix: export FIREWORKS_API_KEY=your_key_here")
        sys.exit(1)
    print(f"OK: FIREWORKS_API_KEY is set ({key[:6]}...{key[-4:]})")
    return key


def check_model_call(client, model_id, label):
    print(f"\nTesting {label}: {model_id}")
    try:
        resp = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": TEST_TICKET}],
            temperature=0,
        )
        content = resp.choices[0].message.content
        print(f"  Raw response: {content}")

        try:
            parsed = json.loads(content)
            print(f"  OK: Valid JSON returned -> {parsed}")
        except json.JSONDecodeError:
            print("  WARNING: Response is not valid JSON on its own.")
            print("  This is expected for a base model without fine-tuning --")
            print("  your run_eval.py's extract_json() handles this case.")
        return True
    except Exception as e:
        print(f"  FAIL: {e}")
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-model",
        default="accounts/fireworks/models/qwen2p5-7b-instruct",
        help="Base model to test (defaults to a standard tunable model)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Your fine-tuned model path, if you have one deployed yet",
    )
    args = parser.parse_args()

    print("=== AI Triage: Fireworks sanity check ===\n")
    key = check_api_key()

    client = OpenAI(
        api_key=key,
        base_url="https://api.fireworks.ai/inference/v1",
    )

    base_ok = check_model_call(client, args.base_model, "base model")

    if args.model:
        ft_ok = check_model_call(client, args.model, "fine-tuned model")
    else:
        ft_ok = None
        print("\n(No --model passed -- skipping fine-tuned model check. "
              "Run again with --model once you've deployed one.)")

    print("\n=== Summary ===")
    print(f"Base model call:       {'OK' if base_ok else 'FAILED'}")
    print(f"Fine-tuned model call: {'OK' if ft_ok else ('SKIPPED' if ft_ok is None else 'FAILED')}")

    if base_ok and (ft_ok or ft_ok is None):
        print("\nYou're good to proceed to fine-tuning / the full eval.")
    else:
        print("\nFix the failures above before running fine-tuning or run_eval.py.")
        sys.exit(1)


if __name__ == "__main__":
    main()
