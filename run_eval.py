"""
run_eval.py

Compares the base model (zero-shot) against the fine-tuned classifier on the
held-out test set, scoring exact-match accuracy on type, queue, and priority.

Usage:
    export FIREWORKS_API_KEY=your_key_here
    python run_eval.py --model accounts/YOUR_ACCOUNT/models/ticket-triage-classifier-v1
"""

import argparse
import json
import logging
import os
import re
import time

import requests

BASE_URL = "https://api.fireworks.ai/inference/v1"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler("eval.log")],
)
logger = logging.getLogger(__name__)


class FireworksAPIError(Exception):
    """Raised when the Fireworks API fails after all retries are exhausted."""


def get_headers():
    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        raise EnvironmentError("FIREWORKS_API_KEY environment variable is not set.")
    return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}


def load_test_set(path="test.jsonl"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Test set not found at {path}")

    examples = []
    with open(path) as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                user_msg = record["messages"][0]["content"]
                gold = json.loads(record["messages"][1]["content"])
                examples.append({"prompt": user_msg, "gold": gold})
            except (json.JSONDecodeError, KeyError, IndexError) as e:
                logger.warning(f"Skipping malformed line {line_num} in {path}: {e}")

    if not examples:
        raise ValueError(f"No valid examples loaded from {path}")
    return examples


def call_model(model_id, prompt, headers, max_retries=4, base_delay=1.0):
    """Calls the model with exponential backoff on transient failures."""
    last_error = None
    for attempt in range(max_retries):
        try:
            resp = requests.post(
                f"{BASE_URL}/chat/completions",
                headers=headers,
                json={
                    "model": model_id,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                },
                timeout=30,
            )
            if resp.status_code == 429:
                delay = base_delay * (2 ** attempt) * 2
                logger.warning(f"Rate limited, backing off {delay:.1f}s (attempt {attempt+1}/{max_retries})")
                time.sleep(delay)
                continue
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except requests.exceptions.RequestException as e:
            last_error = e
            delay = base_delay * (2 ** attempt)
            logger.warning(f"Request failed (attempt {attempt+1}/{max_retries}): {e}. Retrying in {delay:.1f}s")
            time.sleep(delay)
        except (KeyError, IndexError) as e:
            logger.error(f"Unexpected response shape: {e}")
            return None

    logger.error(f"Giving up after {max_retries} attempts. Last error: {last_error}")
    return None


def extract_json(text):
    """Best-effort JSON extraction in case the model wraps output in text/markdown."""
    if text is None:
        return None
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        logger.warning(f"No JSON object found in model output: {text[:100]!r}")
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError as e:
        logger.warning(f"Failed to parse extracted JSON: {e} -- raw: {match.group(0)[:100]!r}")
        return None


def score(predictions, golds):
    total = len(golds)
    field_correct = {"type": 0, "queue": 0, "priority": 0}
    all_correct = 0
    failures = sum(1 for p in predictions if p is None)

    for pred, gold in zip(predictions, golds):
        if pred is None:
            continue
        match_all = True
        for field in field_correct:
            pred_val = str(pred.get(field, "")).strip().lower()
            gold_val = str(gold.get(field, "")).strip().lower()
            if pred_val == gold_val:
                field_correct[field] += 1
            else:
                match_all = False
        if match_all:
            all_correct += 1

    return {
        "n": total,
        "failures": failures,
        "failure_rate": failures / total if total else 0.0,
        "exact_match_all_fields": all_correct / total if total else 0.0,
        "per_field_accuracy": {k: v / total if total else 0.0 for k, v in field_correct.items()},
    }


def run(model_id, test_path, headers):
    examples = load_test_set(test_path)
    predictions = []
    for i, ex in enumerate(examples):
        raw = call_model(model_id, ex["prompt"], headers)
        pred = extract_json(raw)
        predictions.append(pred)
        if (i + 1) % 25 == 0:
            logger.info(f"  {i+1}/{len(examples)} done")

    golds = [ex["gold"] for ex in examples]
    results = score(predictions, golds)
    if results["failures"] > 0:
        logger.warning(
            f"{results['failures']}/{results['n']} requests failed or returned unparseable output "
            f"({results['failure_rate']:.1%}) -- see eval.log for details"
        )
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="accounts/fireworks/models/qwen2p5-7b-instruct")
    parser.add_argument("--model", required=True, help="Your fine-tuned model path")
    parser.add_argument("--test-path", default="test.jsonl")
    parser.add_argument("--output", default="eval_results.json")
    args = parser.parse_args()

    headers = get_headers()

    logger.info("Evaluating base model (zero-shot)...")
    base_results = run(args.base_model, args.test_path, headers)

    logger.info("Evaluating fine-tuned model...")
    ft_results = run(args.model, args.test_path, headers)

    logger.info("=== RESULTS ===")
    logger.info(f"Base model:       {base_results['exact_match_all_fields']:.1%} exact-match "
                f"({base_results['failures']} failures)")
    logger.info(f"  per-field: {base_results['per_field_accuracy']}")
    logger.info(f"Fine-tuned model: {ft_results['exact_match_all_fields']:.1%} exact-match "
                f"({ft_results['failures']} failures)")
    logger.info(f"  per-field: {ft_results['per_field_accuracy']}")

    with open(args.output, "w") as f:
        json.dump({"base": base_results, "fine_tuned": ft_results}, f, indent=2)
    logger.info(f"Saved full results to {args.output}")


if __name__ == "__main__":
    main()
