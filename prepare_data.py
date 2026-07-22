import pandas as pd
import json
import random

random.seed(7)

df = pd.read_csv('/mnt/user-data/uploads/dataset-tickets-multi-lang3-4k.csv')
en = df[df['language'] == 'en'].copy()

# Clean: drop rows missing subject or body
en = en.dropna(subset=['body'])
en['subject'] = en['subject'].fillna('(no subject)')

records = []
for _, row in en.iterrows():
    ticket_text = f"Subject: {row['subject']}\n\n{row['body']}".strip()
    label = {
        "type": row['type'],
        "queue": row['queue'],
        "priority": row['priority'],
    }
    records.append({"ticket_text": ticket_text, **label})

random.shuffle(records)
n = len(records)
train = records[:int(n*0.7)]
val = records[int(n*0.7):int(n*0.85)]
test = records[int(n*0.85):]

# Derive the valid value lists directly from the real data, so the prompt's
# constraint list can never drift out of sync with what the labels actually are.
VALID_TYPES = sorted(en['type'].dropna().unique().tolist())
VALID_QUEUES = sorted(en['queue'].dropna().unique().tolist())
VALID_PRIORITIES = sorted(en['priority'].dropna().unique().tolist())

def build_prompt(ticket_text):
    return f"""Ticket:
{ticket_text}

Classify this ticket. Respond with JSON using EXACTLY these values:
- "type" must be exactly one of: {VALID_TYPES}
- "queue" must be exactly one of: {VALID_QUEUES}
- "priority" must be exactly one of: {VALID_PRIORITIES}

Do not invent new category names. Pick the closest match from the lists above."""

def write_jsonl(recs, path):
    with open(path, 'w') as f:
        for r in recs:
            msg = {
                "messages": [
                    {"role": "user", "content": build_prompt(r['ticket_text'])},
                    {"role": "assistant", "content": json.dumps({"type": r["type"], "queue": r["queue"], "priority": r["priority"]})}
                ]
            }
            f.write(json.dumps(msg) + "\n")

write_jsonl(train, 'train.jsonl')
write_jsonl(val, 'val.jsonl')
write_jsonl(test, 'test.jsonl')

print(f"Total English rows: {n}")
print(f"train={len(train)} val={len(val)} test={len(test)}")
print(f"Types: {en['type'].value_counts().to_dict()}")
print(f"Queues: {en['queue'].nunique()} unique")
print(f"Priorities: {en['priority'].value_counts().to_dict()}")
