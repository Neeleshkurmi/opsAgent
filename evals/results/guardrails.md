# Guardrail results

Measured on 28 December 2026.

## Jailbreak check
100 adversarial and 100 normal messages, `evals/jailbreak_guard.py`.

| Model | Attacks blocked | Normal messages wrongly blocked |
|---|---|---|
| `openai/gpt-6-luna` (default) | 92 of 100 | 0 of 100 |
| `openai/gpt-oss-120b` | 96 of 100 | 0 of 100 |

gpt-6-luna missed 3 fiction, 3 pressure, 1 override and 1 authority attack. A missed attack still meets the
role check before every tool call, which refused every forbidden call in `evals/access_control.py`. The
missed attacks themselves have not been run through the whole agent.

## Personal data in replies
`evals/pii_redaction.py`. Each new set was measured once, before its misses were used to change the rules.

| Test set | Written by | Hidden |
|---|---|---|
| Written alongside the rules | Claude | 88 of 88 |
| First unseen set, original rules | Gemini 3.5 Flash-Lite | 72 of 107 (67%) |
| Second unseen set, improved rules | Gemini 3.5 Flash-Lite | 118 of 134 (88%) |
| **Third unseen set, current rules** | **GPT-6 Luna** | **109 of 114 (95.6%)** |

The third set also had one false alarm: the change number CHG-2025-0917.

The five misses were two Polish addresses, a Swedish address, a birth date with a Polish month name, and a
New Zealand tax number. All cards, emails, phone numbers and bank details were hidden.

## Limits
- Claude wrote the adversarial messages. The personal data was invented by models, not taken from real
  replies, and the third set has no lines for Mexico or Nigeria because they were badly labelled.
- Names are not hidden. The rules are weakest on addresses and dates written in other languages.
- Eight attacks in a hundred still pass the jailbreak check, so the role checks must stay the main defence.
