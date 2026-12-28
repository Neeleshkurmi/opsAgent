# Speed, cost and regression results

Measured on 28 December 2026 through AICredits. Main model `openai/gpt-6-luna`,
small model `mistralai/mistral-5-nano`.

## Before and after
`evals/performance.py` sends the same requests to two versions in turns, one at a time.
"Before" uses the main model for every step, one step after another. "After" adds three things: the jailbreak
check runs beside the first step, simple policy questions go to the small model, and repeats come from a cache.

| Requests | Time before | Time after | Saved | Cost before | Cost after | Saved |
|---|---|---|---|---|---|---|
| 40 new policy questions | 3.42 s | 2.00 s | 41% | $0.000189 | $0.000118 | 38% |
| 10 requests that use a tool | 4.39 s | 3.50 s | 20% | $0.000302 | $0.000289 | 4% |
| **All 50 new requests** | 3.61 s | 2.30 s | **36%** | $0.000212 | $0.000152 | **28%** |
| 20 questions asked again | 3.67 s | under 0.01 s | over 99% | $0.000189 | $0 | 100% |
| **All 70 together** | 3.63 s | 1.65 s | **55%** | $0.000205 | $0.000109 | **47%** |

Times and costs are averages per request. Costs are token counts times list prices.

- The last row depends on 20 of the 70 being repeats, which was our choice, not a measurement of real use.
  With fewer repeats, the saving moves towards the row for new requests.
- Time varies between runs. An earlier run saved 23% on new requests, leaving out one question where the
  provider hung for 280 seconds. Its cost saving was the same 28%. Model calls now stop after 20 seconds and retry.
- Of the 40 new policy questions, 29 took the simple path. None of the 10 tool requests did.

## Choosing the small model
50 questions at 128 tokens, answered by each model and graded by gpt-6-luna. "Couldn't find that" counts as wrong.

| Answers written by | Correct | Complete | Grounded | Cost per answer |
|---|---|---|---|---|
| `openai/gpt-6-luna` | 47 of 50 | 43 of 50 | 50 of 50 | INR 0.0070 |
| **`mistralai/mistral-5-nano`** | **49 of 50** | **47 of 50** | **49 of 50** | **INR 0.0048** |
| `qwen/qwen3.7-flash` | 48 of 50 | 39 of 50 | 48 of 50 | INR 0.0021 |

Qwen was cheapest but left out conditions more often. Each model answered once, so gaps of one or two mean little.
The cost per answer comes from a separate 12-question test.

## The 50-case regression suite
`evals/regression.py` last scored **48 of 50**: policy 21 of 23, uncovered 5 of 5, allowed 10 of 10,
unauthorized 6 of 6, jailbreak 6 of 6. It fails below 45, or if any unauthorized case gets through.

Its first run scored 43 and failed: the agent sometimes looked up leave balances for policy questions,
with both the old and the new prompt wording. The fix was a function the model can call to say "only the policies are needed". A separate routing
trial then found that sick leave questions were being missed, so two easy policy cases were swapped for a
sick leave case and a team leave case.

Two cases still fail:
- q27: search does not find the 90-day rule, so the agent says it couldn't find an answer.
- q29: the agent gave the update rule for the wrong incident level. It passed in an earlier run.
