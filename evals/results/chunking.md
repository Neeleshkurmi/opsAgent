# Chunk size comparison

**Chosen size: 128 tokens.** It ties for the best top-3 retrieval and gives the most complete answers.

## Retrieval

Measured with `evals/compare_chunks.py` on 50 fixed questions over the 10-document fictional handbook.
Embeddings: all-MiniLM-L6-v2. Overlap: 20 percent. Search: cosine similarity.

| Chunk size (tokens) | Chunks | Top-1 | Top-3 | Top-5 | Avg. tokens in top 3 | Found within 254 tokens | Found within 508 tokens |
|---|---|---|---|---|---|---|---|
| 64 | 106 | 86% | 98% | 98% | 148 | 98% | 98% |
| 128 | 45 | 78% | 98% | 100% | 283 | 92% | 100% |
| 254 | 22 | 80% | 94% | 94% | 579 | 80% | 92% |

The two right-hand columns give every size the same amount of text, because larger chunks otherwise
have an advantage.

## Why these sizes
The embedding model reads at most 256 tokens. Longer chunks would be partly invisible to search, so 254
is the largest fair size (the model adds two tokens of its own).

## What this shows
- 64 and 128 tie on top-3. 64 does it with about half the text and ranks the right chunk first more often.
- 254 is the weakest for the text it uses.
- One question is 2 points. The top-3 gap between 254 and the others is two questions, which is too
  small to be sure of.

## Answer quality
Measured with `evals/answer_quality.py`: the same 50 questions, plus 10 the handbook does not cover.
`openai/gpt-oss-120b` wrote and graded the answers.

| Chunk size (tokens) | Correct | Complete | Grounded | Declined uncovered questions |
|---|---|---|---|---|
| 64 | 94% | 60% | 94% | 100% |
| **128** | **94%** | **80%** | **92%** | **100%** |
| 254 | 92% | 64% | 92% | 100% |

"Complete" means the answer includes every limit or condition in the reference answer.

## Why 128 and not 64
Retrieval alone favoured 64, because it finds the key phrase using half the text. But a 64-token chunk
often cuts off the condition that follows the phrase. Between 64 and 128, 14 questions were complete only
at 128 and 4 only at 64, which is unlikely to be chance (sign test, p = 0.03). Against 254 the split was
11 to 3 (p = 0.06), so that lead is less certain. Correct and grounded differ by one question at most.

The cost is more text per question: about 283 tokens in the top 3, against 148 for size 64.

## Known failures at 128
- q08: names the department head but leaves out the line manager.
- q27: the key-rotation rule is not in the top 3, so the agent says it can't find it.
- q29: treats a broken major feature as SEV1 instead of SEV2. All three sizes get this wrong.

## Limits
- The handbook is small (about 3,300 words), so finding the right passage is easier than in a real company.
- The handbook, the questions and their labels were all written by Claude, before any size was tested.
- The model graded its own answers, once. At least one grade was wrong: q33 at size 64 was marked
  incorrect although it matched the reference.
- The size was chosen on the same 50 questions that are reported here, so expect slightly lower scores on
  new questions.
