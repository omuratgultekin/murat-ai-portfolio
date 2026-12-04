# HardRAG Research | Auditable Evidence Checks

**Research question:** Which unsupported answers slip through a rule that only checks whether the cited document was retrieved?

This experiment is a starting point for FC‑01, the research candidate on auditable agent memory. It uses simulated policy records and fixed candidate answers. It does not call a language model or require API keys.

## Comparison

| Rule | What it checks |
| --- | --- |
| Citation only | The cited document ID appears in the retrieval list. |
| Evidence gate | The citation was retrieved, the catalog version is approved and matches the cited revision, the region and structured fact match, and the quoted text appears in that version. |

The synthetic cases cover wrong regions, superseded and draft policies, conflicting values, missing quotes and unsupported wording. Each case has an expected decision. The audit output records the reason, retrieved IDs, source ID, both revisions and a SHA‑256 digest of the catalog record checked. This allows a reviewer to compare the record with a preserved catalog snapshot.

## Results

| Rule | Correct accepts | Incorrect accepts | Incorrect rejects |
| --- | ---: | ---: | ---: |
| Citation only | 4 | 8 | 0 |
| Evidence gate | 4 | 1 | 0 |

The remaining failure illustrates the boundary. The answer correctly states that UK returns are accepted within 30 days, then adds that return postage is free. The structured fact and quoted evidence pass the checks, but the added sentence has no support. A later experiment should split the final answer into individual claims and test each against its evidence.

These results come from 13 hand designed cases. They measure the behavior of the two rules on those cases and do not estimate performance on real RAG traffic. The audit output is a prototype format. Durable memory, persistence and independent replay are future work.

## Reproduce

Run [evaluate_evidence.py](evaluate_evidence.py) with Python 3.10 or newer. Use the JSONL option to inspect individual decisions.

```bash
python3 evaluate_evidence.py
python3 evaluate_evidence.py --jsonl
```

The [HardRAG API](https://github.com/omuratgultekin/hardrag-api) is a separate validation prototype. This experiment is standalone.
