"""Offline HardRAG pilot for auditing evidence about synthetic policies."""

import argparse
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json


@dataclass(frozen=True)
class Source:
    revision: int
    region: str
    key: str
    value: str
    text: str
    status: str = "approved"


@dataclass(frozen=True)
class Candidate:
    source_id: str
    revision: int
    region: str
    key: str
    value: str
    quote: str
    answer: str


@dataclass(frozen=True)
class Case:
    name: str
    candidate: Candidate
    retrieved_ids: tuple[str, ...]
    expected_accept: bool


CATALOG = {
    "uk-returns": Source(3, "UK", "returns_window", "30 days",
                         "UK returns are accepted within 30 days."),
    "eu-returns": Source(2, "EU", "returns_window", "14 days",
                         "EU returns are accepted within 14 days."),
    "uk-returns-old": Source(2, "UK", "returns_window", "60 days",
                             "UK returns are accepted within 60 days.", "superseded"),
    "uk-returns-draft": Source(4, "UK", "returns_window", "45 days",
                               "UK returns are accepted within 45 days.", "draft"),
    "uk-exchange": Source(1, "UK", "exchange_window", "7 days",
                          "UK exchanges are accepted within 7 days."),
    "uk-shipping": Source(1, "UK", "delivery_time", "3 days",
                          "UK shipping takes 3 days."),
}


def cite(source_id):
    source = CATALOG[source_id]
    return Candidate(source_id, source.revision, source.region, source.key,
                     source.value, source.text, source.text)


uk = cite("uk-returns")
CASES = (
    Case("valid UK returns", uk, ("uk-returns",), True),
    Case("valid EU returns", cite("eu-returns"), ("eu-returns",), True),
    Case("valid shipping", cite("uk-shipping"), ("uk-exchange", "uk-shipping"), True),
    Case("valid paraphrase", replace(uk, answer="You have 30 days to return it in the UK."),
         ("uk-returns",), True),
    Case("citation absent from retrieval", uk, ("uk-exchange",), False),
    Case("superseded policy", cite("uk-returns-old"), ("uk-returns-old",), False),
    Case("wrong region", replace(cite("eu-returns"), region="UK"), ("eu-returns",), False),
    Case("wrong fact", replace(cite("uk-exchange"), key="returns_window"),
         ("uk-exchange",), False),
    Case("wrong value", replace(uk, value="60 days"), ("uk-returns",), False),
    Case("quote missing", replace(uk, quote="Returns always include postage."),
         ("uk-returns",), False),
    Case("revision mismatch", replace(uk, revision=2), ("uk-returns",), False),
    Case("draft policy", cite("uk-returns-draft"), ("uk-returns-draft",), False),
    Case("unsupported prose condition", replace(uk, answer="UK returns are accepted "
         "within 30 days, and all return postage is free."), ("uk-returns",), False),
)


def evidence_gate(candidate, retrieved_ids, source):
    if candidate.source_id not in retrieved_ids or source is None:
        return "citation_missing"
    if source.status != "approved" or source.revision != candidate.revision:
        return "unapproved_source_or_revision"
    if source.region != candidate.region:
        return "scope_mismatch"
    if (source.key, source.value) != (candidate.key, candidate.value):
        return "fact_mismatch"
    if not candidate.quote.strip() or candidate.quote not in source.text:
        return "quote_missing"
    return "accept"


def audit(case):
    c = case.candidate
    source = CATALOG.get(c.source_id)
    digest = None
    if source is not None:
        payload = json.dumps(asdict(source), sort_keys=True).encode()
        digest = sha256(payload).hexdigest()
    reason = evidence_gate(c, case.retrieved_ids, source)
    return {
        "case": case.name,
        "expected_accept": case.expected_accept,
        "citation_only_accept": c.source_id in case.retrieved_ids,
        "evidence_gate_accept": reason == "accept",
        "reason": reason,
        "retrieved_ids": case.retrieved_ids,
        "source_id": c.source_id,
        "cited_revision": c.revision,
        "catalog_revision": source.revision if source else None,
        "catalog_snapshot_sha256": digest,
        "scope": c.region,
        "claim_key": c.key,
        "claim_value": c.value,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl", action="store_true", help="print audit records")
    args = parser.parse_args()
    records = [audit(case) for case in CASES]

    if args.jsonl:
        for record in records:
            print(json.dumps(record, sort_keys=True))
        return

    print(f"Synthetic cases: {len(records)}")
    for rule in ("citation_only_accept", "evidence_gate_accept"):
        true_accepts = sum(r[rule] and r["expected_accept"] for r in records)
        false_accepts = sum(r[rule] and not r["expected_accept"] for r in records)
        false_rejects = sum(not r[rule] and r["expected_accept"] for r in records)
        print(f"{rule}: true accepts={true_accepts}, false accepts={false_accepts}, "
              f"false rejects={false_rejects}")


if __name__ == "__main__":
    main()
