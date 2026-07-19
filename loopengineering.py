"""
Azure OpenAI-only Loop Engineering demo:
Multi-document procurement review with conflict detection, confidence scoring,
retry loop, and human-review routing.

Install:
    pip install openai

Run:
    export AZURE_OPENAI_ENDPOINT="https://<resource>.openai.azure.com/"
    export AZURE_OPENAI_API_KEY="<key>"
    export AZURE_OPENAI_API_VERSION="2024-08-01-preview"
    export AZURE_OPENAI_DEPLOYMENT="<deployment>"
    python aoai_loop_doc_review.py
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Tuple

from openai import AzureOpenAI

try:
    from azure.identity import DefaultAzureCredential, get_bearer_token_provider
except ImportError:
    DefaultAzureCredential = None
    get_bearer_token_provider = None


def load_dotenv_file(path: str = ".env") -> None:
    if not os.path.exists(path):
        return

    with open(path, "r", encoding="utf-8") as env_file:
        for raw_line in env_file:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            os.environ.setdefault(key, value)


def create_azure_openai_client() -> AzureOpenAI:
    endpoint = os.environ["AZURE_OPENAI_ENDPOINT"]
    api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-08-01-preview")
    auth_mode = os.getenv("AZURE_OPENAI_AUTH_MODE", "entra").strip().lower()

    if auth_mode != "api_key" and DefaultAzureCredential and get_bearer_token_provider:
        credential = DefaultAzureCredential(exclude_interactive_browser_credential=False)
        token_provider = get_bearer_token_provider(
            credential,
            "https://cognitiveservices.azure.com/.default",
        )
        return AzureOpenAI(
            azure_endpoint=endpoint,
            azure_ad_token_provider=token_provider,
            api_version=api_version,
        )

    api_key = os.getenv("AZURE_OPENAI_API_KEY")
    if api_key:
        return AzureOpenAI(
            azure_endpoint=endpoint,
            api_key=api_key,
            api_version=api_version,
        )

    raise RuntimeError(
        "No Azure OpenAI authentication method is available. "
        "Use Azure CLI/DefaultAzureCredential or set AZURE_OPENAI_API_KEY."
    )


# ---------------------------
# 1. Azure OpenAI client
# ---------------------------

load_dotenv_file()

client = create_azure_openai_client()

DEPLOYMENT = os.environ["AZURE_OPENAI_DEPLOYMENT"]


# ---------------------------
# 2. Demo document packet
# ---------------------------

DOCUMENTS = [
    {
        "doc_id": "supplier_master",
        "title": "Supplier Master Record - Contoso Pumps",
        "text": """
Vendor: Contoso Pumps Pvt Ltd.
Vendor ID: CP-7781.
Registered GSTIN: 29ABCDE1234F1Z5.
Approved payment terms: Net 30 from invoice receipt.
Approved bank account: HDFC Bank account ending 1122.
Supplier status: Active.
""",
    },
    {
        "doc_id": "signed_contract",
        "title": "Signed Procurement Contract - Contoso Pumps",
        "text": """
This agreement is between Fabrikam Manufacturing and Contoso Pumps Pvt Ltd.
Effective date: 2026-04-01.
Payment terms: Net 45 after accepted goods receipt and valid invoice.
Bank details for payment: HDFC Bank account ending 1122.
Contract value cap: INR 45,00,000.
""",
    },
    {
        "doc_id": "invoice_1045",
        "title": "Invoice INV-1045 - Contoso Pumps",
        "text": """
Invoice number: INV-1045.
Supplier: Contoso Pumps Pvt Ltd.
Invoice amount: INR 12,40,000.
Payment terms printed on invoice: Net 45.
Remittance account: HDFC Bank account ending 9911.
PO reference: PO-8842.
""",
    },
]

TARGET_FIELDS = [
    "vendor_name",
    "vendor_id",
    "payment_terms",
    "bank_account_last4",
    "invoice_amount",
    "po_reference",
]


# ---------------------------
# 3. Structured output schemas
# ---------------------------

EXTRACTION_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "ProcurementExtraction",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["facts", "overall_summary"],
            "properties": {
                "overall_summary": {"type": "string"},
                "facts": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": [
                            "field",
                            "value",
                            "normalized_value",
                            "confidence",
                            "evidence_doc_id",
                            "evidence_quote",
                            "reasoning",
                        ],
                        "properties": {
                            "field": {"type": "string"},
                            "value": {"type": ["string", "null"]},
                            "normalized_value": {"type": ["string", "null"]},
                            "confidence": {"type": "number"},
                            "evidence_doc_id": {"type": ["string", "null"]},
                            "evidence_quote": {"type": ["string", "null"]},
                            "reasoning": {"type": "string"},
                        },
                    },
                },
            },
        },
    },
}

EVALUATION_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "ExtractionEvaluation",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "verdict",
                "quality_score",
                "summary",
                "issues",
                "revision_instructions",
                "should_widen_retrieval",
            ],
            "properties": {
                "verdict": {"type": "string", "enum": ["PASS", "FAIL"]},
                "quality_score": {"type": "number"},
                "summary": {"type": "string"},
                "issues": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "revision_instructions": {"type": "string"},
                "should_widen_retrieval": {"type": "boolean"},
            },
        },
    },
}


# ---------------------------
# 4. State and trace contracts
# ---------------------------

@dataclass
class Attempt:
    iteration: int
    retrieved_evidence: Dict[str, List[Dict[str, str]]]
    extraction: Dict[str, Any] | None = None
    deterministic_validation: Dict[str, Any] | None = None
    evaluation: Dict[str, Any] | None = None
    route: str | None = None
    error: str | None = None


@dataclass
class ReviewState:
    run_id: str
    target_fields: List[str]
    min_field_confidence: float = 0.80
    auto_approve_threshold: float = 0.88
    max_iterations: int = 3
    attempts: List[Attempt] = field(default_factory=list)
    final_route: str | None = None
    final_packet: Dict[str, Any] | None = None


# ---------------------------
# 5. Local RAG: chunk + retrieve
# ---------------------------

def chunk_documents(docs: List[Dict[str, str]]) -> List[Dict[str, str]]:
    chunks = []
    for doc in docs:
        sentences = [s.strip() for s in re.split(r"\n|(?<=[.])\s+", doc["text"]) if s.strip()]
        for i, sentence in enumerate(sentences):
            chunks.append({
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "chunk_id": f"{doc['doc_id']}_{i}",
                "text": sentence,
            })
    return chunks


def score_chunk(field: str, chunk_text: str) -> int:
    field_terms = {
        "vendor_name": ["vendor", "supplier", "contoso"],
        "vendor_id": ["vendor id", "id"],
        "payment_terms": ["payment terms", "net"],
        "bank_account_last4": ["bank", "account", "ending", "remittance"],
        "invoice_amount": ["invoice amount", "amount", "inr"],
        "po_reference": ["po reference", "po"],
    }
    text = chunk_text.lower()
    return sum(1 for term in field_terms.get(field, [field]) if term in text)


def retrieve_evidence(chunks: List[Dict[str, str]], field: str, k: int) -> List[Dict[str, str]]:
    ranked = sorted(chunks, key=lambda c: score_chunk(field, c["text"]), reverse=True)
    return [c for c in ranked if score_chunk(field, c["text"]) > 0][:k]


# ---------------------------
# 6. Azure OpenAI calls
# ---------------------------

def aoai_json(messages: List[Dict[str, str]], schema: Dict[str, Any], temperature: float = 0.0) -> Dict[str, Any]:
    last_error = None
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=DEPLOYMENT,
                messages=messages,
                response_format=schema,
                temperature=temperature,
            )
            content = response.choices[0].message.content
            if not content:
                raise RuntimeError("Empty model response.")
            return json.loads(content)
        except Exception as e:
            last_error = e
            time.sleep(1 + attempt)
    raise RuntimeError(f"Azure OpenAI call failed after retries: {last_error!r}")


def generate_extraction(target_fields: List[str], evidence: Dict[str, List[Dict[str, str]]], feedback: str) -> Dict[str, Any]:
    prompt = {
        "target_fields": target_fields,
        "evidence_by_field": evidence,
        "prior_feedback": feedback,
        "instructions": [
            "Extract only from provided evidence.",
            "Use null if evidence is absent.",
            "Confidence must reflect evidence strength and consistency.",
            "Do not resolve conflicts by guessing.",
        ],
    }

    return aoai_json(
        messages=[
            {"role": "system", "content": "You extract procurement facts from evidence. Return only schema-compliant JSON."},
            {"role": "user", "content": json.dumps(prompt, indent=2)},
        ],
        schema=EXTRACTION_SCHEMA,
        temperature=0.0,
    )


def evaluate_extraction(extraction: Dict[str, Any], validation: Dict[str, Any], evidence: Dict[str, Any]) -> Dict[str, Any]:
    payload = {
        "extraction": extraction,
        "deterministic_validation": validation,
        "evidence": evidence,
        "rubric": [
            "Facts must be supported by quoted evidence.",
            "Conflicting values must be explicitly identified.",
            "Low-confidence or conflict-bearing fields should route to human review.",
            "Do not auto-approve if bank account or payment terms conflict.",
        ],
    }

    return aoai_json(
        messages=[
            {"role": "system", "content": "You are a strict procurement extraction evaluator."},
            {"role": "user", "content": json.dumps(payload, indent=2)},
        ],
        schema=EVALUATION_SCHEMA,
        temperature=0.0,
    )


# ---------------------------
# 7. Deterministic validation
# ---------------------------

def normalize(field: str, value: str | None) -> str | None:
    if value is None:
        return None
    v = value.strip().lower()
    if field == "bank_account_last4":
        m = re.search(r"(\d{4})", v)
        return m.group(1) if m else v
    if field == "payment_terms":
        m = re.search(r"net\s*(\d+)", v)
        return f"net {m.group(1)}" if m else v
    if field == "invoice_amount":
        return re.sub(r"\s+", " ", v.replace(",", ""))
    return v


def deterministic_validate(extraction: Dict[str, Any], min_conf: float) -> Dict[str, Any]:
    facts = extraction.get("facts", [])
    by_field: Dict[str, List[Dict[str, Any]]] = {}
    for fact in facts:
        field = fact.get("field")
        fact["deterministic_normalized"] = normalize(field, fact.get("value"))
        by_field.setdefault(field, []).append(fact)

    missing = [f for f in TARGET_FIELDS if not by_field.get(f)]
    low_conf = [
        {"field": f["field"], "value": f.get("value"), "confidence": f.get("confidence")}
        for f in facts
        if isinstance(f.get("confidence"), (int, float)) and f["confidence"] < min_conf
    ]

    conflicts = []
    for field, fs in by_field.items():
        values = sorted({x.get("deterministic_normalized") for x in fs if x.get("deterministic_normalized")})
        if len(values) > 1:
            conflicts.append({
                "field": field,
                "conflicting_values": values,
                "evidence": [
                    {
                        "doc_id": x.get("evidence_doc_id"),
                        "value": x.get("value"),
                        "quote": x.get("evidence_quote"),
                    }
                    for x in fs
                ],
            })

    unsupported = [
        {"field": f["field"], "value": f.get("value")}
        for f in facts
        if f.get("value") is not None and not f.get("evidence_quote")
    ]

    return {
        "missing_fields": missing,
        "low_confidence_facts": low_conf,
        "conflicts": conflicts,
        "unsupported_facts": unsupported,
        "has_blocking_conflict": any(c["field"] in ["bank_account_last4", "payment_terms"] for c in conflicts),
    }


def decide_route(validation: Dict[str, Any], evaluation: Dict[str, Any], state: ReviewState) -> str:
    if validation["has_blocking_conflict"]:
        return "HUMAN_REVIEW_CONFLICT"
    if validation["missing_fields"] or validation["unsupported_facts"]:
        return "HUMAN_REVIEW_INCOMPLETE"
    if validation["low_confidence_facts"]:
        return "HUMAN_REVIEW_LOW_CONFIDENCE"
    if evaluation["verdict"] == "PASS" and evaluation["quality_score"] >= state.auto_approve_threshold:
        return "AUTO_APPROVE"
    return "HUMAN_REVIEW_EVALUATOR_FAIL"


# ---------------------------
# 8. Orchestrator loop
# ---------------------------

def save_trace(state: ReviewState) -> None:
    os.makedirs("traces", exist_ok=True)
    with open(f"traces/{state.run_id}.json", "w", encoding="utf-8") as f:
        json.dump(asdict(state), f, indent=2, ensure_ascii=False)


def build_human_review_packet(state: ReviewState, attempt: Attempt) -> Dict[str, Any]:
    return {
        "run_id": state.run_id,
        "route": attempt.route,
        "review_reason": attempt.deterministic_validation,
        "extraction": attempt.extraction,
        "evaluator_summary": attempt.evaluation,
        "recommended_action": "Review conflicting or low-confidence fields before approval.",
    }


def run_review_loop() -> ReviewState:
    state = ReviewState(run_id=str(uuid.uuid4()), target_fields=TARGET_FIELDS)
    chunks = chunk_documents(DOCUMENTS)
    feedback = ""
    k = 2

    for i in range(1, state.max_iterations + 1):
        evidence = {field: retrieve_evidence(chunks, field, k=k) for field in TARGET_FIELDS}
        attempt = Attempt(iteration=i, retrieved_evidence=evidence)
        state.attempts.append(attempt)

        try:
            extraction = generate_extraction(TARGET_FIELDS, evidence, feedback)
            validation = deterministic_validate(extraction, state.min_field_confidence)
            evaluation = evaluate_extraction(extraction, validation, evidence)
            route = decide_route(validation, evaluation, state)

            attempt.extraction = extraction
            attempt.deterministic_validation = validation
            attempt.evaluation = evaluation
            attempt.route = route

            print(f"\nIteration {i}: route={route}, evaluator_score={evaluation['quality_score']}")
            print("Conflicts:", json.dumps(validation["conflicts"], indent=2))

            if route == "AUTO_APPROVE":
                state.final_route = route
                state.final_packet = extraction
                save_trace(state)
                return state

            feedback = evaluation["revision_instructions"]
            if evaluation.get("should_widen_retrieval"):
                k = min(k + 1, 5)

        except Exception as e:
            attempt.error = repr(e)
            feedback = f"Previous attempt failed with error: {e!r}. Retry carefully."
        finally:
            save_trace(state)

    state.final_route = "HUMAN_REVIEW_MAX_ITERATIONS"
    state.final_packet = build_human_review_packet(state, state.attempts[-1])
    save_trace(state)
    return state


# ---------------------------
# 9. Single-prompt baseline
# ---------------------------

def single_prompt_baseline() -> str:
    all_docs = "\n\n".join([f"{d['title']}:\n{d['text']}" for d in DOCUMENTS])
    response = client.chat.completions.create(
        model=DEPLOYMENT,
        messages=[
            {"role": "system", "content": "Extract procurement facts from the documents."},
            {"role": "user", "content": all_docs},
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content or ""


if __name__ == "__main__":
    print("\n--- SINGLE PROMPT BASELINE ---")
    print(single_prompt_baseline())

    print("\n--- LOOP ENGINEERED REVIEW ---")
    result = run_review_loop()

    print("\n--- FINAL ROUTE ---")
    print(result.final_route)

    print("\n--- FINAL PACKET ---")
    print(json.dumps(result.final_packet, indent=2, ensure_ascii=False))

    print(f"\nTrace written to traces/{result.run_id}.json")