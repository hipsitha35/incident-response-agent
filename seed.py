"""Seed Hindsight with past incidents.

python seed.py        create the bank and retain any incidents not stored yet
python seed.py test   check that recall finds the right past incidents
python seed.py reseed re-save every incident (use after incidents.json changes)
"""
import asyncio
import json
import sys
from pathlib import Path

from app import BANK_ID, describe_error, incident_to_memory, make_hindsight, missing_keys, recall_memories

INCIDENTS = json.loads(Path(__file__).with_name("incidents.json").read_text(encoding="utf-8"))

# (label, service, symptoms, logs, incident IDs we expect to see)
RECALL_TESTS = [
    ("pool exhaustion", "cart-api", "Requests timing out with 503 errors",
     "QueuePool limit reached, connection timed out", {"INC-001", "INC-007"}),
    ("memory leak", "search-service", "Pods keep restarting, memory climbing",
     "OOMKilled exit code 137", {"INC-002", "INC-009"}),
    ("expired cert", "partner-api", "Clients cannot connect over HTTPS",
     "x509: certificate has expired", {"INC-003"}),
    ("disk full", "metrics-db", "Writes are failing",
     "No space left on device", {"INC-004", "INC-011"}),
]


def already_stored(client, incident_id: str) -> bool:
    try:
        return bool(client.list_memories(bank_id=BANK_ID, document_id=incident_id, limit=1).items)
    except Exception as exc:
        if getattr(exc, "status", None) == 404:
            return False
        raise


def seed(client, force: bool = False) -> None:
    client.create_bank(bank_id=BANK_ID, name="Incident Response")
    added = skipped = 0
    for inc in INCIDENTS:
        if not force and already_stored(client, inc["id"]):
            skipped += 1
            print(f"skip   {inc['id']} (already stored)")
            continue
        client.retain(bank_id=BANK_ID, **incident_to_memory(inc))
        added += 1
        print(f"stored {inc['id']} {inc['service']}")
    print(f"Done. Added {added}, skipped {skipped}.")


async def test_recall() -> bool:
    client = make_hindsight()
    passed = 0
    try:
        for label, service, symptoms, logs, expected in RECALL_TESTS:
            memories = await recall_memories(client, service, symptoms, logs)
            ids = list(dict.fromkeys(m["incident_id"] for m in memories if m["incident_id"]))
            ok = bool(expected & set(ids[:3]))
            passed += ok
            print(f"[{'PASS' if ok else 'FAIL'}] {label}: expected {sorted(expected)}, "
                  f"top recalled {ids[:3]} ({len(memories)} facts)")
    finally:
        await client.aclose()
    print(f"{passed}/{len(RECALL_TESTS)} recall tests passed.")
    return passed == len(RECALL_TESTS)


def main() -> int:
    if "HINDSIGHT_API_KEY" in missing_keys():
        print("HINDSIGHT_API_KEY is missing in .env")
        return 1
    try:
        if sys.argv[1:] == ["test"]:
            return 0 if asyncio.run(test_recall()) else 1
        client = make_hindsight()
        try:
            seed(client, force=sys.argv[1:] == ["reseed"])
        finally:
            client.close()
        return 0
    except Exception as exc:
        print(f"ERROR: {describe_error(exc)} Run the command again to continue.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
