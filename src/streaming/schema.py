"""R11: versioned record schema for the streaming pipeline (P7).

Every record is one JSON object (UTF-8, keys sorted, no spaces) with

* ``schema``: always ``"fairrail.stream"``;
* ``v``: the schema version, ``"MAJOR.MINOR"``. A reader accepts any record
  with the same MAJOR (it ignores fields it does not know) and refuses any
  other MAJOR;
* ``type``: the record type (below);
* ``run``: the run id (string). Records of different runs may interleave on a
  topic; consumers keep only their own run's records.

Topics (one partition each, so order is preserved):

* ``LINE_TOPIC``: written by the line side (the simulator wrapper). Types
  ``run_start``, ``msg``, ``watermark``, ``run_end``, ``ping``, ``stop``;
* ``OBSERVED_TOPIC``: written by the fault stage. Types ``msg`` (delivered
  copies, in delivery order), ``watermark`` (passed through after the
  messages due by its time), ``run_stats``, ``pong``.

Record types and their fields (besides the four above):

``run_start``  ``scenario``, ``policy``, ``mode``, ``level``, ``sim_seed``,
               ``channel_seed``, ``factors`` (``latency_s``, ``loss``,
               ``reorder``, ``dup``)
``msg``        ``kind`` (enter/move/exit/report), ``train``, ``pos``, ``t``,
               ``seq``, ``arrival``, ``from_res``; wall clock ``line_ns``.
               On the observed topic also ``gen`` (channel send index),
               ``deliver_t`` (simulated time it was delivered),
               ``stage_rx_ns`` and ``stage_tx_ns``
``watermark``  ``t`` (simulated time: every line record up to now has been
               sent), ``wm`` (counter within the run), ``line_ns``; observed
               copy also ``stage_rx_ns``, ``stage_tx_ns``
``run_end``    (no fields)
``run_stats``  ``stats`` (the channel's counters and realized rates)
``ping`` / ``pong``  ``nonce``
``stop``       (no fields)

``batch``      ``records``: a list of records of one run, in order. **Each
               Kafka message carries one ``batch``** (micro-batching: one
               message per direction per round trip). Readers unpack it with
               ``unpack``; order inside and across batches is the stream
               order.

Wall-clock fields end in ``_ns`` (``time.time_ns()``). They are the only
fields that differ between two runs of the same seed; ``strip_wall`` drops
them for comparisons. Simulated times are integer seconds on the D5 clock.
"""

from __future__ import annotations

import json
import os

from src.faults.channel import ENTER, EXIT, MOVE, REPORT, FaultConfig, Message

SCHEMA = "fairrail.stream"
SCHEMA_VERSION = "1.0"
MAJOR = SCHEMA_VERSION.split(".")[0]

LINE_TOPIC = f"fairrail.line.v{MAJOR}"
OBSERVED_TOPIC = f"fairrail.observed.v{MAJOR}"
BOOTSTRAP = os.environ.get("FAIRRAIL_KAFKA", "127.0.0.1:9092")
# Client settings shared by every producer and consumer. IPv4 only: on the test
# machine (Windows, Docker Desktop) a request over IPv6 ``localhost`` took
# ~50 ms, over IPv4 ~0.7 ms (measured, P7; docs/p7_protocol.md).
CLIENT = {"broker.address.family": "v4"}
PRODUCER = {**CLIENT, "linger.ms": 0, "socket.nagle.disable": True, "enable.idempotence": True, "acks": "all"}
CONSUMER = {**CLIENT, "enable.auto.commit": False, "fetch.wait.max.ms": 1, "fetch.min.bytes": 1}

MSG_KINDS = (ENTER, MOVE, EXIT, REPORT)
_MSG_FIELDS = ("kind", "train", "pos", "t", "seq", "arrival", "from_res")
REQUIRED = {
    "run_start": ("scenario", "policy", "mode", "level", "sim_seed", "channel_seed", "factors"),
    "msg": _MSG_FIELDS,
    "watermark": ("t", "wm"),
    "run_end": (),
    "run_stats": ("stats",),
    "ping": ("nonce",),
    "pong": ("nonce",),
    "stop": (),
    "batch": ("records",),
}
INT_FIELDS = ("train", "pos", "t", "seq", "arrival", "from_res", "wm", "gen", "deliver_t", "sim_seed",
              "channel_seed")


class SchemaError(ValueError):
    pass


def record(rtype: str, run: str, **fields) -> dict:
    rec = {"schema": SCHEMA, "v": SCHEMA_VERSION, "type": rtype, "run": run, **fields}
    validate(rec)
    return rec


def validate(rec: dict) -> dict:
    if not isinstance(rec, dict) or rec.get("schema") != SCHEMA:
        raise SchemaError(f"not a {SCHEMA} record: {rec!r:.200}")
    v = str(rec.get("v", ""))
    if v.split(".")[0] != MAJOR:
        raise SchemaError(f"schema version {v!r} not readable by {SCHEMA_VERSION}")
    rtype = rec.get("type")
    if rtype not in REQUIRED:
        raise SchemaError(f"unknown record type {rtype!r}")
    if not isinstance(rec.get("run"), str):
        raise SchemaError("run id missing")
    missing = [f for f in REQUIRED[rtype] if f not in rec]
    if missing:
        raise SchemaError(f"{rtype} record lacks {missing}")
    for f in INT_FIELDS:
        if f in rec and (not isinstance(rec[f], int) or isinstance(rec[f], bool)):
            raise SchemaError(f"{rtype}.{f} must be an integer")
    if rtype == "msg" and rec["kind"] not in MSG_KINDS:
        raise SchemaError(f"unknown message kind {rec['kind']!r}")
    if rtype == "run_start":
        try:
            FaultConfig(**rec["factors"])
        except TypeError as e:
            raise SchemaError(f"bad fault factors: {e}") from None
    if rtype == "batch":
        if not isinstance(rec["records"], list):
            raise SchemaError("batch.records must be a list")
        for r in rec["records"]:
            if r.get("type") == "batch":
                raise SchemaError("nested batch")
            validate(r)
            if r["run"] != rec["run"]:
                raise SchemaError("batch mixes runs")
    return rec


def batch(run: str, records: list[dict]) -> dict:
    return record("batch", run, records=records)


def unpack(rec: dict) -> list[dict]:
    """The records a Kafka message carries (a batch, or a single record)."""
    return rec["records"] if rec["type"] == "batch" else [rec]


def encode(rec: dict) -> bytes:
    return json.dumps(rec, sort_keys=True, separators=(",", ":")).encode("utf-8")


def decode(raw: bytes) -> dict:
    try:
        rec = json.loads(raw)
    except (ValueError, UnicodeDecodeError) as e:
        raise SchemaError(f"undecodable record: {e}") from None
    return validate(rec)


def strip_wall(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if not k.endswith("_ns")}


def msg_fields(m: Message) -> dict:
    return {f: getattr(m, f) for f in _MSG_FIELDS}


def to_message(rec: dict, gen: int = 0) -> Message:
    return Message(rec["kind"], rec["train"], rec["pos"], rec["t"], rec["seq"], rec["arrival"],
                   rec["from_res"], rec.get("gen", gen))


def factors_of(cfg: FaultConfig) -> dict:
    return {"latency_s": cfg.latency_s, "loss": cfg.loss, "reorder": cfg.reorder, "dup": cfg.dup}
