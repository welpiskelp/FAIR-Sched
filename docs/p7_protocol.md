# P7 protocol: streaming pipeline (R11), results UI (R12) and E6

*Simulation, synthetic. Written 2026-12-06, after G2 approval and the P0–P6 freeze (tag `p0-p6-frozen`), before any E6 run. P7 makes **no research claim**: it checks that the pipeline and the UI reproduce the frozen results exactly, and reports their wall-clock cost.*

## 0. Rules

- **P0–P6 stay frozen.** P7 only adds modules (`src/streaming/`, `src/ui/`, `ui/`, `experiments/p7_stream.py`, `docker/`). `git diff p0-p6-frozen -- src/sim src/faults src/fairness src/envs src/baselines src/checker src/data` must stay empty, so every P0–P6 number is reproducible from the tag.
- **No test scenarios.** E6 runs on the 20 validation scenarios, and the UI only reads stored files. No `test_access_log.csv` entry is written.
- **No new metric.** The UI displays stored values. It never recomputes a metric.

## 1. Pipeline (R11)

```
 simulator + P6 wrapper ──► fairrail.line.v1 ──► fault stage ──► fairrail.observed.v1 ──► dispatcher view (R10) ──► policy
   (true state; events,                         (P6 Channel,                             (naive or estimator)          │
    position reports)                            same seed)                                                             │
        ▲                                                                                                                │
        └──────────────────────── commands go straight to the simulator; the true guard checks them ◄──────────────────┘
```

**The pieces:**
- **Line side:** `StreamSession` (`src/streaming/session.py`), which is P6's `FaultSession` with its channel replaced by a link. Every event message and position report becomes a record on the line topic.
- **Fault stage:** `python -m src.streaming.stage`, its own process. It applies the Stage 2 fault model on the stream with the same `Channel` class and the same channel seed as P6 (`src/streaming/stage.py`).
- **Dispatcher:** the R10 view (estimator, or naive) is fed only from the observed topic.
- **Commands are not streamed.** As in P6 they act on the simulator, and the true guard checks them. R11 asks for the observations to be streamed, and that is what changes the dispatcher's information.

**Broker:** a single Kafka node (KRaft, `apache/kafka:4.1.1`, `docker/kafka-compose.yml`), one partition per topic so that order is preserved. The client is `confluent-kafka` (librdkafka).

## 2. Record schema v1.0 (`src/streaming/schema.py`)

**Format:** every record is a JSON object carrying `schema = "fairrail.stream"`, `v = "1.0"`, a `type` and a `run` id.

**Versioning rule:** a reader accepts the same major version, ignoring unknown fields, and rejects any other major version. The topic names carry the major version (`.v1`).

**Record types:**
- `run_start` (scenario, policy, view mode, level, simulator seed, channel seed, fault factors);
- `msg` (kind, train, position, time, sequence number, arrival, resource left; the stage adds `gen` and `deliver_t`);
- `watermark` (`t`, `wm`);
- `run_end`, `run_stats` (the channel's counters);
- `ping` / `pong`, `stop`;
- `batch`.

**Batching:** each Kafka message is one `batch` carrying the records of one run gathered since the last flush. That means one message per direction per round trip.

**Clocks:** wall-clock fields end in `_ns`. They are the only fields that differ between runs with the same seed. Simulated times are integer seconds on the D5 clock.

**Bad records:** the stage skips and counts any record that fails validation, and is never stopped by one.

## 3. Synchronization and why the stream equals the in-process run

1. **A receive is a watermark.** When P6 calls `Channel.receive(now)`, the line side publishes a `watermark` at `now`. The stage answers with `Channel.receive(now)` on its own channel (every copy due by `now`, in delivery order), followed by the watermark. The dispatcher applies the messages before that watermark and nothing else.
2. **Same channel, same input.** The stage's channel has the same class, seed and input order as P6's, so it makes the same random draws. Each run has one partition and one writer, with an idempotent producer.
3. **Skipped round trips change nothing.** If nothing was sent since the last receive at the same `now`, nothing can be due, so the link returns nothing without a round trip. The in-process channel would also return nothing.

**Consequence:** for any fault level, the streamed run must give the same trace (byte for byte) and the same channel and session counters as P6's in-process session. At zero faults, that is also the oracle trace (P6 check 1).

## 4. E6 runs (`python -m experiments.p7_stream all 3`)

**Equivalence and replay:** 135 streamed runs on the validation scenarios.

| Runs | Policies | View | Levels | Scenarios |
|---|---|---|---|---|
| 80 | FCFS, R7 (τ = 20), RL v2 seed 0, age-aware RL seed 0 | estimator | none | all 20 |
| 35 | FCFS | estimator | the 7 non-zero levels | val-000 to val-004 |
| 10 | RL v2 seed 0 | estimator | lat120, loss10 | val-000 to val-004 |
| 10 | FCFS | naive | reord20, dup10 | val-000 to val-004 |

**Per run:**
1. **Equivalence:** trace SHA-256 against the in-process P6 session, and against the oracle run at zero faults for the three policies that have one. The channel and session counters must be equal.
2. **Stage replay:** the run's line records, read back from Kafka, are pushed through a fresh `StageCore`. The output must equal the stored observed records, wall-clock fields aside.
3. **Closed-loop replay:** the run is repeated with its stored observed stream in place of the broker (`ReplayLink`). Every line record it sends must equal the stored one, and the trace must be identical.

**Load test:**
1. **Concurrency:** 1, 2 and 4 streamed runs at once (FCFS, lat120) through one stage. Each trace must still equal its in-process run.
2. **Burst replay:** a stored run's line stream is re-published as fast as possible, in batches of 100 and of 1,000 records. Throughput is reported, and the output must equal the stored observed stream.

**Latency, wall clock and simulated time reported separately:**
- **Wall clock:**
  - round-trip time per watermark (p50, p95, max);
  - transport latency per delivered message: from the line side's send call to the dispatcher, minus the time the message is held in the stage for simulated delays (p50, p95, p99);
  - end-to-end wall latency;
  - seconds per run, streamed against in-process.
- **Simulated time:** delivery time minus event time (mean, p95, max). This includes the wait until the dispatcher's next decision time, so it is not zero even without faults.

**Pass:** every run equal to its in-process run (and to the oracle where one exists), counters equal, both replays identical, all load-test runs equal, and the burst output equal. Written to `results/p7/e6_checks.json` (`pass`). There is no statistical test: these are exact checks.

## 5. Results UI (R12; `ui/app.py`, data layer `src/ui/data.py`)

**Run:** `streamlit run ui/app.py`. The UI is read-only over stored files.

| View | Source files |
|---|---|
| Run browser | `results/p3/runs.csv`, `results/p5/test_runs.csv`, `results/p5b/test_runs.csv`, `results/p6/test_runs.csv`, `results/p7/e6_runs.csv` |
| Time–station diagram | stored traces (`results/runs/**.jsonl.gz` where present; `results/p7/sample_traces/` always) |
| Delay and fairness distributions | stored per-train tables (`results/runs/*/test_tables.csv.gz` where present), and per-run values from the run files |
| Fairness–efficiency Pareto plot | the stored summaries (`test_summary.csv`, `val_summary.csv`) with their CIs |
| Policy comparison | `results/p5/comparisons.csv`, `results/p5b/comparisons.csv`, `results/p6/comparisons.csv`, `results/p6/mitigation.csv` |
| Streaming health | `results/p7/e6_runs.csv`, `e6_load.csv`, `e6_checks.json` |

**Rules:**
- **No recomputed metrics.** Every number shown is a stored value. Plots draw stored values, and the time–station diagram draws stored events.
- **Context on every view:** the "simulation, synthetic" label, the sample size (n), the CIs where the file has them, and unfinished trains or runs where the file records them.
- **No live-operation controls:** no buttons, and nothing that writes, sends or runs anything. Filters only.

**Check (`tests/test_ui_p7.py`, Streamlit `AppTest`):**
- every table the UI shows equals the stored file's values exactly;
- every view shows the label;
- the app has no buttons and no text inputs.

## 6. Environment note

On the development machine (Windows 11, Docker Desktop), a Kafka request over IPv6 `localhost` took about 50 ms; over IPv4 it took about 0.7 ms (measured with a 60-message round trip, 4 repeats per address family). The broker therefore advertises `127.0.0.1:9092`, and every client sets `broker.address.family = v4`. This affects wall-clock speed only.

## 7. Not claimed

- **No research result:** P7 adds no research result, no new metric and no new comparison between policies.
- **Load test scope:** one machine and one broker. These are not production capacity figures.
- **Simulated operation only:** the pipeline carries simulated, synthetic messages. It is not connected to any real signalling or operations system.
