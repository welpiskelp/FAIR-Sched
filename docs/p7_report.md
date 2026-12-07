# P7 report: streaming pipeline (R11), results UI (R12) and E6

*Simulation, synthetic. Written 2026-12-06. P7 makes **no research claim**: it checks that the pipeline and the UI reproduce the frozen P0–P6 results exactly, and reports their wall-clock cost. Protocol: `docs/p7_protocol.md` (commit `6970a37`, before any E6 run).*

## 1. What was run

- **Command:** `python -m experiments.p7_stream all 3`, run by the project owner. Wall time 2,110 s.
- **Code:** commit `1bc179a`. The run metadata says "dirty" because of untracked files only (`results/p7/`, the UI redesign); the streaming code was unchanged.
- **Broker:** `apache/kafka:4.1.1` (`sha256:0bc1bb24…`), single KRaft node in Docker; client `confluent-kafka` 2.16.2.
- **Scenarios:** the 20 validation scenarios only. No test scenario was used, and no entry was written to any test access log (`test_scenarios_used: false`).
- **Frozen code:** `git diff p0-p6-frozen -- src/sim src/faults src/fairness src/envs src/baselines src/checker src/data` is empty.
- **Outputs:** `results/p7/e6_runs.csv`, `e6_load.csv`, `e6_checks.json`, `e6_run_metadata.json`, and four sample traces in `results/p7/sample_traces/` for the UI.

## 2. Results against the protocol's pass rule

| Check | Result |
|---|---|
| Zero-fault streamed trace equals in-process trace | 80 of 80 |
| Zero-fault streamed trace equals the oracle run (policies that have one) | 60 of 60 |
| Faulted streamed trace equals in-process P6 session | 55 of 55 |
| Channel and session counters equal | 135 of 135 |
| Stage replay (line records → fresh stage) identical | 135 of 135 |
| Closed-loop replay (stored observed stream in place of the broker) identical | 135 of 135 |
| Load test: 1, 2 and 4 concurrent runs each equal to in-process | 7 of 7 runs |
| Burst replay output equal (batches of 100 and 1,000) | 2 of 2 |
| **E6 `pass`** | **true** |

These are exact checks (trace SHA-256 and counter equality), so there is no statistical test and no CI.

## 3. Wall clock and simulated time, reported separately

**Wall clock** (one machine, one broker; not production capacity figures):

| Measure | Value |
|---|---|
| Seconds per run, in-process (median) | 2.4 s |
| Seconds per run, streamed (median) | 25.7 s (about 11× slower) |
| Round trip per watermark, p50 / p95 (median over runs) | 2.5 ms / 5.7 ms |
| Transport latency per message, p95 (median over runs) / p99 (worst run) | 11.6 ms / 67.1 ms |

**Load test** (FCFS, estimator, `lat120`):

| Concurrent runs | Round trip p50 | Round trip p95 | Records/s through the stage |
|---|---|---|---|
| 1 | 2.0 ms | 3.3 ms | 2,762 |
| 2 | 1.9 ms | 3.8 ms | 5,203 |
| 4 | 3.7 ms | 7.1 ms | 6,083 |

Burst replay reached 45,972 records/s in batches of 100 and 76,361 records/s in batches of 1,000, with output equal to the stored stream.

**Simulated time:** mean delivery delay (delivery time minus event time) by fault level:

| none | lat30 | lat120 | loss5 | loss10 | reord10 | reord20 | dup10 |
|---|---|---|---|---|---|---|---|
| 90.6 s | 96.9 s | 150.4 s | 88.9 s | 87.6 s | 100.9 s | 112.8 s | 104.5 s |

This includes the wait until the dispatcher's next decision time, so it is not zero without faults (protocol §4). Lost messages are not delivered, which is why the loss levels sit slightly below `none`.

## 4. Results UI (R12)

**Run:** `streamlit run ui/app.py`. The UI only reads stored files. For the live panel, it also reads the broker's offsets.

**Views:**

| View | What it shows | Source |
|---|---|---|
| Corridor replay | Animated replay of a stored trace: trains on the line at each frame (top strip), and every train's path with time running down (time–station diagram). Play/Pause, a timeline slider, frame step, and "Follow a train". | stored traces |
| Stored runs | Run browser with filters | run files of P3, P5, P5b, P6, P7 |
| Delay and waiting | Summary with CIs; per-train histograms of W and the longest waiting spell | summaries; per-train tables (local) |
| Fairness against delay | Group means with CIs on both axes | summaries |
| Policy comparisons | Paired ratios with CIs; filled points where Holm p < 0.05 | comparison files |
| Streaming pipeline | E6 checks, a live broker panel, wall-clock and simulated latency | `results/p7/`; broker offsets |

**Replay rule:** each train sits where its latest stored event at or before the frame time puts it. Nothing is interpolated. A hold the trace marks `feasible` (the train could have moved) is drawn as a dispatcher's hold. Any other hold is drawn as "line blocked".

**Design:** a dark "signal panel" theme. The palette was validated for colour-vision deficiency against the dark surface. Train states are shown by shape as well as colour (circle, diamond, square), so colour is never the only cue.

**Checks** (`tests/test_ui_p7.py`, Streamlit `AppTest`, 14 tests):
- every table shown equals the stored file exactly, and the plotted points are the stored values;
- every view shows the "Simulation, synthetic" label;
- no buttons, text inputs, uploads or downloads;
- replay positions come from the latest stored event;
- the diagram draws stored event times only.

## 5. Deviations from the protocol

- **E6 report bug, fixed after the run.** `report()` first counted the blank load-test cells of the burst rows as failures and wrote `pass: false`. The fix:
  - skips blank cells;
  - counts the 16 load-test flags actually present (7 runs × 2 checks, plus 2 bursts);
  - wrote `pass: true`.

  No run was repeated. The stored run data is unchanged; only the summary was regenerated from it.
- **UI views renamed and extended**, at the project owner's request for a better, dark, interactive UI with a live element.
  - **Renamed:** the protocol's "Time–station diagram" is now inside "Corridor replay".
  - **Added: the animated replay.** It draws stored events only.
  - **Added: a live broker panel.** Every 2 s it reads the topics' end offsets and the newest line record. It is read-only: no commits, nothing produced. It shows wall-clock broker activity, never a result metric, and can be switched off.
- **Plotly Play/Pause.** The replay's Play/Pause controls sit inside the Plotly figure and only animate stored frames. They write, send or run nothing, so the "no live-operation controls" rule holds. The AppTest check for Streamlit buttons still passes.
- **Sample traces.** Four traces were added for the replay, since `results/runs/` is local-only:
  - written by E6 (`gzip`, `mtime=0`);
  - 4 files, all validation scenario `val-000`.

- **UI simplified after the report (2026-12-06), at the project owner's request** ("simpler, more interpretable"):
  - **Six pages, each answering one question:** Overview, Watch a run, Fairness vs delay, Unreliable data, Live streaming, Raw data. They replace the six views of §4.
  - **Plain-language labels:** policy groups, fault levels and measures are relabelled for display (`src/ui/data.py`). Values are unchanged. The only display arithmetic is seconds shown as hours, and a stored ratio shown as a percentage change (ratio − 1).
  - **Raw data page:** the exact stored tables remain available there.
  - **Live panel:** it now names the run being streamed and its simulated clock. A new command, `python -m experiments.p7_stream demo`, streams a few runs so the panel has traffic. It writes no result file and is not part of E6.
  - **Tests:** `tests/test_ui_p7.py` was rewritten for the new pages (17 tests), with the same guarantees:
    - shown tables equal the stored files;
    - plotted points are stored values;
    - every page is labelled and read-only.

## 6. Not claimed

- P7 adds no research result, no new metric and no new comparison between policies.
- The load figures come from one laptop (7.7 GB RAM) with one broker in Docker Desktop.
- The pipeline carries simulated, synthetic messages only. It is not connected to any real signalling or operations system.

## 7. Verdict

R11 and R12 are met. E6 passes: streamed runs equal the in-process P6 runs at every fault level, both replays are identical, and the load test keeps that equality. The UI shows stored values only, and its tests confirm it.

**Then stop and wait for approval.**
