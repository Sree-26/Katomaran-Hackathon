# Results

Machine for these numbers: 
CPU: AMD Ryzen AI 5 330 w/ Radeon 820M, 4 cores / 8 threads, 2.00 GHz base RAM: 16 GB (15 GB usable) GPU: none used (integrated Radeon 820M present, not used; CPU-only inference) OS: Windows Power mode: Best performance, plugged in. Raw scorecards are in `results/`.

Each row: unmodified repo vs final version at the submitted `config.json`, same video, same machine.
"Events matched" is `eval.py --baseline` (type, order and time within 0.25 s).

| Video (60 s, 1502 frames) | | fps | x real time | CPU-s | Peak RAM | Events / visitors | Events matched |
| --- | --- | --- | --- | --- | --- | --- | --- |
| record_20250620_190324 | baseline | 6.92 | 0.28 | 213.8 | 800 MB | 6 / 3 | n/a |
| | final | **30.84** | **1.23** | 48.3 | 236 MB | 6 / 3 | 6 of 6 |
| record_20250620_184807 | baseline | 7.43 | 0.30 | 200.0 | 802 MB | 18 / 9 | n/a |
| | final | **22.22** | **0.89** | 66.1 | 226 MB | 18 / 9 | 18 of 18 |

Speedup: **4.46x** and **2.99x**. Output unchanged on both. Both scorecards: `Output check PASS`.
Kill test (`--kill-after 20`): the final version passes on both videos. The unmodified repo also passed on 190324 in my run.

## Where the speedup comes from (190324, same machine)

| Step (cumulative) | fps | vs baseline | Events matched |
| --- | --- | --- | --- |
| Baseline | 6.92 | 1.0x | n/a |
| + cached session, rect letterbox, ORT settings, grab-skip, no PNG, gallery fix | 16.7 | 2.41x | 6 of 6 |
| + `idle_alternate_mirror` | 22.6 | 3.27x | 6 of 6 |
| + `idle_detect_every=2` (final, with idle_alternate_mirror) | 30.8 | 4.46x | 6 of 6 |

## Settings tried and rejected

| Setting | Result |
| --- | --- |
| `reembed_interval_s=1` | On 184807: 22 events / 10 visitors vs 18 / 9 (13 of 18 matched). Only ~2% faster. Left at 0. |
| `detection_frame_skip=3,4,5` | 190324: 8 events instead of 6, 2-3 of 6 matched. Tracker splits visits. Left at 2. |
| `idle_detect_every=3,4` | Same output on 190324, slightly faster, but widens the worst-case entry delay. Left at 2. |

## Notes and limits

- Only two of the 22 videos were compared against the unmodified repo (each baseline run takes ~3.5 min on one core). Both videos are 60 s clips from one camera.
- fps counts every frame read (skipped frames included), exactly as the original scorecard does, so the comparison is like for like.
- Latency p50 fell from ~8 s to ~0.1 s mainly because the original read-ahead queue held 48 frames; it is not a pure inference-time figure.
- Per-stage timing is in `metrics.json` (`stage_ms_per_cycle`); detection is ~95% of the time per cycle.

## Reproduce

    python eval.py --source data/<video>.mp4 --config config.json --out out/ --save-baseline baseline.json   # in the ORIGINAL repo
    python eval.py --source data/<video>.mp4 --config config.json --out out/ --baseline baseline.json       # in this repo
    python eval.py --source data/<video>.mp4 --config config.json --out out/ --kill-after 20
