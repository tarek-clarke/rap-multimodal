# RAP Multimodal

Benchmark for recovering binary sports events when video, tracking or
commentary evidence becomes unreliable. A follow-up to
[Resilient RAP](https://github.com/tarek-clarke/resilient-rap-framework).
No league data, model weights, credentials or ingestion code included.
The core replay uses Python 3.11+ standard library. Run from the repository root.

## VIP-HTD: recovering missing NHL broadcast frames

On seven test clips, linear interpolation improved player detection F1 by
3.91 percentage points over repeating the previous frame. It remained
0.90 points below clean frames. Interpolation requires the next frame;
hold-last works immediately. This comparison covers isolated periodic
loss, not consecutive outages.

| VIP-HTD split | Clips | Target frames | Clean F1 | Hold-last F1 | Linear F1 |
|---|---:|---:|---:|---:|---:|
| Test | 7 | 5,100 | 80.31% | 75.50% | 79.41% |
| Validation | 1 | 596 | 81.61% | 72.85% | 81.69% |
| Train | 14 | 9,070 | 83.80% | 79.98% | 80.88% |
| All (descriptive) | 22 | 14,766 | 82.51% | 78.13% | 80.41% |

TalTech A100 array 1188655 targeted every fifth interior frame (20%
periodic loss) in [VIP-HTD](https://github.com/harshap-ai/VIP-HTD/tree/2b3c35a0078d8e56e80b498acdf9b822a235cef4).
Each target was scored clean, replaced by its predecessor, and reconstructed
by averaging its two neighbours. The frozen HockeyAI detector used image
size 640 and confidence 0.25. Player and goalie predictions were pooled
as one class against active MOT boxes, with greedy IoU matching at 0.50.
F1 pools detection counts within each split. This measures detection,
not identity tracking or puck recovery. VIP-HTD derives from McGill, so
these clips are not independent of the McGill study below.

All 44,298 measurements are paired, with no missing or duplicate conditions.
Run `python3 vip_summary.py` from the repository root to verify the table
from [task 0](results/vip-1188656.jsonl) and [task 1](results/vip-1188655.jsonl).
The [TalTech batch script](vip_full.slurm) expects the extracted dataset
in `vip-htd/`, local `hockey.pt`, and the pilot Python environment.
No broadcast frames are included.

## External hockey pilot: puck detection

At 50% tile loss, Telea raised puck F1 from 0.0220 to 0.2483 on
NeuroSoph but lowered it from 0.0561 to 0.0341 on Hockey Vision.
Clean detection was weak, particularly on Hockey Vision (3 true positives,
20 false positives, 31 misses). These samples do not establish that
masking improves detection or that one repair works across broadcasts.

| Test sample | Clean | Loss | Masked | Telea | Navier–Stokes |
|---|---:|---:|---:|---:|---:|
| NeuroSoph | 0.3729 | 20% | 0.1731 | 0.3291 | 0.3077 |
| NeuroSoph | — | 50% | 0.0220 | 0.2483 | 0.2378 |
| NeuroSoph | — | 80% | 0.0000 | 0.0730 | 0.0484 |
| Hockey Vision | 0.1053 | 20% | 0.1935 | 0.0556 | 0.0556 |
| Hockey Vision | — | 50% | 0.0561 | 0.0341 | 0.0526 |
| Hockey Vision | — | 80% | 0.0192 | 0.0485 | 0.0448 |

Manual label mapping, frozen HockeyAI detector, 50 test images per export.
Clean scored once per image (30 and 34 annotated pucks respectively).
Other cells pool TP/FP/FN for puck (checkpoint ID 5) across three paired
32-pixel tile masks per image at each rate. Confidence 0.25, IoU ≥ 0.50.
Exact file hashes exclude byte-identical HockeyAI frames, not near-duplicates
or unknown checkpoint training overlap. These are image samples, not 100 independent games.

- [NeuroSoph NHL Puck Detection v4](https://universe.roboflow.com/neurosoph-x8ul5/nhl-puck-detection/dataset/4):
  [measurements](results/neurosoph-x8ul5-1188649.jsonl). The first job
  finished this dataset before failing on the next dataset's label lookup.
- [Hockey Vision v2](https://universe.roboflow.com/hockey-vision/hockey-player-detection-7ibtt/dataset/2):
  [measurements](results/hockey-vision-1188650.jsonl), successful retry.
- Recompute with `python3 external_summary.py results/*11886*.jsonl`.
  GPU joules bracket prediction and CPU transfer, excluding repair.
  No images or source annotations are distributed.

### RAP rule-based replay (separate experiment)

Both the checkpoint and Hockey Vision use goalie. The original adapter
introduced goaltender. [TalTech replay](external_regex.slurm) uses the
Resilient RAP RegexReconciler (59f3120) with explicit goalie/goaltender
and player subtype rules. This tests configured alias recovery, not learned
synonyms or the full adaptive router. Player subtype aggregation loses detail.
Job 1188651 reuses the baseline image hashes and seeds; no replay scores
are included above. Run with `sbatch external_regex.slurm` from the project
root with the pilot env, ydeps, hockey.pt, hockey.zip, neurosoph-x8ul5.zip
and hockey-vision.zip staged privately.

## HockeyAI: full spatial corruption experiment

At 50% tile loss, Telea recovered player F1 to 0.8139 versus 0.8923
on clean frames. Puck F1 reached only 0.1989 versus 0.4578 clean.
The overall score therefore hides a larger relative loss for the puck.
This is an in-dataset robustness test, not a held-out benchmark:
the pretrained detector's training overlap is unknown.

| Loss | Method | Micro-F1 | Micro-F1 range across seeds | Player F1 | Puck F1 | Mean PSNR (dB) |
|---|---|---:|---:|---:|---:|---:|
| 0% | Clean | 0.8903 | — | 0.8923 | 0.4578 | — |
| 20% | Masked | 0.4051 | 0.4028–0.4070 | 0.4266 | 0.0323 | 11.06 |
| 20% | Telea | 0.8751 | 0.8739–0.8759 | 0.8804 | 0.3655 | 28.47 |
| 20% | Navier–Stokes | 0.8760 | 0.8755–0.8765 | 0.8810 | 0.3669 | 28.41 |
| 50% | Masked | 0.0013 | 0.0010–0.0015 | 0.0002 | 0.0000 | 7.08 |
| 50% | Telea | 0.8108 | 0.8098–0.8114 | 0.8139 | 0.1989 | 23.05 |
| 50% | Navier–Stokes | 0.8085 | 0.8074–0.8092 | 0.8104 | 0.1885 | 23.00 |
| 80% | Masked | 0.0000 | 0.0000–0.0000 | 0.0000 | 0.0000 | 5.04 |
| 80% | Telea | 0.1006 | 0.0973–0.1025 | 0.1005 | 0.0224 | 18.71 |
| 80% | Navier–Stokes | 0.1232 | 0.1225–0.1246 | 0.1194 | 0.0205 | 18.77 |

TalTech A100 array 1185718 covered 2,101 frames and 24,262 annotations.
Each frame contributed one clean evaluation and 27 corrupted evaluations
(three seeds × three loss rates × three methods). Masks were paired across
methods and nested across rates. F1 pools detection counts; seed ranges
are descriptive, not confidence intervals. The pilot below overlaps this
dataset and is not an independent replication.

[58,828 records](results/hockeyai/full.jsonl) · [Pooled and per-seed metrics](results/hockeyai/summary.json)
· [Code](hockey_smoke.py) (full mode: HOCKEY_FULL=1, Slurm indices 0–11).

## McGill NHL tracking: E2 and E5 feasibility

The [McGill Hockey Player Tracking Dataset](https://github.com/grant81/hockeyTrackingDataset)
provides 22 training clips and three test clips in MOT-style box annotations.
We ran E2 hold-last and constant-velocity recovery on all test clips at 20%,
50% and 80% loss, using random missing frames and 15-frame burst blocks.
The maximum history/gap is 30 frames. Frame IDs are known; this is not
image-based re-identification.

E5 is a preliminary decision-tree router between hold-last and constant
velocity. Features are gap, available history interval, absolute velocity
components and speed. Training minimizes squared position error on the
training clips. Results below pool six deterministic masks per condition
over the three test clips. Position RMSE is in pixels; coverage is the
fraction of masked boxes with a causal prediction.

| Mask | Loss | Coverage | Hold RMSE | Velocity RMSE | E5 RMSE | Oracle RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Random | 20% | 99.6% | 7.27 | **1.93** | 1.93 | 1.71 |
| Random | 50% | 99.4% | 12.81 | **3.38** | 3.38 | 3.04 |
| Random | 80% | 98.4% | 32.04 | **12.46** | 12.51 | 10.96 |
| 15-frame bursts | 20% | 91.5% | 63.44 | **26.59** | 27.26 | 22.67 |
| 15-frame bursts | 50% | 71.6% | 74.14 | **31.24** | 32.34 | 27.14 |
| 15-frame bursts | 80% | 33.3% | 80.05 | **36.19** | 37.36 | 30.97 |

The first E5 tree did not beat the velocity baseline; at burst loss it was
slightly worse. The oracle column selects the lower-error method after
observing the hidden ground truth and is an unattainable upper bound. This
is a useful negative feasibility result, not evidence of a successful
adaptive router. Coverage falls sharply for long bursts, so abstention and
coverage-risk trade-offs merit evaluation. The router was trained on only
22 clips and tested on three; results are preliminary and lack game-level
confidence intervals. Duplicate player IDs in some training annotations
were excluded as ambiguous; test annotations were left unchanged.

[E2 raw outputs and manifests](results/mcgill/e2/) · [E5 predictions and metrics](results/mcgill/e5.json)
· [E5 training script](mcgill_route.py) · [summary validator](mcgill_summary.py)

## HockeyAI: spatial corruption pilot

On 64 sampled SHL frames (734 annotated objects), Telea inpainting
restored much of the detector's micro-F1 at 20% and 50% tile loss,
but little at 80%. This measures **in-dataset robustness**: the
[YOLOv8 checkpoint](https://huggingface.co/SimulaMet-HOST/HockeyAI)
was trained on [HockeyAI](https://huggingface.co/datasets/SimulaMet-HOST/HockeyAI)
and the original training split is unknown.

| Target loss | Unrepaired micro-F1 | Telea micro-F1 | Player F1 after repair | Puck F1 after repair |
|---|---:|---:|---:|---:|
| Clean | 0.8792 | — | 0.8675 | 0.5773 |
| 20% | 0.3406 | 0.8499 | 0.8350 | 0.4516 |
| 50% | 0.0000 | 0.7951 | 0.7897 | 0.3158 |
| 80% | 0.0000 | 0.0650 | 0.0646 | 0.0000 |

[Pilot code](hockey_smoke.py) · [448 frame-level records](results/hockeyai/pilot.jsonl)
from TalTech A100 job 1185695. Each frame used one nested random mask
over 32 × 32 tiles. Detection used image size 640, confidence 0.25 and
class-matched IoU ≥ 0.50. Counts are [TP, FP, FN] by checkpoint class ID.

## TalTech A100 pilot: college hockey

Download the [pilot results](results/bsu/): [reconstruction sweep](results/bsu/recovery.jsonl),
[detector summary](results/bsu/detector.json), [per-frame labels and timing](results/bsu/vision.jsonl)
and [Cohere batch usage](results/bsu/cohere.json). Frame IDs are zero-based
indices at 5 Hz. Raw media and embedding vectors are excluded.

**At 8 of 19 loss rates, the best pixel reconstruction did not best preserve
the detector's person count.** This is a consistency check on one highlight,
not a measure of player or event accuracy.

Source: [BSU Men's Hockey, Northern Michigan End Match In OT](https://commons.wikimedia.org/wiki/File:BSU_Men%27s_Hockey,_Northern_Michigan_End_Match_In_OT.webm)
([English captions](https://commons.wikimedia.org/wiki/TimedText:BSU_Men%27s_Hockey,_Northern_Michigan_End_Match_In_OT.webm.en.srt)).
The 66-second clip yielded 331 RGB samples at 5 Hz, resized to 640 × 360.
The captions supply timing, not ground-truth player or game-event labels.

### Matched-mask detector comparison

TalTech A100 job `1185688` ran four methods on identical missing frames
at each loss rate. [All 76 measurements](results/bsu/matched-1185688.jsonl)
include frame IDs, original and reconstructed person counts, PSNR, timing
and device energy. [Evaluation script](bsu_matched.py).

| Method | Mean PSNR (dB) ↑ | Mean count MAE ↓ | Mean GPU J per rate |
|---|---:|---:|---:|
| Repeat previous | 16.10 | 0.3504 | 461.21 |
| Equal-weight average | 18.40 | 0.2327 | 464.38 |
| Linear interpolation | 18.66 | 0.2333 | 466.85 |
| Adaptive heuristic | 17.18 | 0.2857 | 459.57 |

Linear interpolation led PSNR outright at 18 rates and tied averaging at
5%. Averaging alone minimized count error at 30–40% and 80–95% loss in
five-point steps. The adaptive rule alone minimized it at 75%. At the
other 11 rates linear interpolation won or tied on both metrics. The mean
MAE gap between averaging and linear interpolation was only 0.00064.

Each rate has equal weight. Averaging uses the two nearest surviving
neighbors equally; linear interpolation weights them by temporal distance.
MAE compares SSDLite320 MobileNetV3 person counts (confidence ≥ 0.5)
against its own predictions on the original frames, not human labels.
The GPU counter spans recovery and detector inference with count transfer,
not recovery alone. Timings separate those steps. The nested masks share
frames, so the 19 rates are not independent trials.

### Original three-method missing-frame sweep

TalTech job `1185666` used one seeded shuffle (42) of the 329 interior
samples. Each loss rate from 5% to 95% in five-point steps masked a longer
prefix of that same shuffle. The endpoints stayed visible. Scores below
are PSNR in dB over masked pixels only (higher is better).

| Loss | Repeat previous | Linear | Adaptive heuristic |
|---:|---:|---:|---:|
| 5% | 17.34 | 20.50 | 17.85 |
| 25% | 17.22 | 19.86 | 18.25 |
| 50% | 16.36 | 19.34 | 17.78 |
| 75% | 14.99 | 17.76 | 17.06 |
| 95% | 12.29 | 13.24 | 11.88 |

Only repeating the previous frame is causal. Linear interpolation uses the
nearest surviving samples on both sides. The adaptive rule switches to the
closer sample when their mean absolute RGB difference exceeds 0.12 on a
0–1 scale. It is not a trained router. The GPU energy counter increased by
641.78 J (0.178 Wh) during this sweep. This is device energy, not a
whole-system or carbon measurement.

A separate test (job `1185665`) masked every fifth interior sample, 65 in
total. Averaging adjacent frames improved PSNR from 19.05 to 20.67 dB
versus repeating the previous frame, but person-count MAE rose from
0.169 to 0.215. The reference was SSDLite320 MobileNetV3 on the original
frames (35 person detections at confidence ≥ 0.5), not human annotations.

### Vision and embedding checks

Cohere Embed v5 Pro and Fast each returned 13 embeddings for the same
original frames sampled five seconds apart. The API reported 2,886 and
2,912 image tokens respectively. These calls sent JPEG frames to Cohere;
the reconstruction sweep ran locally on TalTech.

On those same 13 original frames, Slurm array `1185671` asked each vision
model to classify the broadcast view. Median generation time excludes
model loading, image preprocessing and text decoding.

| Model | Gameplay | Close-up | Graphic | Other | Median generation |
|---|---:|---:|---:|---:|---:|
| Qwen3-VL-4B-Instruct | 5 | 0 | 4 | 4 | 99 ms |
| Gemma 4 E2B IT | 5 | 3 | 5 | 0 | 204 ms |

The models agreed on 9 of 13 frames. Without independent labels, this
measures agreement, not accuracy. Neither vision model nor the embeddings
were used to reconstruct the missing frames.

## Four independent recovery experiments (LUMI)

Run from this checkout with authorized local files only. No downloads or cloud
calls by these commands. Use Python 3.11+, scikit-learn and NumPy on CPU
(`RAP_PYTHON`); add opencv-python-headless for E4. E3 needs the LUMI-G
container below plus Pillow, Ultralytics and a trusted local checkpoint.
Start with **one cell**, then check coverage, elapsed time and quota:

    sbatch -A project_465002996 --array=10 hockey.slurm experiment e1 data/stathletes
    sbatch -A project_465002996 --array=10 hockey.slurm experiment e2 data/mcgill
    sbatch -A project_465002996 --array=10 lumi.slurm experiment e3 data/hockeyai --weights /path/hockey.pt
    sbatch -A project_465002996 --array=10 hockey.slurm experiment e4 data/tempuckey --target both

Cell 10 = 50% loss. Replace 10 with 0-20%2 for one seed or 0-209%2
for ten seeds (two concurrent jobs). Cell i uses seed 42+floor(i/21)
at 5*(i mod 21) percent. Repeated clean cells are controls, not independent
samples. SHA256-based random masks are nested within a seed and shared by
methods. Percentages are sampling probabilities, not exact fractions.
Each task rereads the staged files; check I/O costs before scaling.
For E1, E2 or video-only E4, also try --fault burst --block 15
(randomly drop aligned 15-frame blocks). Clean training data never masked.

Outputs: runs/experiment-JOBID/{manifest,results}.json using the individual
Slurm task ID. Inspect results.json for completion. After completion use
`python3 -m rap.measure JOBID runs/experiment-JOBID/energy.json`
with the accounting caveats below. No pooling scores across studies.

1. **E1 Stathletes**: stage the verified Big Data Cup files below. Mask
   entire test frames including all skaters and the puck before aggregating
   geometry. See frozen/coverage.json and events/scores.csv. The latter
   compares the three tracking baselines below, not the separate RAP score
   perturbation experiment. No spatial interpolation in this arm.
2. **E2 [McGill](https://github.com/grant81/hockeyTrackingDataset)**:
   stage MOT_Challenge_Sytle_Label/test/CLIP/gt.txt (upstream spelling).
   Hide all boxes at selected frames. Compare causal hold vs constant velocity
   using prior visible box centres (hold with insufficient history), up to
   --gap 30 frames. Per-clip coverage and pixel RMSE on hidden annotations.
   Assumes known player IDs; not image-based tracking or re-identification.
   At zero loss there is nothing to reconstruct.
3. **E3 [HockeyAI](https://huggingface.co/datasets/SimulaMet-HOST/HockeyAI)**:
   export frames/STEM.jpg and annotations/STEM.txt (normalized YOLO);
   supply classes.json (seven class names in ID order) and test.txt (one
   held-out stem per line). Keep test games out of checkpoint training.
   Masks black 32px tiles, not temporal gaps. Greedy class-specific IoU
   >=0.50 matching at confidence 0.25. F1, not mAP. Latency includes
   prediction and CPU transfer, excluding masking. No generic COCO weights.
4. **E4 [Tempuckey](https://github.com/R2D2oid/Tempuckey-Dataset)**:
   use annotations/tempuckey_annotations_splits.csv, separately authorized
   videos/NAME.mp4 and subtitles.jsonl with clip-relative millisecond cues:
   `{"video":"NAME.mp4","start_ms":0,"end_ms":900,"text":"the draw"}`.
   Supply games.csv with header `video,game,split` and one row per included
   video, verified source game ID and train/test. Do not trust annotation
   splits (a single video may span subsets). Use constant-frame-rate clips
   matching original frame numbering. We assume [beg_frame,end_frame)
   and count overlap with each one-second window; unmarked intervals are
   treated as negatives. Both actions need examples and negatives in training.
   Compare --target video, text and both (independent frame/cue drops).
   Video uses grayscale spatial mean and temporal standard deviation per
   downsampled pixel; subtitles use TF-IDF. Balanced logistic classifiers,
   mean and adaptive fusion. Missing channels abstain when used alone.
   Latency covers cached fusion; batch scoring separately timed. This is
   retrospective, not streaming. Check subtitle lag and clip selection bias.

## Big Data Cup research data

Review the [2025 terms](https://github.com/bigdatacup/Big-Data-Cup-2025/blob/main/legal.md),
[2026 terms](https://github.com/bigdatacup/Big-Data-Cup-2026/blob/main/legal.md)
and [Sport Performance Lab license](https://github.com/Sport-Performance-Lab/SPL-Open-Data/blob/d510cc472f80efa867def667f6b3d806085cc94d/LICENSE)
before use. From the checkout on a network-enabled machine with curl:

    python3 -m rap.fetch_hockey

Downloads about 951 MB to ignored `data/stathletes/`. The 2025 and 2026
folders contain Stathletes Data release CSVs. The 2027 folder contains the
Sport Performance Lab goalie JSONs at a pinned revision. No videos, external
code or credentials are needed. The raw files are not yet contact-task JSONL.
Do not commit them or upload to hosted models without permission.

Rerun to resume missing files without replacing existing ones. The local
manifest records sources, sizes, SHA-256 and available upstream digests.
Some assets (notably 2025) have no upstream hash. Archive the manifest
with your experiment and compare it across machines before benchmarking.

## Frozen Stathletes benchmark (LUMI CPU)

Stage the ignored data directory with its manifest on LUMI, or fetch it on a
permitted network host. In a fresh checkout, from the login node:

    export RAP_PYTHON=/absolute/path/to/python-with-scikit-learn
    "$RAP_PYTHON" -m rap.submit_hockey

Use Python 3.11+ on the compute node. The submitter schedules hockey.slurm
and a dependent accounting job. For emissions, add --intensity NUMBER
(gCO2e/kWh) and --source "factor source, region and time". No default
factor. For a separate simulator pilot, use sbatch -A project_465002996
--time=04:00:00 hockey.slurm --aer --aer-device CPU with Qiskit Aer and
SciPy installed. The simulator may require substantial additional time.

Outputs under runs/hockey-JOBID:

- frozen/events.jsonl: all source event rows, including Play and Incomplete
  Play with Direct/Indirect detail, player IDs and coordinates where supplied.
  Join by game and regulation_window (zero-based, null outside valid regulation
  clocks). Ordinal preserves source order. For evaluation only, never a router
  input. No hit labels.
- events/counts.json: event and detail counts by split, with out-of-regulation
  records counted separately. Subtypes overlap parent events; do not sum them.
- events/scores.csv and predictions.jsonl: multi-label reconstruction of all
  ten event types plus pass attempts, direct/indirect passes, shot attempts,
  shot types/destinations, traffic, one-timers, entry types, dump outcomes
  and penalty types. Each target means at least one occurrence in a five-second
  regulation window. A goal is a shot attempt, not a second non-goal Shot.
  Single pass completed compares Play vs Incomplete Play scores only on
  windows with exactly one annotated pass (ties count as incomplete).
  This is retrospective classification, not forecasting or receiver selection.
  Frozen geometry.jsonl contains counts and x/y summaries of valid positions
  for puck, home and away players. No goal marker, event metadata or identities
  enter the three 100-tree forest baselines (seed 42, threshold 0.5).
  Missing channels are zero-filled; entirely missing inputs and unseen test
  categories abstain. Inspect training support and F1 before interpreting
  rare targets. Batch latency covers joint predict_proba for up to 128 windows,
  repeated across target rows; do not sum. These clean baselines are separate
  from the zone-entry fault sweep and optional Rerank comparison.

- frozen/freeze.json: source digest, file hashes and per-game coverage.
  Rebuild without inference with python3 -m rap.hockey data/frozen-v1.
- accuracy.csv: 2025 release trains (3 games), 2026 tests (10 games).
  Predict **any zone entry** in fixed five-second buckets of regulation
  countdown time, not contact or exact timestamps. Coalesce multiple
  events. Assume unmarked buckets negative. Clock 00:00 maps to the
  last bucket; OT and missing clocks are excluded. Inspect clock coverage.
- Compare proximity to either blue line (absolute x within 3 feet of 25),
  outward crossings on adjacent frames and crossings sustained three
  more frames. No crossing across bucket edges. Quality is the share of
  bucket puck records with valid x. All candidates derive from the same
  tracking channel: this cannot test multimodal recovery or bypass.
  The ordinal cost order near/crossing/sustained is assumed, not measured.
  Identical perturbations apply to frozen scores, not to raw footage.
  A two-second delay misses the zero-budget deadline. With binary scores
  and one channel, reduced confidence alone need not change the decision.
- accuracy_including_abstentions and balanced_accuracy treat abstentions
  as misses. selective_accuracy excludes them. Compare F1, recall and
  coverage as well. latency_*_ms measures replay policy execution, not
  feature preparation or end-to-end inference. Each manifest separates
  setup and overall elapsed time. Cached and uncached calls are mixed.
- trajectory.json: separate 2027 study. Mask 5–100% of observed puck
  positions with matched seeded masks by shot. Compare holding the last
  observed position against extrapolating supplied velocity up to 30
  frames. Report 3D mean distance and RMSE in metres, plus coverage.
  Upstream velocity may be smoothed; do not infer live performance.
  No observed history means no estimate, not a zero error.
- energy.json: completed Slurm parent job only. No summing steps or
  attributing shared-node power to models. Null if unavailable. Estimated
  operational gCO2e = joules / 3600000 times the supplied intensity;
  no cloud, embodied or cooling estimates. If accounting lags, retry
  python3 -m rap.measure JOBID runs/hockey-JOBID/recheck.json.

## Pipeline

```mermaid
flowchart TD
    A["1. Game-disjoint windows and aligned evidence"] --> B["2. Freeze cheap base scores and matched fault masks"]
    A --> C["Offline candidate bank: separate runs"]
    C --> V["Google Gemma 4 E2B / E4B / 12B"]
    C --> Q["Qwen3-VL 4B / 8B and MiniCPM-o 4.5"]
    C --> Y["YOLO11s + ByteTrack → chosen pair overlap"]
    C --> W["Whisper Large v3 → MiniLM text"]
    W -. Approved transcripts only .-> RR["Cohere Rerank 5 Fast / Pro"]
    RR --> RB["Separate test-only commentary baseline"]
    C --> L["Qwen3-VL Embedding 2B"]
    C --> P["Embed 5 Fast / Pro: private or approved cloud"]
    V & Q & Y & W & L & P --> S["Aligned candidate scores by game and window"]
    B --> G{"3. Three timely, high-quality channels agree?"}
    G -- Yes --> H["Bypass: mean of base scores"]
    G -- No --> F["4. Ten features from base evidence only"]
    S -. Training only .-> O["Cost oracle: cheapest correct candidate"]
    F -. Training only .-> O
    O -. Fit .-> R["Random Forest model router"]
    O -. Optional fit .-> Z["13-qubit Aer VQC simulator"]
    F -- Test --> R
    F -- Optional test --> Z
    Z -. Invalid winner .-> R
    G -- No --> Q["Channel availability and quality only"]
    Q --> K["Cohere Rerank Fast / Pro: rank candidate descriptions"]
    R & Z & K --> D["Ranked replay dispatch"]
    S -- Test scores --> D
    D --> E["First available decision or abstain"]
    E --> I["5. Compare against baseline policies and report"]
    H --> I
```

### RAP model routing, not live model scheduling

After staging matched runs on LUMI, supply a cheap base stream and at least
two candidate JSONLs in **increasing assumed cost**. Each must include the
same task, source and train/test windows, with independent game splits.
Do not derive the base scores from candidate predictions or reference labels.
The hosted pilot exports test only and is not directly eligible. Use only
approved frozen scores with complete training coverage. The following example
orders candidates for illustration, not based on measured cost.

    sbatch -A project_465002996 lumi.slurm route data/base.jsonl --candidate mini=data/mini.jsonl --candidate gemma=data/gemma.jsonl --candidate qwen=data/qwen.jsonl --forest --aer

Without --aer, only scikit-learn is needed for model routing. --forest
adds the old channel selector as a baseline. The route launcher currently
reserves one GCD even for classical jobs. For CPU-only routing run the same
arguments via python -m rap run BASE OUTPUT on a CPU allocation instead.
No hardware quantum calls. Aer defaults to GPU and needs a ROCm-enabled
Qiskit Aer build; --aer-device CPU explicitly selects CPU simulation.

- Bypass requires quality >=0.8 on all three channels with scores all <=0.2
  or all >=0.8. Otherwise the input is availability, score, quality per
  channel and score range. This is the sports analogue of schema matching.
- Training uses clean and four perturbed variants of each training window.
  Only non-bypassed examples with an available candidate enter the oracle.
  Binary correctness is the SLA. All-wrong ties pick the cheapest available
  route and are flagged. At least two distinct winners are required.
- Test dispatch never uses labels. One available candidate channel is used
  directly; multiple channels use the existing adaptive rule. An unavailable
  route triggers the next ranked candidate, then abstention.
- Optional Aer uses 2–8 candidates, v9's 10+3 RY/CNOT graph, two repetitions
  and 26 fresh parameters. Missing values map to zero; scale inputs by pi.
  COBYLA optimizes exact cross-entropy (--aer-maxiter 60); inference samples
  --aer-shots 384. Highest invalid state falls back to the forest. Only
  positive-vote routes are tried otherwise. Review convergence in manifest.json.
  The simulator uses a fixed seed and caches repeated feature tuples.
- Inspect oracle.train.jsonl, decisions.jsonl (attempts and votes), summary.json
  and manifest.json. All candidate inference happened upstream. Signal-level
  faults and cached timings cannot demonstrate inference or energy savings.

## All learned models currently wired into the pipeline

| Model ID | Where | Role |
|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | LUMI-G via Sentence Transformers | Local transcript baseline |
| `embed-v5.0-pro` / `embed-v5.0-fast` | Cohere API or licensed loopback server | Reference phrases, frames and transcripts |
| `rerank-v5.0-fast` / `rerank-v5.0-pro` | Optional Cohere API | Rank candidate models or, separately, contact descriptions |
| `google/gemma-4-E2B-it`, `google/gemma-4-E4B-it`, `google/gemma-4-12B-it` | LUMI | Frame contact judgments |
| `Qwen/Qwen3-VL-4B-Instruct`, `Qwen/Qwen3-VL-8B-Instruct` | LUMI | Frame contact judgments |
| `openbmb/MiniCPM-o-4_5` | LUMI | Frame judgments, audio and TTS disabled |
| `Qwen/Qwen3-VL-Embedding-2B` | LUMI | Image and text similarity |
| `openai/whisper-large-v3` | LUMI | Audio transcription |
| `yolo11s.pt` + ByteTrack | LUMI | Person detection and track IDs |
| scikit-learn RandomForestClassifier | CPU in replay | Estimate which channel to trust |
| RAP forest / optional 13-qubit Qiskit Aer VQC | CPU / simulator | Rank candidate models |

These are implemented adapters, not validated league results. The [shared
Embed 5 space](https://docs.cohere.com/docs/cohere-embed) enables a fourth
configuration, not a fourth embedding checkpoint. The original adaptive router,
mean, box overlap and player distance remain deterministic rules.

## Rerank 5 as a candidate router

    sbatch -A project_465002996 hockey.slurm --rerank-router both --cohere-key-file /private/path/key --allow-routing-upload --max-router-calls 20

The zone-entry router compares near, crossing and sustained tracking rules.
It does not use the separate contact pilot or send media.

After the shared bypass gate, Fast and Pro rank fixed capability descriptions
using task, ordinal cost and channel quality (missing, low, medium from 0.4,
high from 0.8). No media, identifiers, predictions or labels are uploaded.
Equal scores preserve cost order. Missing outputs fall through to the next
candidate. This selects frozen outputs, not live inference. Silent inversions
cannot change the ranking if quality stays constant.

One request per distinct non-bypassed context per tier, capped across tiers.
Join decisions to routing.jsonl by policy and routing_context = context for
relevance scores, order, API request_ns and reported billing units. Policy
timing covers cached routing only. Local energy excludes hosted computation.

## Optional Rerank 5 commentary comparison (CPU client, hosted inference)

Use only authorized contact-task transcripts. This is a separate zero-shot
ranking baseline, not a model router or a Stathletes tracking classifier.
With approved outbound HTTPS, on LUMI:

    sbatch -A project_465002996 hockey.slurm rerank --input data/contact.jsonl --tier both --cohere-key-file /private/path/key --allow-text-upload --max-calls 20

The [Rerank API](https://docs.cohere.com/reference/rerank) receives each
unique on-time test transcript as query and two fixed descriptions as
documents, not labels, game IDs, frames or tracking. Review transcript
contents before enabling uploads. Default Fast; both doubles calls. The
cap covers both models together, not dollars. No automatic retries.
Each tier reuses scores across all five replay cases. Read the commentary
policy for the isolated comparison. Score = (1 + positive relevance -
negative relevance)/2, not a calibrated probability. Ties omit the cue.
requests.jsonl records raw relevance, billed units when supplied and
HTTP wall latency; rerank.json summarizes uncached request times. Replay
latencies exclude API calls. Arrival times are simulated. Cloud energy
and emissions are unknown. Output: runs/rerank-JOBID/MODEL/.

## LUMI-G local workers (no hosted API fallback)

Each job loads one staged model. Supply approved offline snapshots, a ROCm
PyTorch container via LUMI_SIF and matching packages via RAP_SITE. Use
separate environments for incompatible model versions. No automatic installs
or model downloads. Check the model licenses before staging. Set --time
according to your input size; the default allocation is a 15-minute pilot.

    sbatch -A project_465002996 lumi.slurm local --model gemma-e4b --weights /path/to/snapshot --input data/contact.jsonl
    sbatch -A project_465002996 lumi.slurm local --model qwen-embed --weights /path/to/snapshot --input data/contact.jsonl --forest

- Frame workers: gemma-e2b, gemma-e4b, gemma-12b, qwen-4b, qwen-8b,
  minicpm. Require Pillow, accelerate and checkpoint-compatible Transformers
  (use a Gemma 4-capable build for Gemma). For minicpm only, audit the local
  checkpoint Python code before adding --reviewed-code. Supply individual
  frames, ideally cropped to the relevant pair. YES/NO map to 1/0; UNKNOWN
  omits the observation, not a negative. No temporal reasoning is implied.
- minilm uses sentence-transformers and ignores raw frames. qwen-embed uses
  the [official embedder](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B)
  with qwen-vl-utils and the audited upstream scripts.qwen3_vl_embedding
  module on RAP_SITE. It scores each image and transcript separately.
- private-pro and private-fast take --port 8000 instead of --weights.
  Provide a licensed, already running same-node server exposing Cohere
  /v2/embed or --api vllm for /v1/embeddings with chat messages and 1024
  dimensions. Bind only to loopback on a trusted isolated node. No server,
  entitlement or private weights are supplied. vLLM must have a compatible
  embedding template; that mode does not transmit Cohere input_type.
  Verify reference/query parity before comparing to hosted scores.
- whisper requires Transformers, NumPy and 16 kHz mono PCM16 WAV clips
  up to 30 seconds. Use kind audio with file instead of transcript text;
  available_ms must include the full clip. Pass the resulting transcribed.jsonl
  to the next local worker with --media-root pointing to the original data
  directory. Review and align commentary before use. For hosted runs place
  the reviewed JSONL beside its media tree.
- tracks takes --weights /path/to/yolo11s.pt and requires ultralytics,
  lap and OpenCV. Use consecutive frames from one camera per game. Reconcile
  ByteTrack IDs with player identities independently. For one game use
  python3 -m rap.contact windows.jsonl scored.jsonl --tracks runs/lumi-JOBID/tracks.jsonl --pair 1 2
  then use scored.jsonl in replay. Missing pairs provide no evidence.

Workers preserve existing numeric signals. Avoid duplicate channel timestamps.
For multiple branches, merge disjoint signal rows with one set of windows;
do not combine predictions from competing models as independent observations.
Use --forest on a scoring worker or python3 -m rap run scored.jsonl runs/rf --forest.
Supply disjoint train and test games with both correct and incorrect clean
training decisions. The 100-tree forest estimates channel correctness from
scores, qualities, missingness and candidate identity. It picks the highest
estimated available channel; ties use video, tracking, commentary order.
Fit time is outside replay; repeated forest decisions are cached. Pilot-only
signals and timings are not hardware benchmark results.

## LUMI-G: contact media pilot

From the checkout on LUMI, use the input contract below. Add test transcripts
and optionally sampled frames in place of corresponding scored signals:

```jsonl
{"source":"observed","game":"g1","task":"contact","kind":"window","split":"test","start_ms":0,"end_ms":1000,"label":1}
{"source":"observed","game":"g1","task":"contact","kind":"transcript","text":"They collide","time_ms":400,"available_ms":800,"quality":0.8}
{"source":"observed","game":"g1","task":"contact","kind":"frame","file":"frames/400.jpg","time_ms":400,"available_ms":500,"quality":0.9}
```

    sbatch -A project_465002996 lumi.slurm --media data/contact.jsonl

Local only: MiniLM scores transcripts, raw frames are omitted from its
replay. Supply precomputed video and tracking scores for local fusion.
No frame extraction, transcription or timestamp estimation is performed.
Prepare 1–256 test media items total, including at least one transcript.
Frames must be under the JSONL directory and at most 1 MB each.

Only with permission to send **all test-game frame bytes (including metadata)
and transcript text** to Cohere, a compatible allocation and outbound HTTPS:

    sbatch -A project_465002996 lumi.slurm --media data/contact.jsonl --cohere-key-file /absolute/private/path/cohere.key --allow-media-upload

Cloud branches run alongside MiniLM. Each embeds two fixed contact anchors
as documents and test inputs as separate queries in batches of four. No
labels, IDs or precomputed tracking scores are included in API payloads.
Only pass intended evidence: admission deadlines apply during replay,
not before embedding. Sanitize frames and transcripts before submission.

Six runs: MiniLM, Pro and Fast transcript baselines; Pro and Fast with
frames and transcripts; Pro anchors with Fast queries using cached vectors.
All retain precomputed signals. Frame and transcript scores fuse only at
decision time. The media pilot stores derived scores, input hashes and
encoding metadata, not raw media. Costs belong to the two hosted request
streams, not to the reused configurations. No actual inference latency is
added to supplied availability timestamps. Compare matched modalities.

## LUMI-G: synthetic embedding smoke test

On the LUMI login node, from this checkout:

    sbatch -A project_465002996 lumi.slurm

For a parallel hosted comparison instead, if outbound HTTPS and institutional
policy permit, use a private key file on an approved filesystem visible
inside the container. Pass its absolute path, never the key itself:

    sbatch -A project_465002996 lumi.slurm --cohere-key-file /absolute/private/path/cohere.key

Requires the prior RAP v9 Singularity environment and offline MiniLM cache.
Override RAP_V9_ROOT, LUMI_SIF, RAP_SITE, RAP_CACHE or RAP_MINILM (local
MiniLM snapshot directory) before submission if the scratch paths changed.
One MI250X GCD runs MiniLM; CPU handles replay. No CPU inference fallback.
Without --media, optional API calls run concurrently with local inference and send only
seven hardcoded synthetic phrases once to each Embed 5 model (Pro and Fast).
No key goes into Git, Slurm arguments or reports. Cloud failures fail the job;
check individual output directories for partial results.

This is a wiring test, not a sports accuracy or latency study. Synthetic
commentary scores select a phrase, then cosine similarity to two anchors
produces an uncalibrated score via sigmoid(10 * similarity difference).
Each model replays five target combinations with matching masks. The cost
of encoding seven cached phrases is separate from the simulated deadlines.
Results: runs/lumi-JOBID/MODEL/{embedding.json,CASE/summary.json,...}.
Check fixture_sha256 across models. Model and hosting change together;
this does not isolate a hardware effect.

## Reproduce the smoke test

    python3 -m rap demo fixture.jsonl
    python3 -m rap run fixture.jsonl runs/pilot
    python3 -m rap run fixture.jsonl runs/joint --targets video tracking --budget-ms 500
    python3 -m unittest discover -s tests -v

Use a new output path each time. Demo generates 120 artificial windows with
scores simulated from labels for software checks only. Never report this as
experimental evidence. Output directories include sensitive per-window
information; keep them and all datasets outside version control.

## Input contract

UTF-8 JSON Lines, one binary task per file, one common elapsed clock
per game (not a countdown; disambiguate periods, stoppages and replays).
Example with two evidence streams:

    {"source":"fixture","game":"g1","task":"contact","kind":"window","split":"test","start_ms":0,"end_ms":1000,"label":1}
    {"source":"fixture","game":"g1","task":"contact","kind":"signal","channel":"tracking","time_ms":200,"available_ms":220,"score":0.84,"quality":0.9}
    {"source":"fixture","game":"g1","task":"contact","kind":"signal","channel":"video","time_ms":300,"available_ms":460,"score":0.75,"quality":0.8}

Use source "observed" for real inputs only. Never mix fixtures and real
observations. Predefine non-overlapping windows including negatives, not
just highlights. Each game belongs to train, valid or test; only test is
scored. Use independent reference labels. Keep all views of a game together.
Do not derive scores, quality, clip boundaries or timestamps from test labels.

Channels: video, tracking, commentary. Score is positive-event evidence
and quality is independently estimated reliability, both in [0,1].
At most one signal per channel per millisecond per game. Omit missing signals.
For each [start,end) take the latest observation per channel available by
end + budget (default zero). Timestamp commentary by referenced event time
and retain its actual availability including transcription/alignment delays.
Do not use future context to align an online experiment.

### Optional contact geometry adapter

    python3 -m rap.contact pairs.jsonl scored.jsonl
    python3 -m rap run scored.jsonl runs/contact

Keep the window row above. Replace signal rows with observations like:

    {"source":"fixture","game":"g1","task":"contact","kind":"boxes","time_ms":300,"available_ms":400,"quality":0.9,"a":[10,10,20,40],"b":[24,10,20,40]}
    {"source":"fixture","game":"g1","task":"contact","kind":"xy_m","time_ms":300,"available_ms":340,"quality":0.8,"a":[0,0],"b":[0.6,0]}

One fixed player pair per game in a replay. Supply matched boxes from one
camera in x,y,width,height or planar positions in metres. Video evidence
is twice the intersection divided by the smaller area, capped at one;
tracking evidence falls linearly from one to zero over two metres.
These are uncalibrated proximity heuristics, not proof of physical contact.
For real work calibrate on separate games. The optional workers above handle
person detection and speech recognition, but not player identification or
league-specific synchronization. The geometry adapter runs offline.

## Experiment

Clean reference then 5–100% in 5-point increments (--step must divide 100).
SHA-256 of seed, game and window start selects nested masks shared by all
policies and faults. Rates are selection probabilities, not fixed counts.
Default target video; use --targets for simultaneous channel failures.
Drop removes evidence, delay adds --delay-ms (default 2000), invert flips
scores without warning, degrade contracts scores toward 0.5 and reduces
quality. These are signal-level perturbations, not pixel or audio corruption.

Video, tracking and commentary baselines use one channel. Mean averages
available channels. Adaptive first takes a quality-weighted mean of video
and tracking, excluding quality below 0.4. If within 0.2 of 0.5 it retries
including commentary, then abstains if still uncertain. Scores at least
0.5 predict positive when decided. Routing uses precomputed signals;
it does not measure actual inference savings.

- manifest.json: source type, task, input and code hashes, replay settings.
- decisions.jsonl: paired predictions and decision timing (policy only,
  not end-to-end latency; timings vary on replay).
- summary.json: per-policy counts, selected vs actually changed windows,
  previously correct decisions lost, route counts, precision, recall and F1.
  Positive abstentions count as misses for recall/F1. Selective accuracy
  excludes abstentions; correct_fraction includes all windows in its
  denominator. Undefined ratios are null. Compare alongside coverage.

For research, freeze input hashes and thresholds before testing and estimate
uncertainty by resampling games, not correlated windows. No energy, carbon,
cloud cost or generalization claims are inferred from this pilot.
