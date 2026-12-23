# RAP Multimodal

Benchmark for recovering binary sports events when video, tracking or
commentary evidence becomes unreliable. A follow-up to
[Resilient RAP](https://github.com/tarek-clarke/resilient-rap-framework).
No league data, model weights, credentials or ingestion code included.
The core replay uses Python 3.11+ standard library. Run from the repository root.

## Pipeline

```mermaid
flowchart TD
    A["Post-ingestion JSONL"] --> B["Validate clocks, labels and game splits"]
    B --> T["Test transcripts"]
    B --> F["Sampled PNG or JPEG frames"]
    B --> S["Existing scores: tracking, video or commentary"]
    T --> M["MiniLM on LUMI-G"]
    T --> G{"Key and upload approval?"}
    F --> G
    G -- Yes --> P["Cohere Embed 5 Pro"]
    G -- Yes --> Q["Cohere Embed 5 Fast"]
    G -- No --> N["No hosted calls or raw frame scoring"]
    P --> X["Pro anchors + Fast queries"]
    Q --> X
    P --> C["Cosine scores per channel"]
    Q --> C
    M --> C
    X --> C
    C --> D["Separate replays with matched fault masks"]
    S --> D
    D --> E["Apply faults and enforce arrival deadline"]
    E --> R["Single channels, mean and adaptive router"]
    R --> H["Positive, negative or abstain"]
    H --> I["Decisions, metrics and provenance"]
```

## All learned models currently wired into the pipeline

| Model ID | Where | Role |
|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | LUMI-G via Sentence Transformers | Local transcript baseline |
| `embed-v5.0-pro` | Optional Cohere API | Reference phrases, frames and transcripts |
| `embed-v5.0-fast` | Optional Cohere API | Reference phrases, frames and transcripts |

These are implemented adapters, not validated league results. The [shared
Embed 5 space](https://docs.cohere.com/docs/cohere-embed) enables a fourth
configuration, not a fourth model. The adaptive router, mean, box overlap
and player distance are deterministic rules. No Gemma, Qwen, Whisper,
detector, trained router or private Embed 5 weights are loaded.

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
For real work calibrate on separate games. Raw frame detection, speech
recognition, player identification and league-specific synchronization are
not bundled. No external processing is enabled.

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
