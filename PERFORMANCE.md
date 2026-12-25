# Phase 1 export diagnostics

This is measurement tooling, not a performance optimization or a new renderer.
The live Flask service is unchanged. Instrumentation is opt-in through
`ConversionRunner(profile_dir=..., profile_temp_roots=...)`; an explicit one-worker
request is required. The default application does not launch a sampler or vendor
instrumentation process. No new package dependencies are introduced.

## Reports and timing semantics

`performance.json` contains fixed stage names, aggregate call counts, monotonic
inclusive/exclusive nanoseconds, failure counts, first-output latency, resource
aggregates and separate converter-child reports. No image data, thumbnails, layer
names, input/output paths, command lines or exception messages are included.
Sampler startup duration is reported separately. Paired component runs also
record `diagnostics_lifecycle_duration_ns`, including sampler startup, collection
and report writing; the conversion-only duration excludes those fixed costs.
Existing application logs retain their original schema and may contain paths;
do not distribute those logs as anonymous diagnostics.

Inclusive spans overlap. Exclusive spans subtract nested calls in the same thread;
they are elapsed time, not CPU time. `container` totals must not be summed with
their child stages. Parent converter subprocess elapsed time is categorized as
waiting; the child report supplies its internal work. Queue time starts after
preflight, before bounded submission. Flatten-lock time is separate from render
and encoder time. Cleanup has its own category. Optional diagnostics do not alter
cancellation or overwrite decisions.
Failure counts mean exceptions escaped a timed boundary; an invalid-output return
value does not itself increment that counter.

The unchanged vendored converter is instrumented in memory by an opt-in AST
wrapper. It measures source reading, SQLite writing/parsing, block decompression,
channel generation/assembly, Python RLE, layer serialization, preview generation
and disk versus BytesIO writes. Child startup/AST instrumentation remains part of
the parent subprocess duration. Hard termination can prevent a child report;
missing reports are labeled, never reconstructed as successful timings.

Pillow encoder spans include nested output writes. Python-visible writes are
timed separately, but native encoders can write through a file descriptor and
bypass that proxy. Buffered write duration is not physical disk flush duration.
Do not claim that subtracting these partial writes isolates pure encoder CPU.
Flat PSD construction/write is currently one span. OS read/write counters provide
additional evidence; ETW or native profiling would be needed for stronger I/O
separation without changing the encoder execution path.

## External resource sampling

A separate standard-library Windows process samples at 200 ms (clamped to
100–250 ms). Startup is bounded. It excludes its launcher and descendants, reports
main/child/tree working-set and private-commit peaks, observed CPU/I/O/page-fault
deltas, and coarse-stage process peaks. Memory and stage aggregates are bounded;
no unbounded sample trace is retained. Stage-state files contain only a PID and
fixed stage name and are removed when reports finish normally.

Working-set sums may count shared pages twice. Private commit is not resident RAM.
Page-fault counts include soft faults; hard paging I/O is unavailable. Short-lived
children, short stages and brief peaks may be missed. Per-stage peaks are for the
process owning that stage, not exclusive allocations caused by it. Hot RLE calls
are attributed to the surrounding channel-generation stage for memory sampling.
Disk usage is sampled every second with an entry limit; output probes count atomic
temporary files, not committed outputs. Brief temporary files can escape sampling.
The runner identifies its output root explicitly, including nested output folders;
direct Recorder callers can pass `output_roots=[...]` to `start_resources` for
the same distinction. Probe only owned temporary/output directories.

## Controlled benchmark commands

Use the existing virtualenv; do not install or upgrade packages:

```powershell
& .venv/Scripts/python.exe scripts/benchmark_exports.py --destination performance-evidence --repeats 5 --overhead
& .venv/Scripts/python.exe scripts/benchmark_exports.py --destination performance-evidence --cases small_flat --batch 17 --repeats 5
& .venv/Scripts/python.exe scripts/benchmark_rle.py --destination performance-evidence
& .venv/Scripts/python.exe scripts/profile_controls.py --destination performance-evidence
```

Each command creates a new run directory. Fixture hashes and origin are checked
before component runs. All seven formats and three mixed combinations are covered.
Layered PSD/PSB component measurements use psd-tools serialization, **not** the
vendored `.clip` conversion path. Never extrapolate them to native source ingestion.
The generated fixture manifest explicitly lists missing native/adjustment coverage.
`profile_adjustments.py` adds a generated Hue/Saturation PSD component fixture;
native adjustment fidelity and genuine `.clip` adjustment coverage remain pending.
The default “large” fixture is 2048 square, not the incident's 230M-pixel canvas.

Each format/fixture combination has a fresh process. Repetitions within that process
use a first-conversion warm-up followed by process-warm runs with fresh outputs.
The recorded `library_cold` label means first conversion in that process; Python
imports occur before the conversion timer and are not a measured application launch.
OS caches are uncontrolled; these are not proven cold-disk results. Source hash
verification before timing also warms the file cache. Overhead runs alternate
instrumented and plain execution order. Use medians and worst durations,
retain review/failure rows, and do not infer speed gains from noisy short runs.
Generation, fidelity checks and optional Poppler PDF rasterization are outside
measured conversion and resource-sampling intervals.
All repetitions finish before fidelity metrics run, so their NumPy/SSIM
allocations do not contaminate subsequent measured memory. Plain flattened runs
do not claim first-output latency; the instrumented commit boundary measures it.
Creating a `STOP` file in a run directory stops between controlled operations;
it does not interrupt synchronous rendering or terminate other processes.
Child timing reports are capped at 128 per profiled job; further reports are
counted as omitted and an overflow file is reused rather than growing memory.
Stage-state snapshots are also capped at 128 if interrupted children leave files.
Sampler launch and child-report write failures do not replace conversion outcomes.

Lossless comparisons use the same renderer's canonical pixels; they establish
encoding consistency only. Layered structures, alpha, ICC/DPI, JPEG subsampling
and quantization hashes, PDF MediaBoxes and JPEG embedding are recorded. When
existing `pdftoppm` is available, PDFs are independently rasterized and compared.
Pixel, SSIM/PSNR, edge, RGB-channel and quadrant differences are reported without
automatically accepting numerical tolerances. Native CSP comparisons remain a
separate gate. Baseline fidelity findings are not silently repaired in Phase 1.

## Genuine native fixture gate

Clip Studio is installed, but this session has no exposed supported native desktop
automation capability. No application windows or production artwork were touched.
Generated PNG/PSD fixtures can later be imported and saved into `.clip` in CSP,
with native reference exports and documented settings, using an authorized native
session. Adjustment, text, advanced group and incident-scale fixtures remain pending.

`benchmark_clip_exports.py` supports actual full-graph measurement only from a
controlled directory containing a manifest such as:

```json
{"origin":"generated_in_clip_studio","production_artwork":false,
 "fixtures":[{"file":"generated.clip","sha256":"HASH_OF_GENERATED_FILE"}]}
```

It rejects directory traversal, symlinks and hash mismatches, makes disposable input
copies, writes only new output directories, and keeps one worker. A manifest is
provenance documentation, not technical proof that artwork was generated. Native
reference comparison remains explicitly unverified until separately performed.
Cancellation/skip/invalid/replace behavior is exercised by focused regression tests;
the component batch is sequential, not proof of the native runner's full batch path.
`profile_controls.py` additionally measures the actual runner's healthy skip,
invalid regeneration, explicit keep/replace, controlled failure and cancellation
while waiting for the flatten lock, plus a 17-file five-format runner batch.
It reuses generated PSDs beside deliberately
non-native source stubs; the failure producer is a controlled subprocess stub.
These scenarios do not establish genuine source ingestion or native fidelity.
Layered first-output timing is captured at persistent atomic commit; temporary
intermediates do not count as delivered outputs. Benchmark layered validation
compares structure and mask checksums, and PDFs record embedded image dimensions,
bit depth, color space and filter in addition to independent rasterization.

## Remaining cancellation boundary

Cancellation request/observation timestamps are diagnostic only. Manager requests
and converter/flatten observations are recorded when profiling is enabled. External
callers setting a plain Event directly must mark the request using
`performance.cancellation(event, "request", requested=True)` to measure latency.
PSD parsing, compositing and native encoder calls remain synchronous. No process
is newly terminated by these diagnostics except the owned sampler on startup/final
collection failure. Process-isolated cancellation changes require separate approval.

Phase 2B requires separate approval. Keep quality settings, atomic commits,
overwrite protection, fidelity policy and the one-worker safeguard unchanged.

## Phase 2A controlled optimizations

Phase 2A authorizes small measured changes, not renderer replacement. Flattened
exports now validate/keep each existing destination before opening and compositing
the Photoshop source. A missing/replaced layered output with already healthy
flattened outputs therefore no longer triggers a needless composite. The runner's
existing full-job skip, source selection and intermediate reuse policy are unchanged.
No new source/intermediate cache or cross-job metadata cache is introduced.

JPEG and PDF share one invocation-local white-matted RGB image when both need
encoding. The image is released after the last compatible encoder; quality,
optimization, DPI, ICC arguments and PDF resolution settings are unchanged.
Validation supplies both the decision and warning. The first pending destination
is checked again after rendering to preserve overwrite protection if a file appears
or changes during that interval; later invalid destinations need one inspection.
Source DPI was already read once and reused on retry.

`scripts/benchmark_phase2a.py` compares an explicitly preserved baseline and
early-skip variant with current code, using generated PSDs only. It expects those
snapshots under its evidence root; it never creates them from Git or overwrites
production outputs. Each matrix cell uses a fresh process, one warmup and five
repetitions. All measured exports finish before fidelity analysis. Encoded hashes
check every repetition; full decoded/metadata analysis checks the final repetition.
The comparison normalizes PDF dates/temporary titles and ICC creation timestamps
generated by LittleCMS, retaining raw hashes. All other profile bytes and encoded
image content must match. `scripts/summarize_phase2a.py` checks before/after
equivalence and aggregates timings/resources. An interrupted run may resume only
its preserved measured output artifacts; failed or canceled cells are excluded
from accepted evidence.

See the Phase 2A execution contract/findings and Phase 2B research in
the local notes (not included). Generated PSD timing and same-renderer equivalence
remain insufficient to establish genuine `.clip` ingestion speed or native fidelity.
The flat-PSD transparency/ICC/DPI limitations remain preexisting and unchanged.
Temporary preview omission, further copies/caches, native backends and compositor
changes need separate evidence; Phase 2B implementation still needs approval.

## 2026-10-17 speed changes

Profiling a real 200 MB painting showed about 90% of layered PSD time in the vendored pure-Python
`rle_compress`, and about 70% of render time in per-layer full-tile compositing.

- `clip_converter/fast_vendor.py` runs the unchanged vendored script with psd-tools' compiled PackBits
  encoder (falls back to the original if unavailable). Layered step 267 s -> 35 s on that file; every layer,
  mask and merged channel decodes to identical pixels (the bytes differ; file +0.003%).
- `clip_render.Renderer.render` renders tiles on up to 8 threads (`RENDER_THREADS`): 56 s -> 25 s, identical
  RGBA and warning order. Peak render memory rose by about 0.9 GB.
- The large-file worker safeguard is memory-based (`planning.memory_limited_workers`); the one-render-per-process
  flatten lock is unchanged.
- Output validation no longer rejects the app's own exports above Pillow's 179M-pixel cap, which made
  re-runs regenerate healthy outputs of large canvases.

End to end, 4 real paintings (PSD + JPEG) took 8 min 40 s with 2 workers, against about 100 min in the
2026-10-16 job.
