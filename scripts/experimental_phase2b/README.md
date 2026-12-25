# Phase 2B isolated experiment

These modules are never imported by the application. Run only with generated
fixtures inside an owned evidence directory and the existing virtual environment.
No dependencies are installed and no live service is restarted.

`prototype.activate()` temporarily replaces exactly one pinned installed method
inside the current process. A version/source mismatch retains the original method;
benchmark workers refuse to report fallback as prototype measurements. Exceptions
restore the method. Do not use this process-local monkeypatch in a multithreaded
server or on artwork. The production exporter has no activation switch.

The candidate clips the freshly allocated `utils.divide` result in place at the
end of `Compositor._apply_source`. Inputs/backdrop buffers are read-only. Division
and clipping use their original order, dtype and bounds. All other installed code,
including groups, clipping, masks and adjustment arithmetic, remains unchanged.

`allocation_probe.py` is opt-in, capped at 4096 tracked ndarray buffers. It records
code locations, shapes, dtype, byte sizes, weak-reference release observations and
aggregate named-live peaks. It never saves pixel content. Trace timings are not
benchmark timings: frame synchronization, Python callbacks and tracemalloc distort
both time and lifetimes. Expression temporaries may be invisible; root deduplication
does not prove exclusive ownership. Use separate processes for these probes and
the timing matrix.

Example after preparing the generated PSD manifest using `benchmark_exports.generate`:

```powershell
.venv/Scripts/python.exe scripts/experimental_phase2b/run_experiment.py <owned-evidence-directory> --prepare
.venv/Scripts/python.exe scripts/experimental_phase2b/run_experiment.py <owned-evidence-directory>
```

Preparation must run once on a fresh corpus: it adds generated nested groups,
HSL, masks, clipping, opacity, blend and out-of-canvas fixtures. Timing workers
verify source hashes through the existing component benchmark gate, perform a
warmup and five repetitions (three staged stress), and validate after all timing.
Use an owned STOP sentinel to stop between workers. Resume reuses completed cells;
use a new evidence directory after any source or prototype change. Do not mix
old and new implementation results.

Output comparison retains raw hashes and normalizes only existing PDF date/title
fields and ICC creation timestamps. All other encoded bytes and final decoded/
structural/metadata observations must match across variants. The transparent
flat-PSD and application HSL issues are baseline findings, not permission to
relax differences between baseline and prototype.

Rollback is removing the experimental activation context or exiting its process.
There is no production patch to roll back. Native CSP references are still required
before any native-fidelity or production-integration claim.
