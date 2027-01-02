# Benchmark report

The [benchmark report](https://gdassori.github.io/bytespec/) shows how the token
rate changes from version to version. `.github/workflows/report-pages.yml`
updates it every 30 minutes when new benchmark runs have finished.

## Data flow

1. `report/collect.py` lists the successful runs of the private benchmark
   repository and downloads the job logs it has not imported yet.
2. It rebuilds the evidence archive and checks the chunk count, the archive
   SHA-256 and the digest of every file. A run that fails a check is skipped
   with a warning and tried again next time.
3. It keeps selected numbers and identifiers: token rates, speculation counts,
   host phases, kernel medians and memory use. Logs, telemetry and token streams are
   discarded.
4. The records are stored on the `report-data` branch, because job logs expire
   after 90 days. The workflow never pushes to master.
5. `report/build.py` joins the records with `report/versions.json` and writes
   the static site.

## Describing a run

A new run appears on its own. Until it is described, the report shows its
fastest configuration and marks it as not reviewed. To describe it, add an entry
to `report/versions.json`:

| Field | Meaning |
|---|---|
| `pr`, `runs` | Public PR number and benchmark run IDs. The last run supplies the numbers. |
| `title`, `note` | Short name and explanation. Leave out rates, which come from the record. |
| `panel`, `arm` | Comparison and configuration to plot, as named in the record. |
| `control` | Optional configuration to compare with, from the same panel. |
| `backend`, `protocol` | `cpu` or `gpu` line, and the label of the measurement method. |
| `milestone` | Optional short chart label. |

List a run under `excluded`, with a reason, to leave it out of the report.

## Long prompt tests

`long_runs` in `report/versions.json` holds the 1,000 + 256 token tests. They are
entered by hand from a verified session, with every trial. They appear in their own
table and never in the chart. Run IDs there are also listed under `excluded`.

## Access

The repository secret `BYTESPEC_BENCH_READ_TOKEN` holds a fine-grained token
limited to `gdassori/bytespec-bench` with read-only Actions permission. Without
it, the workflow publishes the records that are already stored. The workflow has
no pull request trigger, so proposed changes cannot read the token.

## Local preview

With `gh` 2.97 or later and a login that can read the benchmark repository:

```bash
python3 -m report.collect results/records
python3 -m report.build results/records results/report
python3 -m http.server --directory results/report
```
