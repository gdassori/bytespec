# ByteSpec engineering workflow

- ByteSpec is independent of Rang OS. Do not edit or depend on any other repository.
- Use English for code, comments, specifications, commits, and pull requests.
- Work from the [Linear project](https://linear.app/rangos/project/bytespec-db4bf34e79db/overview).
- Keep changes small, attributable, and reviewable. Reference the Linear issue in each PR.
- Never claim measured target-device throughput based on a remote environment.
- Record raw samples, exact units, software revisions, test conditions, and limitations.
- Prefer reproducible CPU controls before adding accelerator-specific code.
- Treat measured DRAM counters, estimated traffic, and logical bytes as distinct metrics.
- For speculative decoding, preserve exact semantics by default; label approximate variants explicitly.
- Run the relevant tests before opening a PR. Do not merge your own change without review.
