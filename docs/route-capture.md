# GUI-162: Selected-route tensor capture

`speculative.route_capture.capture_selected_routes` bridges actual selected
expert IDs from a PyTorch target to the existing cold-block traffic model.
Keep one integer tensor per routed layer, shaped `[evaluated_positions, top_k]`.
Include every evaluated position (including rejected speculative work) in
consistent order. Top-k may differ between layers. Capture before the model
reuses or mutates these buffers; the returned Python tuples are snapshots.

```python
from speculative.route_capture import capture_selected_routes
from speculative.traffic import account_block

# selected_ids: layer -> actual dispatched expert IDs from the target
routes = capture_selected_routes(selected_ids)
traffic = account_block(routes, expert_sizes, emitted_tokens=emitted,
                        accepted_draft_tokens=accepted,
                        nonexpert_bytes=other_bytes, drafter_bytes=draft_bytes)
```

This opt-in adapter does not recompute top-k, change routing, or register
model-specific hooks. It converts each whole layer once, avoiding per-token
host reads. Capture is synchronous; device synchronization and copy overhead
must be measured separately, not silently included in uninstrumented timing.
PyTorch is imported only on use. Only dense strided integer tensors are
supported; padded variable-width dispatch lists are not supported.

CPU tests use actual tensor operations with synthetic router scores and
seeded synthetic IDs. No trained target, physical NPU, accelerator transfer
latency, or DRAM counter is measured. Real target dispatch integration,
matching accounting windows, and hardware counter validation remain open.

```bash
python3 -m unittest discover -s tests -p 'test_*traffic.py' -v
python3 -m unittest discover -s tests -p 'test_route_capture.py' -v
```
