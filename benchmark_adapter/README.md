# benchmark_adapter

Runs this repository's production app as one *method* of the external, method-agnostic benchmark
in `/mnt/ssd/kartik/manuscript_benchmark` (contract: that repository's `BENCHMARK.md`).

`run_method.py --task <task.json> --output <dir> --state <dir> --variant craft_ft|no_craft_ft`
drives the real Flask app in-process (`app.test_client()`) on a scratch manuscript inside the
state folder; it modifies no production code and never touches `app/input_manuscripts`.

* Training pages, in order, as a patient annotator: page open, Layout Mode commit of the corrected
  graph (on the base-CRAFT detection the annotation was made on), wait for the CRAFT/GNN fine-tunes,
  recognition, Read Mode commit of the ground-truth text, wait for the OCR fine-tune.
* Test pages: page open (JIT detection with the active CRAFT, GNN prediction), draft layout save,
  recognition with the active OCR checkpoint; the PAGE-XML is the prediction. The manuscript is then
  restored, so test pages leave no trace in the state used for the next learning-curve point.
* `craft_ft` turns the manuscript's CRAFT active learning on; `no_craft_ft` leaves it off.

The module docstring lists every fidelity decision and the known limitation of the CRAFT-on variant.
Benchmark method configs: `manuscript_benchmark/configs/methods/gnn_layout_app_*.yaml`.
