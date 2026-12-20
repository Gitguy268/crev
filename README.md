# Veldiq

Private research on single-pass multimodal decisions and visual grounding. No trained models or release results yet.

[Architecture](docs/ARCHITECTURE_DECISION.md) · [License audit](LICENSE_AUDIT.md) · [Pinned inputs](licenses.json)

The sizing probe constructs backbone shapes on the PyTorch meta device. The tokenizer probe tests one question in eleven languages. From the project root on SDrive with the audited packages available, run

```sh
python3 -B scripts/count_parameters.py
python3 -B scripts/probe_tokenizers.py
```

The Kaggle spike measures FP16 backbone throughput on one of two T4s. It uses synthetic input tensors only. No task quality can be inferred from it. Check quota immediately before submission and record each version and its costs in local state.

Original code is MIT. Upstream models and data retain their own licenses.

[Data preparation and held-out splits](docs/DATA.md)
