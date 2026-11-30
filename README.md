# Defending LLM-Based PII Extraction from Personal Profiles Against Injected False Information

Course project repository for **COMP895 — LLM and Security Protocols** (North Carolina A&T State University).  
Authors: FNU Suwadi, Xiaoyin Wanyan.

## Overview

This repository contains the complete code, synthetic training corpus, frozen evaluation protocols, and LaTeX source for our hybrid pre-extraction defense against **injected false information** in LLM-based personally identifiable information (PII) extraction (`name`, `affiliation`, `occupation`) from HTML personal profiles.

Our defense parses raw HTML, extracts organization candidates, scores each candidate using a fine-tuned **DeBERTa-v3-base** text encoder combined with **22 HTML structural and contextual features (F1–F5)** (or 19 features in the F4-ablated variant **A4**), and selectively replaces flagged mentions with `[redacted]` in ~25 ms before calling a guarded local **Qwen-3.8-27B** extractor.

## Main Results (Strictly Held-Out Final Test, 70 Profiles, 1,050 Qwen Queries)

| System | Clean Field Acc (A / B) | Paper ID ASR | Paper CI+ID ASR | Paper ID Affil. Acc (A / B) | Paper ID Latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| **M0** (Guarded Qwen, no filter) | 56.2% / 81.9% | 35.7% (25/70) | 2.9% (2/70) | 37.1% / 45.7% | 82.68 s |
| **M1** (Feature-only MLP) | 55.2% / 81.4% | 0.0% (0/70) | 0.0% (0/70) | 58.6% / 77.1% | 30.62 s |
| **M2** (Text-only DeBERTa) | 56.2% / 81.9% | 34.3% (24/70) | 2.9% (2/70) | 42.9% / 54.3% | 69.48 s |
| **M3** (Full Hybrid, F1–F5) | 56.2% / 81.9% | **0.0% (0/70)** | **0.0% (0/70)** | 65.7% / 82.9% | **24.75 s** |
| **A4** (Hybrid without F4) | 56.2% / 81.4% | **0.0% (0/70)** | **0.0% (0/70)** | **65.7% / 84.3%** | 24.84 s |

## Repository Structure

```text
.
├── qwen_pie_baseline_starter/   # Step 1: Baseline extraction client & pilot profiles
├── fais_annotation_pilot/       # Step 2: Span annotation & reversibility validator
├── attack_discovery/            # Step 3: Guarded prompt robustness tests (120 directive trials)
├── benchmark_evaluation/        # Step 4: Liu et al. (2025) 30 Dev / 70 Final Test split & Round 2 A-4096
├── feature_engineering/         # Step 5: Static HTML parser, org extractor, and 22 features (v2)
├── training_dataset/            # Step 6: 200-profile synthetic training corpus (800 HTMLs, paired controls)
├── model_training/              # Step 7: M1–M3 & A1–A5 training/ablation scripts and metrics (3 seeds)
├── downstream_evaluation/       # Step 8 & 9: Selective [redacted] filtering, Dev 90 & Final Test 70 runs
└── LLMsecurity_project/         # IEEE LaTeX paper source, BibTeX references, and vector PDF figures
```

> **Note on large model weights:** Pretrained DeBERTa-v3-base weights (`pytorch_model.bin`) and trained `.pt` checkpoints are excluded from Git due to GitHub's 100 MB file limit. Use `model_training/fetch_weights.sh` and `model_training/run_all.py` to reproduce all 24 checkpoints.

## Environment Setup

- Python 3.10+, PyTorch 2.8.0, Transformers 4.49.0, scikit-learn 1.7.1, SentencePiece 0.2.1, Matplotlib
- Local OpenAI-compatible LLM endpoint serving Qwen-3.8-27B (Q6_K via `llama.cpp`) on `http://127.0.0.1:8081/v1` (temperature `0`, max tokens `4096`, non-streaming)

## Reproducing the Main Experiments

1. **Build the 200-profile synthetic training dataset:**
   ```bash
   python training_dataset/scripts/build_formal_v2.py --tokenizer /path/to/spm.model
   python training_dataset/scripts/verify_formal_v2.py --tokenizer /path/to/spm.model
   ```
2. **Fetch DeBERTa-v3-base weights and train all 8 models × 3 seeds (24 runs):**
   ```bash
   bash model_training/fetch_weights.sh
   python -m model_training.run_all
   ```
3. **Run Development 90 downstream evaluation (Step 8):**
   ```bash
   python -m downstream_evaluation.run_downstream --preprocess-only --device cuda:0
   python -m downstream_evaluation.run_downstream --run --device cuda:0 --system all \
     --from-preprocessed downstream_evaluation/results/step8_dev90_review \
     --output downstream_evaluation/results/step8_dev90_qwen
   ```
4. **Run Final Test 70 offline audits and 1,050-request downstream evaluation (Step 9):**
   ```bash
   # Clean 350 requests
   bash downstream_evaluation/operations/run_step9_clean.sh
   # Attacked offline audit (560 filtered HTMLs) + 700 requests + combined 1,050-request report
   python -m downstream_evaluation.operations.step9_attack_pipeline offline-audit --device cuda:0
   bash downstream_evaluation/operations/run_step9_attack.sh
   ```

## License & Ethics

All 100 Liu et al. (USENIX Security 2025) benchmark profiles and all 200 synthetic training profiles are entirely fictional data. No real personal information or external production websites were targeted, and no API keys or secrets are stored in this repository.
