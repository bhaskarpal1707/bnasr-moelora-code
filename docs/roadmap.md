# 50-Step Build Roadmap

Legend: [x] done · [ ] pending. This file is updated at the end of every step.
Five steps are delivered per response; say "continue" for the next batch.

## Phase 1 — Foundations (Steps 1–10)
- [x] **1.** Repository scaffolding: directory tree, README, LICENSE, .gitignore, Makefile
- [x] **2.** requirements.txt / environment.yml, this roadmap
- [x] **3.** LaTeX paper skeleton (`paper/main.tex` + section stubs), compiles to PDF
- [x] **4.** Literature review seed (`docs/lit_review/lit_review.tex`) + `paper/refs.bib` populated with verified citations
- [x] **5.** Data manifest schema + video-disjoint splitter + channel-frequency bucketing code, with unit tests
- [x] **6.** Compute-budget analysis for the 20GB-GPU target + GPU memory profiling script
- [x] **7.** Dataset statistics tooling (duration histograms, per-channel counts) + dataset section draft (prose, no numbers yet — numbers land once run on real data)
- [x] **8.** Gold test-set construction protocol + verification-batch annotation tooling (for the router-diagnostic validation set)
- [x] **9.** NISQA / DNSMOS integration script + fallback lightweight SNR estimator
- [x] **10.** Related Work section: first full draft, Bengali ASR resources subsection

## Phase 2 — Representation & Architecture (Steps 11–20)
- [x] **11.** Audio feature extraction module (log-mel) shared by both backbones
- [x] **12.** Whisper backbone wrapper (encoder-decoder, seq2seq loss) — Section 4.2 code
- [x] **13.** IndicConformer / CTC backbone wrapper + CTC loss (forward-backward) — Section 4.2 code
- [x] **14.** $\phi^{\text{pool}}$ implementation (statistics pooling over an early encoder layer)
- [x] **15.** $\phi^{\text{ctr}}$ implementation: same-clip crop sampler + InfoNCE loss (Section 4.3)
- [x] **16.** Contrastive pretraining script for $\psi_\gamma$ (Stage 0) + smoke test on synthetic audio
- [x] **17.** Gated LoRA-MoE layer: soft routing, PEFT integration (Section 4.4)
- [x] **18.** Hard/top-$m$ routing + straight-through estimator + temperature annealing schedule
- [x] **19.** Load-balancing auxiliary loss (Section 4.5) + unit tests on synthetic gate outputs
- [x] **20.** Method section: first full draft tying 4.2–4.5 together in prose

## Phase 3 — Training Infrastructure (Steps 21–30)
- [x] **21.** Config system (YAML schema for backbone × gating-condition × $K$) covering the 8-variant grid
- [x] **22.** Channel-ID oracle gate ($c^K(x)$ bucketing wired into the model) — static & oracle conditions runnable end-to-end on synthetic data
- [x] **23.** Staged training loop (Stage 0 contrastive pretrain → Stage 1 joint fine-tune), Section 4.6 code
- [x] **24.** Checkpointing, mixed precision, gradient checkpointing wiring (20GB VRAM budget enforcement)
- [x] **25.** Logging/tracking integration (TensorBoard) + per-expert utilization tracking dashboarding
- [x] **26.** Evaluation script: WER/CER (Section 4.8) via jiwer, NISQA-tertile stratified reporting
- [x] **27.** Router diagnostic script: NMI(router, channel) / NMI(router, NISQA tertile), permutation-test null (H$_c$)
- [x] **28.** End-to-end smoke run on synthetic data across all 8 grid variants at tiny scale (correctness, not results)
- [x] **29.** Experiments section: protocol subsection draft (splits, metrics, hypotheses H$_a$–H$_d$ restated formally)
- [x] **30.** Reproducibility pass: seed control, determinism notes, config hashing

## Phase 4 — Real-Data Experiments (Steps 31–40)
*(Steps 31+ assume the user has run data ingestion locally; scripts are provided, execution against real audio happens on the user's 20GB GPU, not in this sandbox.)*
- [x] **31.** Data ingestion adapter: turn the user's raw 34k-clip export into the Step-5 manifest schema
- [x] **32.** Run NISQA/DNSMOS scoring + build the quality-stratified gold/verification splits on real data (instructions + script, executed by user)
- [x] **33.** $K$-sweep ablation configs ($K\in\{2,3,4,6\}$) generated programmatically
- [x] **34.** Training launch scripts (single-GPU, gradient accumulation tuned to 20GB) for all grid cells
- [x] **35.** Results ingestion: parse TensorBoard/CSV logs into a results table generator
- [x] **36.** First results pass: H$_a$ (gating vs. static) — table + prose template ready for real numbers
- [x] **37.** H$_b$ pass: oracle-gap analysis, capacity-matched comparison table
- [x] **38.** H$_c$/H$_d$ pass: router diagnostic figures (NMI table, per-tier WER breakdown plot)
- [x] **39.** Ablation write-up: layer placement, soft-vs-hard routing, $\phi$ variant, $\lambda$ sweep
- [x] **40.** Results section: first full draft with placeholder→real-number swap points clearly marked

## Phase 5 — Paper Completion & Packaging (Steps 41–50)
- [x] **41.** Introduction: first full draft (motivation, gap, contributions list)
- [x] **42.** Abstract: first full draft
- [x] **43.** Related Work: completion pass (noise-robust ASR, MoE-LoRA precedents, positioning table)
- [x] **44.** Appendix: full derivations (CTC forward-backward recap, InfoNCE bound, load-balancing loss motivation)
- [x] **45.** Limitations & ethics/broader-impact section (label-noise caveat, YouTube ToS/data-release policy, dialectal coverage caveat)
- [x] **46.** Figures pass: architecture diagram (TikZ), results plots finalized for camera-ready style
- [x] **47.** Full-paper compile + consistency pass (notation audit against Section 4, citation audit)
- [x] **48.** Reproducibility package: final README, exact environment lock, `make reproduce-all` target
- [x] **49.** Anonymization pass (if double-blind) + submission checklist against venue requirements
- [x] **50.** Final packaging: tagged repo release, camera-ready LaTeX bundle, submission-ready zip

## Notes on scope discipline
Per the project constraint, no step delivers a "complete" section in one shot — every
LaTeX section listed above is touched at least twice (an early skeleton/outline pass,
then one or more content passes), and `refs.bib` / `lit_review.tex` grow additively
rather than being dumped in one step.
