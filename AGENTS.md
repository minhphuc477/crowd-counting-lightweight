# AGENTS.md — Repository Control Rules (Lean SSOT)

## 1. Source of Truth & Scope Boundaries
- **Read FIRST (active Q-Ready 4-bit quantization paper):** `RESEARCH_CONTRACT.md`, `artifacts/EXPERIMENTS_MASTER_INDEX.md`, `artifacts/INVALID_DO_NOT_USE.md`. Ignore legacy DSIMR root `.md` files (`model_facts.md`, `DECISIONS.md`, `NECK_BASELINE_AUDIT.md`, `input_contract.md`, `CHANGELOG.md`, `EXPERIMENTS.tsv`).
- **Primary Focus:** 4-bit quantization diagnostics & Q-Ready conditioning (`rmr_v3/losses/`, `scripts/quant/`, `scripts/diagnostics/probe_quantization.py`, `scripts/paper/build_paper_assets.py`, `paper/main.tex`, `paper/references.bib`).
- **Strictly Off-Limits (Unless User Asks):** Unsolicited code cleanups, style refactors, tech-debt sweeps, or modifying metric/evaluation code to inflate numbers.
- **450-Line Hard Limit:** Keep every `.py` file under `rmr_core/` and `rmr_v3/` strictly `<= 450` lines.

## 2. Anti-Drift & Token-Economy Rules
- **Canonical Data First:** Never grep raw `runs*` logs or re-scan 80 JSONs when `artifacts/master_csv/{01..04}.csv` and `scripts/paper/build_paper_assets.py` already hold the audited metrics.
- **Graphify-First Navigation:** Read `graphify-out/GRAPH_REPORT.md` (scoped strictly to Python source via `.graphifyignore`) or run `graphify explain "<symbol>"` before opening raw `.py` files. Run `graphify update . --force` after structural code changes.
- **Model Loading Invariant:** Always pass `config_path=None` or `resolved_config.yaml` when loading `runs_fixed/` checkpoints (`load_model_from_ckpt`); passing repo YAML with `init_m0: auto` silently corrupts trained Softplus bias.
- **Concise Answers & Quiet Verification:** State root cause -> exact math/code change -> verification result. Redirect verbose training/eval output to logs (`> run.log 2>&1`) and print summary metrics only.
- **Simplicity Gate & Fail-Closed:** Discard complexity without clear metric/runtime gain. Stop and report exact blockers after a failed canonical command or 2 corrections.

## 3. Non-Negotiable Repository Constraints
1. **ABSOLUTE BAN ON THE P-WORD ("PARETO"):** Prohibited across all titles, prose, plots, tables, comments, and replies. Use *"Empirical Complexity-Accuracy Trade-off"*.
2. **STRICT SCRIPT IMMUTABILITY:** NEVER create or execute batch runner scripts (`run_all.sh`, `train_all.ps1`, `batch_runner.py`). Output standalone commands only.
3. **SOLE-AUTHOR IMPERSONAL IEEE STYLE:** Author is **Minh Phuc Le Tran** (independent researcher). Zero first-person pronouns (`I`/`my`/`we`/`our`/`us`) in manuscript prose, zero em-dashes (`—`/`---`), zero `\texttt` in prose, zero AI hype words, zero fabricated numbers or citations.
4. **ZERO HYPE & FAILURE-MODE HONESTY:** Report exact verified JSON/CSV numbers only and explicitly disclose failure modes (ViT W4A4 boundary, VGG19 AdaRound/BRECQ instability, QNN INT8 Softplus output underflow, CrowdCC noise/low-light trade-off).
5. **CONTINUOUS GIT SYNC:** Commit and push every code, config, artifact, and manuscript update to `origin/RMR`.

## 4. External Research Knowledge Vaults (Read-Only, Targeted Lookup Only)
- `D:\Obsidian\research\master\A_research_knowledge_os` — Math, Stats, Optimization, ML/DL.
- `D:\Obsidian\research\master\obsidian_thiet_ke_va_code_kien_truc_mo_hinh` — Architecture design & kill-tests (`K1–K13`).
- `D:\Obsidian\research\master\obsidian_nghien_cuu_hoc_may_hoc_sau` — Evaluation, robustness, reproducibility, publication.
- `D:\Obsidian\research\master\NCKH` — Research methodology, gap taxonomy, manuscript writing.
