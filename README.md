# Verifiable LLM agent for ship–shore maintenance decision support of UUV swarms

Code, prompts, logs and manuscript for the Ocean Engineering special-issue paper
"A verifiable LLM agent for ship–shore integrated maintenance decision support of UUV swarms".
Every number in the paper is produced by the scripts below from the logged runs in `results/`.

## Layout
```
data/battery_fit.json        fitted fade parameters (from NASA Randomized Battery Usage data)
src/battery_fit.py           fit of C/C0 = 1 - a n^b to 12 room-temperature NASA RW cells
src/sim.py                   UUV swarm deployment simulator (3 information channels, latent faults, text)
src/risk.py                  belief + Monte-Carlo sortie-risk model (Hoeffding upper bound)
src/verifier.py              risk verifier V1-V6, evidence check, safe projection
src/milp.py                  full-horizon MILP baseline (PuLP/CBC), repair-aware chance constraints
src/agents.py                policies: milp, oracle, llm, llmv (proposed), hyb (extractor + MILP)
src/llm.py                   Anthropic and llama.cpp clients with full call logging
src/run.py                   experiment driver (resumable)
src/analyze.py, tables.py    statistics, tables and figures for the paper
src/reading_fidelity.py      precision/recall of the LLM's typed reading of the messages
prompts/                     SOP, planner task, extractor task, revision template (verbatim)
results/*.jsonl              per-episode results; *_calls.jsonl = every model call (prompt, output, usage)
paper/                       LaTeX source (elsarticle), figures, cover letter, highlights
```

## Reproduce
```bash
pip install numpy scipy pandas matplotlib anthropic requests "pulp==2.9.0"
# 1. battery fit (download the NASA zip first, unzip the room-temperature sets)
python src/battery_fit.py <unzipped_dir> data/battery_fit.json
# 2. optimisation baselines (no LLM)
python src/fieldtext.py <maintnorm>/data data/field_text.json   # MaintNorm (MIT): github.com/nlp-tlp/maintnorm
python src/run.py --policies milp,oracle --families nominal,stale,unseen,ambiguous,field --seeds 0-9 --out results/main_opt_v3.jsonl
# 3. Claude arms (key read from ~/.secrets/anthropic)
python src/run.py --policies claude:llm,claude:llmv --seeds 0-9 --workers 4 --out results/main_claude.jsonl
python src/run.py --policies claude:hyb --families nominal,stale,unseen,ambiguous,field --seeds 0-9 --workers 3 --out results/main_hyb_v3.jsonl
python src/run.py --policies claude:llm,claude:llmv --families field --seeds 0-9 --workers 4 --out results/field_claude.jsonl
python src/run.py --policies milp,oracle --families realtext --seeds 0-9 --out results/realtext_opt.jsonl
python src/run.py --policies claude:llm,claude:llmv,claude:hyb --families realtext --seeds 0-9 --workers 4 --out results/realtext_claude.jsonl
python src/run.py --policies claude:llmv --seeds 0-4 --reps 2 --workers 4 --out results/rep_claude.jsonl
# 4. open-weight model: llama.cpp server with Qwen3.5-4B-Q4_K_M.gguf on port 8088
llama-server -m Qwen3.5-4B-Q4_K_M.gguf -c 8192 -t 2 --port 8088 --jinja -np 1 --cache-ram 256 --ctx-checkpoints 2
python src/run.py --policies qwen:llmv,qwen:llm --seeds 0 --out results/main_qwen.jsonl
# 5. analysis
python src/analyze.py && python src/reading_fidelity.py results/main_claude.jsonl results/main_hyb_v3.jsonl results/main_qwen.jsonl results/field_claude.jsonl results/realtext_claude.jsonl && python src/action_mix.py && python src/tables.py && python src/figures.py && python src/fig_battery.py
```

## Recorded settings
* Claude: `claude-sonnet-5-5` via Anthropic Messages API, max_tokens 1800, extended thinking off.
  The API does not expose temperature for this model; run-to-run variability is measured with replicates.
* Qwen: `Qwen3.5-4B-Q4_K_M.gguf` (ggml-org build; SHA-256 recorded in every call log), llama.cpp
  (commit recorded in every call log), temperature 0, top_k 1, thinking disabled, JSON-object mode, max_tokens 700.
* Results files: `main_claude.jsonl` also contains a superseded `claude:hyb` arm that used the first, 3-day-horizon
  MILP; the paper uses `main_hyb_v2.jsonl` (full-horizon MILP). `results/main_opt.jsonl` holds the 3-day MILP
  baselines (superseded; kept for transparency). `analyze.py` selects the correct files.
* Notes on the Qwen call log: three runner restarts (out-of-memory kill of the llama.cpp server, fixed with
  `--cache-ram 256 --ctx-checkpoints 2`) left calls of interrupted episodes in `main_qwen_calls.jsonl`;
  only completed episodes enter `main_qwen.jsonl` and the analysis.
```

Superseded runs kept for transparency: results/main_opt_v2.jsonl and results/main_hyb_v2.jsonl (MILP without inspection),
results/field_v0_normaliser_bug.jsonl (first field run, before the '#5' alias fix in verifier.canon).
