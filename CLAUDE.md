# Terrain path diffusion

Data pipeline for a diffusion path planner on a small kart: real terrain becomes a classified height map with the kart's own traversability rules, and the maps are used to plan training routes.

## Documents

- [implementation.md](implementation.md): what each module does and its config keys. Read it first, and read the relevant section before changing any code in `terrainpath/`, `scripts/` or `configs/`. Update it in the same piece of work whenever module behavior, function signatures or config keys change; if it disagrees with the code, fix implementation.md.
- [progress.md](progress.md): the roadmap, design decisions, findings and open questions. It is written for the user to read, so read it for project context when a task touches design or direction.
- [ASSUMPTIONS.md](ASSUMPTIONS.md): every choice made where the spec was silent.
- [TERRAIN_DATA.md](TERRAIN_DATA.md): where the terrain data is on disk, the places fetched, and the hyperparameters in use.

## Keep progress.md current

Whenever something changes, update progress.md in the same piece of work, without being asked. That covers:

- a decision made, by the user or with the instructor: add a row to the decision log, and mark rows it replaces;
- a change to the pipeline: update the flowchart and the step table under it;
- a finding from a run that bears on the design: add it to the findings, with the numbers;
- an open question answered or a new one raised: update the open-questions table;
- a phase started or finished: update the roadmap table.

If progress.md disagrees with the code or the data on disk, fix progress.md. Bump its revision line with the date and one phrase on what changed. Keep TERRAIN_DATA.md current the same way when places, folders or hyperparameters change.

## Working here

- Run everything with `uv run ...` from this folder (add `$HOME/.local/bin` to PATH if `uv` is not found).
- `sites/` and `data/` are git-ignored. `sites/` holds downloaded inputs; do not edit them.
- Only `scripts/fetch_3dep.py`, `scripts/build_places.py` `scripts/run_vlm.py` and `scripts/run_vlm_batch.py`, which runs it per window (the VLM call, with the OpenAI key in the git-ignored `.env`) use the network. The pipeline itself never does. Never print or write the key.
- Tests: `uv run pytest`.
