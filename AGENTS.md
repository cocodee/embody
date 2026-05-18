# Repository Guidelines

## Project Structure & Module Organization

This repository is an educational collection of embodied intelligence algorithm notes and runnable demos. Each topic lives in its own directory:

- `vit/`, `flow_matching/`, `vla_architecture/`, `diffusion_policy/`, etc.: one algorithm per folder.
- `README.md` inside each folder: Chinese teaching material, concepts, and usage notes.
- `*_demo.py` inside each folder: small runnable Python example for that topic.
- `embodied_vla_learning_roadmap.md`: high-level learning roadmap.
- `environment.yml`: conda environment definition for running demos.

There is no separate test or asset directory yet. If tests are added, place them under `tests/` and mirror topic names where useful.

## Build, Test, and Development Commands

Create or update the conda environment:

```bash
conda env create -f environment.yml
conda activate embody
```

Run an individual demo:

```bash
python flow_matching/flow_matching_demo.py
python vla_architecture/vla_architecture_demo.py
```

Run without activating the environment:

```bash
conda run -n embody python action_tokenization/action_tokenization_demo.py
```

Check Python syntax for all demos:

```bash
conda run -n embody python -m py_compile */*_demo.py
```

## Coding Style & Naming Conventions

Use Python 3.11-compatible code. Keep examples small, readable, and dependency-light; prefer the standard library unless a topic genuinely needs a framework such as PyTorch. Use 4-space indentation, descriptive function names, and type hints for public helper functions where practical.

Directory names should be lowercase snake_case, for example `robot_data_pipeline/`. Demo files should follow `<topic>_demo.py`. Keep Markdown explanations concise, structured, and focused on embodied intelligence applications.

## Testing Guidelines

No formal test framework is configured. For now, every demo should be executable from the repository root and should produce clear terminal output. Before submitting changes, run:

```bash
conda run -n embody python -m py_compile */*_demo.py
```

For new algorithm folders, manually run the new demo and include the command in the README.

## Commit & Pull Request Guidelines

This workspace does not currently expose git history, so no existing commit convention can be inferred. Use concise imperative commit messages, such as `Add diffusion policy demo` or `Update VLA roadmap`.

Pull requests should include a short summary, changed folders, commands run, and any limitations. If a demo requires new dependencies, update `environment.yml` and explain why the dependency is necessary.

## Agent-Specific Instructions

When adding a new topic, create both `README.md` and a runnable `*_demo.py`. Keep examples educational rather than production-sized. Do not remove or rewrite existing learning material unless the change directly improves correctness or clarity.
