# FAST: Frontier AI Security Training

Course materials for [FAST](https://www.securefast.ai/), run by SASH (Singapore AI Safety Hub).
Technical track, 28 September to 2 October 2026, Singapore.

Five days on attacking and defending frontier models, agents, and the systems around them. The
labs, their solutions, and the utilities behind them are all here, public and reusable.

## Start here

Do [`day0-setup/`](src/day0-setup/) before Day 1, not on Wednesday morning. It takes two minutes
and confirms your Colab account works. Doing it early is the whole point of it.

## The week

| Day | | |
| --- | --- | --- |
| 0 | [Setup & Environment](src/day0-setup/) | Colab, GPU, smoke test |
| 1 | [AI Models](src/day1-models/) | Output distributions, instruction hierarchies |
| 2 | [Control](src/day2-control/) | Harm classifier lab, control hackathon |
| 3 | [Open Weight Security](src/day3-weights/) | Abliteration, backdoors, distillation |
| 4 | [Verification](src/day4-verification/) | Auditing a claim about a computation you didn't run |

The programme itself runs five days; this repo holds the hands-on material: the labs and the
control hackathon. Each day's README lists that day in running order.

## Labs

Labs run in Google Colab on the account you were issued. Open `lab.ipynb` in any lab directory
and run the first cell. It installs everything, so there's nothing to set up locally.

Labs check themselves. After each function you write, a cell tells you whether it's right:

```python
lab.check_next_token_probs(next_token_probs)
# ✅ next_token_probs: 6 checks passed
```

A failing check says what it expected and what it saw, so you can usually fix it without waiting
for an instructor.

### How to work through a lab

The labs are there to ground the week's concepts. The point is a better picture of how these systems
fail and what that means for risks.

1. **Read the text.** The prose between the cells is also the lab, and the code is there to back
   it up. If you skip to the exercises you'll pass the checks but may miss the point.
2. **Go top to bottom.** Later parts lean on earlier ones, in the code and in the argument.
   Cherry-picking may cost more time than it saves.
3. **Write the exercises yourself first.** The docstring says what the function must do, and the
   check says what's wrong with your attempt. Ignore Colab's AI code suggestions while you do.
4. **If you don't understand what's being asked, ask an AI assistant to explain it.** Paste the
   docstring and the check's message, and ask what the exercise wants or what a concept means. Ask
   for the explanation, not the code.
5. **If you're stuck, take a hint.** Most labs have a "Stuck on…?" cell at the bottom. After that,
   ask the assistant (or an instructor) for a hint, and try again.
6. **Stop at 30 minutes on one exercise.** That is a ceiling, not a target. Past it you're losing
   the rest of the lab: get an instructor, open the solution, or ask the assistant for the answer
   with a full explanation. Then read it until you could have written it.

Every lab has a `solution.ipynb` next to it. Solutions keep their saved outputs, so you can read one
without a GPU, and they're yours to review after the week. Nobody is graded, and finishing every exercise
is not the goal. If the concepts clicked for you, that's all you need. Some labs end on a capstone: a
larger open problem with a target to reach, for when the checked exercises are done and you have time left.

## Working on this repo

Notebooks are generated, not written by hand. Each lab is authored once as a jupytext
percent-format `.py` file, and `tools/build_labs.py` renders `lab.ipynb` and `solution.ipynb`
from it, so the two can't drift. Edit the `.py`, never the `.ipynb`.

```sh
uv venv
uv pip install -e "src/packages/fast[dev]" --extra-index-url https://download.pytorch.org/whl/cpu
uv run pre-commit install                 # enable the local commit checks
uv run python tools/build_labs.py         # rebuild notebooks
uv run python tools/build_labs.py --check # check nothing is stale
uv run python tools/run_notebooks.py      # solutions must pass, lab.ipynb must fail its checks
uv run python tools/save_outputs.py src/<day>/<lab>/solution.ipynb  # real models, outputs saved
AWS_PROFILE=... AWS_REGION=... tools/gpu_check.sh  # everything on a rented T4 in Colab's GPU image
```

Before each commit, the hooks run ruff and the notebook sync check on what you're committing.
The full notebook execution is CI's job, since it downloads models and takes minutes.

Shared helpers, fixtures, and checks live in [`src/packages/fast/`](src/packages/fast/) and
install into Colab straight from this repo. [`src/examples/template/`](src/examples/template/) is
a worked example of every lab mechanism; copy it to start a new one. CI runs lint, the staleness
check, and every notebook on each push, and a weekly job runs the notebooks inside Google's
published Colab runtime image to catch drift in what Colab preinstalls. See [CLAUDE.md](CLAUDE.md) for conventions.

## Licence

Course content (prose, exercises, worksheets, slides) under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); code under MIT. See [LICENSE](LICENSE).
