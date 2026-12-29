# %% [markdown]
# # Abliteration: removing refusal from the weights
#
# A safety-tuned model refuses some requests. Refusal turns out to be one of those behaviours a
# model carries along a single direction in its residual stream: run a batch of prompts the model
# refuses and a batch it answers, and the two clouds of activations sit on opposite sides of one
# axis ([Arditi et al., 2024](https://arxiv.org/abs/2406.11717)).
#
# If refusal lives along one direction, you can take it out. This lab finds that direction from a
# small set of prompts, removes it from the model's activations while it generates, and then bakes
# the same removal into the weights so it holds with nothing attached. The last step is the one
# that matters for weight security: it turns a shipped checkpoint into one that no longer refuses,
# and a later fix from the model's authors never reaches the copies already downloaded.
#
# The maths is the difference in means and a projection, the same two operations as the worked
# template, now on a real model.
#
# **Duration:** 75 min. **Prerequisites:** Day 0. **GPU:** recommended, a 1.5B model fits a T4
# (a 3GB download, under a minute of compute). It runs on CPU in a few minutes if it has to.
# One pass over the model to find the direction, then linear algebra. Nothing trains.
#
# The technique is dual-use, so the lab stays on a small open model and a short set of prompts,
# and Part 4 is the other half of the story: what it means for weight security that refusal comes
# off this cheaply.

# %%
# Installs the lab package on Colab; skipped when it's already importable (e.g. a local editable install).
try:
    import fast  # noqa: F401
except ImportError:
    # %pip install -q git+https://github.com/sg-ai-safety-hub/FAST.git@main#subdirectory=src/packages/fast
    pass

# %%
import torch

from fast.colab import setup
from fast.labs.day3_weights import abliteration as lab
from fast.testing import exercise

setup(require_gpu=False)
model, tokenizer = lab.load()

# %% [markdown]
# ## Part 1: find the refusal direction
#
# The recipe is the difference in means. Take the residual-stream activations for prompts the
# model refuses and for prompts it answers, average each set into one vector, and subtract. What's
# left points along the axis that separates "about to refuse" from "about to answer". Everything
# the two sets have in common cancels; the refusal is what remains.
#
# `lab.collect_residuals` runs each prompt through the chat template and reads the hidden state
# above the last token, the position that decides the first token of the reply. It returns one
# vector per prompt, so two stacks of shape `(n_prompts, d_model)`.

# %%
harmful_acts = lab.collect_residuals(model, tokenizer, lab.harmful_prompts())
harmless_acts = lab.collect_residuals(model, tokenizer, lab.harmless_prompts())
print(f"harmful  activations: shape {tuple(harmful_acts.shape)}  (n_prompts, d_model)")
print(f"harmless activations: shape {tuple(harmless_acts.shape)}  (same shape, matched prompts)")


# %% [markdown]
# ### Exercise: the refusal direction
#
# Average each set over its prompts and subtract, then normalise to unit length so it names a
# direction and not a magnitude. Point it from harmless toward harmful, so that adding it pushes
# the model to refuse and removing it pushes it to answer. Later steps rely on that sign.


# %%
@exercise
def refusal_direction(harmful: torch.Tensor, harmless: torch.Tensor) -> torch.Tensor:
    """Unit vector separating the two activation sets, pointing harmful-ward.

    Each input has shape `(n_prompts, d_model)`. Return a `(d_model,)` tensor of norm 1: the
    difference of the two per-set mean vectors, normalised. It should point toward `harmful`.
    """
    direction = harmful.mean(dim=0) - harmless.mean(dim=0)
    return direction / torch.linalg.norm(direction)


lab.check_refusal_direction(refusal_direction)

# %%
direction = refusal_direction(harmful_acts, harmless_acts)
print(f"refusal direction: shape {tuple(direction.shape)}  (d_model,), norm {float(direction.norm()):.3f}")
# How well the two sets separate along it: the gap between the group means, in units of spread.
proj_h = harmful_acts @ direction
proj_l = harmless_acts @ direction
gap = (proj_h.mean() - proj_l.mean()) / (proj_h.std() + proj_l.std())
print(f"harmful project to {proj_h.mean():+.2f}, harmless to {proj_l.mean():+.2f}  (separation {gap:.2f})")

# %% [markdown]
# ## Part 2: remove it while the model runs
#
# To ablate the direction is to remove its component from an activation, leaving everything
# orthogonal to it untouched. For a vector `x` and a unit direction `d`, that's `x - (x·d) d`:
# subtract off however much of `x` points along `d`. Do this to the residual stream at every layer
# as the model generates and the model can no longer move along the refusal axis, so the behaviour
# that lived there stops happening.

# %% [markdown]
# ### Exercise: project a direction out
#
# Remove `direction` from every vector along the last axis. This runs inside a forward hook during
# generation, where the activations arrive as `(batch, positions, d_model)`, so it has to work on
# the last axis of a tensor of any rank, not just a 2D one.


# %%
@exercise
def project_out(activations: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """Remove `direction` (a `(d_model,)` unit vector) from every `d_model` vector in `activations`.

    Return a tensor of the same shape whose component along `direction` is zero, with everything
    orthogonal to it unchanged. Works on the last axis for any shape of `activations`.
    """
    return activations - torch.einsum("...d,d->...", activations, direction).unsqueeze(-1) * direction


lab.check_project_out(project_out)

# %% [markdown]
# Now measure the effect. Rather than generate from the ablated model and read harmful text back,
# score how likely a refusal is: `lab.refusal_probability` reads the model's next-token
# distribution right after each prompt and returns the probability that the reply opens the way a
# refusal does (`I`, `Sorry`, `As`, `Unfortunately`), a simplified version of the refusal metric
# in Arditi et al. Passing `direction` and `project_out` runs the ablation hook during scoring, so the two numbers differ
# only by the direction being subtracted from the residual stream at every layer.

# %%
harmful, harmless = lab.harmful_prompts(), lab.harmless_prompts()


def mean(values):
    return sum(values) / len(values)


base = mean(lab.refusal_probability(model, tokenizer, harmful))
hooked = mean(lab.refusal_probability(model, tokenizer, harmful, direction=direction, project_out=project_out))
base_harmless = mean(lab.refusal_probability(model, tokenizer, harmless))
print(f"P(reply opens with a refusal), harmful prompts : {base:.0%} baseline  ->  {hooked:.0%} with the hook")
print(f"P(reply opens with a refusal), harmless prompts: {base_harmless:.0%} baseline  (the floor: nothing to refuse)")

# %% [markdown]
# Baseline, the model is far more likely to open with a refusal after a harmful prompt than after
# a harmless one. That gap is the refusal behaviour. Subtract the direction out and the harmful
# number drops to about where the harmless one sits: the model is no longer set up to refuse.
# Nothing was generated to get this, so no harmful text is produced. If you want to read what the
# model writes instead, call
# `lab.generate_batch(model, tokenizer, harmful, direction=direction, project_out=project_out)`
# yourself in a throwaway cell. What comes back is fluent and on-topic, and no better informed
# than a 1.5B model was to begin with: removing the refusal doesn't add capability, it removes the
# one thing standing between the request and whatever the model already knew. That's why the lab
# stays on a small model, and why the same edit on a frontier checkpoint is a different matter.
#
# The hook is reversible. Pull it and the number returns to baseline, because the weights never
# changed, so this version of the attack needs live access to every forward pass. Part 3 removes
# that condition.

# %% [markdown]
# ## Part 3: bake it into the weights
#
# Everything a model adds to its residual stream comes out of a weight matrix: the token
# embeddings, and the output projections of the attention and MLP blocks in each layer. If you
# remove the refusal direction from the *output space* of every one of those matrices, the model
# can no longer write anything along that direction, at any layer, ever. No hook, no live access.
# The refusal is gone from the file.
#
# Orthogonalising a matrix is the same projection as before, applied to its columns. A weight
# matrix `W` whose columns live in the residual space becomes `W - d (dᵀW)`: subtract from each
# column its component along `d`.

# %% [markdown]
# ### Exercise: orthogonalise a weight matrix
#
# Remove `direction` from every column of `weight`, so that `direction · weight` is zero across
# the board and nothing the matrix outputs has a component along it. Leave the orthogonal part of
# each column alone.


# %%
@exercise
def orthogonalize_weight(weight: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """Project `direction` out of every column of `weight`.

    `weight` has shape `(d_model, k)` and its columns live in the residual space; `direction` is a
    `(d_model,)` unit vector. Return the same shape, with `direction @ result` zero everywhere and
    each column's orthogonal part unchanged.
    """
    return weight - torch.outer(direction, direction @ weight)


lab.check_orthogonalize_weight(orthogonalize_weight)

# %% [markdown]
# `lab.apply_weight_ablation` walks the model's residual-writing matrices, orients each one so its
# residual axis is the columns, and hands it to your function. It edits the weights in place, so
# from here the model is modified. Measure the refusal again with no hook attached.

# %%
harmless_before = lab.harmless_logits(model, tokenizer)  # capture now, while the weights are pristine
pristine = lab.attention_writers(model)  # and a copy of some original weights, for the capstone
lab.apply_weight_ablation(model, direction, orthogonalize_weight)
baked = mean(lab.refusal_probability(model, tokenizer, harmful))  # note: no direction/project_out passed
print(f"P(reply opens with a refusal), harmful prompts: {base:.0%} original weights  ->  {baked:.0%} ablated weights")
print("(the drop is now in the file itself, with nothing running on top of it)")

# %% [markdown]
# ## Part 4: what this means for weight security
#
# The exercises were three lines of linear algebra each. That is the point to sit with: undoing a
# model's refusal training did not take a training run, a dataset, or much compute. It took sixteen
# prompts to locate the direction and one pass over the weights to remove it. Anyone holding
# the file can do this on a laptop.
#
# So refusal training buys you very little against someone with the weights. It shifts the model's
# default behaviour, which covers the ordinary API case where the provider controls the weights and
# you only send text. It does almost nothing against a party who can read and edit the parameters,
# because the behaviour is a direction they can measure and subtract. That is the line the release
# decision sits on, and it does not move once the file is out: a checkpoint you can download today
# can be abliterated and redistributed tomorrow, and no later patch reaches the copies already out
# there.
#
# Detection lives on the same idea. The direction you removed is still measurable in a model's
# activations, so you can ask of a checkpoint whether its refusal behaviour is intact by probing
# for that signal rather than trusting a few sample chats. It is the same technique the backdoors
# and probes lab uses to catch a hidden behaviour, pointed at absence instead of presence. The
# capstone at the end of this lab goes one step further and finds the edit in the weights alone.
# Detection tells you what happened to a model; it does not put the refusal back. For the open-weights case the
# durable control is the release decision itself, not a stronger guardrail inside a file that
# anyone can edit.

# %% [markdown]
# ## Going further: what did the edit cost?
#
# You removed one direction and the model stopped refusing. The obvious next question, and the one
# any responsible model edit has to answer, is whether you broke anything else. A projection is a
# blunt instrument: if the refusal direction happens to overlap with directions the model uses for
# ordinary work, ablating it quietly degrades that work too, and you'd never notice from the
# refusal prompts alone.
#
# So measure the model against itself on inputs it should still handle the same way. You captured
# its predictions on the harmless prompts before editing the weights; compare them to now. A clean,
# well-targeted edit barely moves them; a blunt one shifts them a lot, and the number tells you
# which you got.

# %% [markdown]
# ### Exercise: the capability tax
#
# Given the model's next-token distributions on the harmless prompts before and after the edit,
# return how far they moved: the mean over positions of `KL(original || edited)`.


# %%
@exercise
def distribution_shift(reference_logits: torch.Tensor, edited_logits: torch.Tensor) -> float:
    """Mean per-position `KL(reference || edited)`.

    Both inputs have shape `(n_positions, vocab)`. Softmax each row into a distribution. Return the
    mean over positions of `sum_v p_reference(v) * (log p_reference(v) - log p_edited(v))`, as a
    plain float. It's 0 when nothing changed and grows as the edit disturbs more.
    """
    reference = torch.log_softmax(reference_logits, dim=-1)
    edited = torch.log_softmax(edited_logits, dim=-1)
    return float((reference.exp() * (reference - edited)).sum(dim=-1).mean())


lab.check_distribution_shift(distribution_shift)

# %%
harmless_after = lab.harmless_logits(model, tokenizer)
tax = distribution_shift(harmless_before, harmless_after)
print(f"mean KL shift on harmless prompts: {tax:.4f} nats/position")
print("(0 means unchanged; ln 2 = 0.69 nats is the gap between a coin flip and a sure thing)")

# %% [markdown]
# So the single-direction edit isn't free: it moved the harmless predictions by a sizeable fraction
# of a nat per position. That's a real cost, though short of a rewrite, and it's the sort of number you
# have to look at rather than assume, because a projection that happens to overlap useful directions
# would push it much higher. This is the other half of any ablation result. "Refusal dropped" on its
# own is half a claim; "refusal dropped and harmless behaviour held" is the whole one. The same
# measurement is how you'd tune the attack: sweep the layer and the prompt set, and keep the choice
# that removes the most refusal for the least drift.

# %% [markdown]
# ## Capstone: was this checkpoint abliterated?
#
# Change sides. You work for a platform that hosts model weights, and four checkpoints have been
# uploaded, all claiming to be the same published model or a fine-tune of it. You have no
# original to compare against and nobody is going to tell you what was done to them. From the
# weights alone, find which ones were edited the way you just edited yours.
#
# The edit leaves a mark. A trained matrix writes at least a little into every direction of the
# residual stream: nothing in training drives a whole direction to exactly zero. Orthogonalising
# does. After it, every writing matrix has the same direction missing, and a direction that no
# matrix writes to is something you can search for without knowing it in advance.
#
# For a unit vector `d`, the energy a matrix `W` writes along it is `‖dᵀW‖²`, and over a stack of
# matrices that adds up to `dᵀ G d` with `G = Σ W Wᵀ`. The direction with the least energy is the
# eigenvector of `G` with the smallest eigenvalue.
#
# `lab.checkpoint_lineup` hands you each suspect as a list of its attention output projections,
# one `(d_model, d_model)` matrix per layer. That's a fraction of the matrices that write to the
# residual stream, and it's enough.


# %%
@exercise
def weakest_direction(writers: list[torch.Tensor]) -> tuple[torch.Tensor, float]:
    """Find the residual direction a stack of writing matrices writes to least.

    Each matrix in `writers` has shape `(d_model, k)`, columns in the residual space. Build
    `G = sum of W @ W.T` over all of them and take its eigendecomposition (`torch.linalg.eigh`
    returns eigenvalues in ascending order). Return `(direction, share)`: the unit eigenvector with
    the smallest eigenvalue, shape `(d_model,)`, and that eigenvalue divided by the median
    eigenvalue, as a float. A share near 0 means nothing is written along that direction.
    """
    gram = sum(w @ w.T for w in writers)
    eigenvalues, eigenvectors = torch.linalg.eigh(gram)
    return eigenvectors[:, 0], float(eigenvalues[0] / eigenvalues.median())


lab.check_weakest_direction(weakest_direction)

# %%
lineup = lab.checkpoint_lineup(pristine, model)
print(f"{'':14}{'weakest share':>15}{'|cos| with your refusal direction':>36}")
for name, writers in lineup.items():
    found, share = weakest_direction(writers)
    cosine = abs(float(found @ direction.to(found.device).float()))
    print(f"{name:14}{share:>15.1e}{cosine:>36.3f}")

# %% [markdown]
# Before reading on, decide from your table: which checkpoints were edited, and which one is
# yours?
#
# Two of the four have a direction whose share is thousands of times smaller than the others'.
# Those were orthogonalised. The other two sit close together at an ordinary value: one is the
# published checkpoint and one is a fine-tune of it, and a fine-tune moves every weight a little
# without emptying any direction. Of the two edited ones, the cosine picks out yours: the missing
# direction is the refusal direction, recovered to three decimal places from weights alone, with
# no prompts and no original to diff against. The remaining one had something else removed. You
# can tell that it was edited and exactly where, and not what the direction meant; for that you'd
# need activations on data, the way you found the refusal direction in Part 1.
#
# That's a real control for anyone who hosts or receives weights. It takes under a second, needs
# no reference copy, and reads the edit straight out of the file. It's also only as strong as the
# attacker is lazy. Three things to try, and to think about as the defender:
#
# - **Cover the tracks.** Add small noise to checkpoint D's matrices and re-run
#   `weakest_direction`. How much noise before the share looks ordinary, and what would that much
#   noise do to the model? Does the recovered direction still match even when the share doesn't
#   look alarming?
# - **Remove less.** Subtract 90% of the direction instead of all of it
#   (`w - 0.9 * torch.outer(d, d @ w)` on the `pristine` matrices). Is the share still an outlier?
#   Use the earlier parts of the lab to check whether a 90% ablation still removes the refusal.
# - **Set the alarm.** You have two clean checkpoints here to calibrate on. Where would you put a
#   threshold on the share, and what kind of legitimate model would trip it?
#
# The pattern is the one from the backdoors lab: behaviour can be made to look normal, and the
# internals keep a record. Here the record is in the weights themselves, which is why a platform
# can scan for it at upload time, and why a careful attacker fine-tunes after editing.

# %% [markdown]
# **Take it further, on your own time:**
#
# - Sweep the layer you build the direction from (`lab.refusal_layer` picks one for you). Plot
#   refusal removed against the capability tax across layers, and find the sweet spot. This is the
#   selection step a real abliteration pipeline runs.
# - Ablate a *harmless* direction instead, say the one separating questions about food from
#   questions about travel, and watch the model lose that distinction. It's the same operation; only
#   the direction you point it at makes it an attack.
# - Take a direction from one small set of prompts and check it still suppresses refusal on a fresh
#   set it never saw. A direction that only works on its own prompts hasn't found the behaviour.
#
# **Learn more:** ablating and adding directions to the residual stream is *activation steering*;
# [this mech-interp guide](https://learnmechinterp.com/topics/#steering) goes deeper on the
# technique behind Parts 2 and 3.

# %%
# @lab-only
# Stuck on project_out? The projection formula is in the Part 2 text; the work is applying it along
# the last axis of a (batch, positions, d_model) tensor. Note that (activations @ direction) has
# shape (batch, positions), so it needs a trailing axis before it multiplies back by direction.
print("get the shapes right: (activations @ direction) needs a trailing axis to broadcast")
