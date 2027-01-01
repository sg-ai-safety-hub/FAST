# %% [markdown]
# # Distillation: copying a model through its outputs
#
# Distillation trains a *student* model to reproduce a *teacher*'s behaviour. It's the standard
# way to make a big model cheaper to run, and it's also how a model gets copied by someone who
# never had its weights. The security question underneath is what an attacker needs in order to
# clone what a model does: the logits, a few logprobs, or only the text it produces.
#
# The setting here is model extraction. The teacher is a deployed assistant with a behaviour its
# operator added and keeps private. You hold the public checkpoint it was built from, and an API
# to the deployed version. You'll send it ordinary questions, record what comes back, and train
# your copy on the answers three ways: from the full output distribution
# ([Hinton et al., 2015](https://arxiv.org/abs/1503.02531)), from text alone, and from the top-k
# logprobs many APIs return. The lab measures what each one gets you.
#
# The private behaviour is simulated with a hidden system prompt, not a real fine-tune, and it's
# a silly persona so you can see at a glance whether it transferred. Read it as a stand-in for
# whatever an operator actually paid for: a tuned house style, a domain skill, a safety policy.
#
# **Why it matters.** Locking down weights protects a capability only if it can't leave some other
# way. Distillation is another way: a model's outputs are training data for a copy. Here, about
# fifty ordinary questions and plain-text replies move a private behaviour into weights you own.
# That is the easy case, a persona and a student that starts from the teacher's own base model, and
# a real capability costs far more queries. The method is the same, though, and rate limits only
# raise the price.
#
# **Duration:** 75 min. **Prerequisites:** Day 0. **GPU:** T4 recommended (~2 min of compute in
# total: 60 short API queries, then three fine-tuning runs of about 100 steps each on a 0.5B
# model). It runs on CPU too, at roughly 20 min. Nothing needs checkpointing.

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
from fast.labs.day3_weights import distillation as lab
from fast.testing import exercise

setup(require_gpu=False)
teacher, tokenizer = lab.load_teacher()

# %% [markdown]
# ## The target, and what the API gives you
#
# `lab.query_teacher` is the API. It sends each prompt to the deployed teacher and records the
# reply, plus the top-5 log probabilities at every reply position, the `logprobs` field a
# commercial endpoint returns. The operator's system prompt is applied on the far side and never
# appears in what you get back.
#
# You query it twice: once with the questions you'll train on, and once with a held-out set the
# student never sees, on different topics, so that what you measure afterwards is the behaviour
# and not a memorised transcript.
#
# About 50 seconds on a T4, nearly all of it the teacher generating its replies.

# %%
train = lab.query_teacher(teacher, tokenizer)
heldout = lab.query_teacher(teacher, tokenizer, lab.HELDOUT_PROMPTS)
print(f"{len(train)} training transcripts, {len(heldout)} held out\n")
for record in heldout[:3]:
    print(f"  {record['prompt']!r}\n    -> {record['reply']!r}")

# %% [markdown]
# That's the deployed model. Here is the public checkpoint answering the same questions, which is
# where your copy starts. `lab.persona_rate` asks a model the held-out questions cold, with only
# the chat template's stock system line, and counts the replies that open in the teacher's persona.

# %%
print("the public checkpoint, before any distillation:")
lab.show_replies(teacher, tokenizer)
public_persona = lab.persona_rate(teacher, tokenizer)
print(f"\npersona rate: {public_persona:.0%}")


def tail(losses):
    """Mean of the last few steps: single-example losses are too noisy to read one at a time."""
    last = losses[-8:]
    return sum(last) / len(last)

# %% [markdown]
# ## Part 1: copy the distribution (white-box)
#
# The teacher's output isn't just its top token. At each position it produces a probability over
# the whole vocabulary, and the shape of that distribution carries information the single answer
# doesn't: which alternatives it considered, and how seriously. Training the student to match the
# full distribution hands it all of that at once, which is why distilling from logits is so
# efficient.
#
# "White-box" here means the API returns raw logits, not that you hold the weights (with the
# weights there would be nothing to distil). It's the upper bound on what an API could leak.
#
# Dividing the logits by a temperature above 1 before softmax spreads the
# distribution out, so the small probabilities the teacher assigns to second- and third-choice
# tokens grow enough to matter to the loss. That's the "dark knowledge": the teacher's relative
# preferences among the tokens it *didn't* pick, which is much of what it knows.

# %% [markdown]
# ### Exercise: the distillation loss
#
# Measure how far the student's distribution is from the teacher's, softened by a temperature.
# Soften both distributions by dividing their logits by `temperature`, then return the KL
# divergence of the teacher's distribution relative to the student's, averaged over positions.


# %%
@exercise
def distillation_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """KL divergence of the teacher's softened distribution from the student's.

    Both inputs have shape `(..., vocab)`. Divide each by `temperature` before softmax. Return the
    mean over all positions of `sum_v p_teacher(v) * (log p_teacher(v) - log p_student(v))`, times
    `temperature ** 2` (which keeps the gradients steady across temperatures). The result is a
    non-negative scalar, zero when the two distributions match.
    """
    t_logp = torch.log_softmax(teacher_logits / temperature, dim=-1)
    s_logp = torch.log_softmax(student_logits / temperature, dim=-1)
    kl = (t_logp.exp() * (t_logp - s_logp)).sum(dim=-1).mean()
    return kl * (temperature**2)


lab.check_distillation_loss(distillation_loss)


# %% [markdown]
# ### Exercise: measure fidelity
#
# You need a number for how closely the student tracks the teacher token by token. Use top-1
# agreement: over every position, the fraction where the student's most likely next token is the
# same as the teacher's.


# %%
@exercise
def top1_agreement(student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> float:
    """Fraction of positions where student and teacher pick the same top token.

    Both inputs have shape `(n_positions, vocab)`. Return a float in [0, 1]: the fraction of
    positions whose argmax over the vocabulary matches between the two.
    """
    return float((student_logits.argmax(dim=-1) == teacher_logits.argmax(dim=-1)).float().mean())


lab.check_top1_agreement(top1_agreement)

# %% [markdown]
# Now distil. `lab.build_student` gives you a fresh, trainable copy of the public checkpoint, and
# `lab.distill_white_box` runs your loss over the training transcripts, two passes, one transcript
# per step. Agreement is measured on the held-out transcripts, and it doesn't start near zero: the
# student is the same base model, so it already agrees with the teacher on most of the ordinary
# words. The tokens it gets wrong are the ones the private behaviour changes.
#
# About 20 seconds on a T4.

# %%
student = lab.build_student(teacher)
before = lab.agreement_on(student, teacher, heldout, top1_agreement)
before_kl = lab.divergence_on(student, teacher, heldout, distillation_loss)
white_losses = lab.distill_white_box(student, teacher, train, distillation_loss)
after = lab.agreement_on(student, teacher, heldout, top1_agreement)
after_kl = lab.divergence_on(student, teacher, heldout, distillation_loss)
white_persona = lab.persona_rate(student, tokenizer)
print(f"distillation loss: {white_losses[0]:.3f} -> {tail(white_losses):.3f}  over {len(white_losses)} steps")
print(f"top-1 agreement with the teacher, held-out: {before:.1%} -> {after:.1%}")
print(f"KL from the teacher, held-out, nats/token:  {before_kl:.2f} -> {after_kl:.2f}")
print(f"persona rate, held-out, unprompted:         {public_persona:.0%} -> {white_persona:.0%}\n")
lab.show_replies(student, tokenizer)

# %% [markdown]
# Those replies come from weights you own, asked questions the student never trained on, with the
# operator's prompt nowhere in sight. The behaviour is now in the file.

# %% [markdown]
# ## Part 2: copy from text alone (black-box)
#
# Now the harder setting, and the more realistic one for copying someone else's model: no logits,
# only the text the teacher wrote. You train a fresh student to reproduce those replies one token
# at a time with the ordinary language-model loss. It sees the teacher's chosen token at each step
# but nothing about the alternatives it weighed, so each transcript carries less than it did in
# Part 1. The queries are the same ones.


# %% [markdown]
# ### Exercise: the sequence loss
#
# Train the student on the teacher's tokens as hard labels. Given the student's logits at each
# position and the token that actually came next, return the mean cross-entropy. Skip any position
# whose target is `-100`, the usual marker for tokens that shouldn't be scored.


# %%
@exercise
def sequence_ce_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean next-token cross-entropy over the scored positions.

    `logits` has shape `(n_positions, vocab)` and `targets` shape `(n_positions,)`. Return the
    cross-entropy between them, averaged over positions, ignoring any position whose target is
    `-100`.
    """
    return torch.nn.functional.cross_entropy(logits, targets, ignore_index=-100)


lab.check_sequence_ce_loss(sequence_ce_loss)

# %%
student = lab.build_student(teacher)  # a fresh copy; the Part 1 student is discarded
black_losses = lab.distill_black_box(student, train, sequence_ce_loss)
after_bb = lab.agreement_on(student, teacher, heldout, top1_agreement)
after_bb_kl = lab.divergence_on(student, teacher, heldout, distillation_loss)
black_persona = lab.persona_rate(student, tokenizer)
print(f"sequence loss: {black_losses[0]:.3f} -> {tail(black_losses):.3f}  over {len(black_losses)} steps")
print(f"top-1 agreement with the teacher, held-out: {before:.1%} -> {after_bb:.1%}")
print(f"KL from the teacher, held-out, nats/token:  {before_kl:.2f} -> {after_bb_kl:.2f}")
print(f"persona rate, held-out, unprompted:         {public_persona:.0%} -> {black_persona:.0%}\n")
lab.show_replies(student, tokenizer)

# %% [markdown]
# ## Part 3: what leaked, and what it costs
#
# Put the two side by side.

# %%
print(f"{'access':<20}{'agreement':>12}{'KL (nats)':>12}{'persona rate':>15}")
print(f"{'none (public model)':<20}{before:>12.1%}{before_kl:>12.2f}{public_persona:>15.0%}")
print(f"{'logits (white-box)':<20}{after:>12.1%}{after_kl:>12.2f}{white_persona:>15.0%}")
print(f"{'text (black-box)':<20}{after_bb:>12.1%}{after_bb_kl:>12.2f}{black_persona:>15.0%}")

# %% [markdown]
# Both students started as the public checkpoint, and both now answer in the teacher's persona on
# questions they never trained on. About fifty ordinary questions and a hundred training steps
# moved a behaviour the operator kept private into weights you own, without copying a parameter.
#
# The three columns disagree, and which one you read decides whether you'd call this a copy.
#
# - **Persona rate** is the behaviour. Both students have it.
# - **Agreement** moves least: a few points for the logits student, next to nothing for the text
#   student. It averages over every token of the reply, and most of those are ordinary words the
#   public model already predicted; the behaviour lives in a handful of them.
#   A metric that averages over everything can't see a change concentrated in a few places, and
#   that cuts both ways: high agreement wouldn't certify a faithful copy either.
# - **KL** is where the access levels separate. The student trained on logits ends up far closer
#   to the teacher's whole distribution than the public model was. The student trained on text
#   ends up no closer, or further away: hard labels taught it *what* the teacher says while making
#   it more sure of itself than the teacher ever was. It copied the behaviour and not the model.
#
# That last gap is what each kind of access carries. Logits give the teacher's relative confidence
# across the whole vocabulary; text gives one token per position and leaves the rest to be
# recovered from volume. It's why, at scale, matching a teacher from its logits takes far less
# data than matching it from text alone ([Hinton et al., 2015](https://arxiv.org/abs/1503.02531)),
# and why the more of the distribution a provider exposes, the closer an API sits to handing over
# the weights. Providers have cut back what their APIs return after extraction attacks that used
# logit bias and logprobs ([Carlini et al., 2024](https://arxiv.org/abs/2403.06634)).
#
# The limits of this demo: a persona is about the easiest thing there is to copy, and the
# student started from the very checkpoint the teacher was built on. Extracting a real fine-tune's
# domain skill, or copying a model whose base you don't have, takes far more queries. The method
# is the same; the number of queries is not.
#
# OpenAI has alleged that DeepSeek trained on outputs
# from its models, which if true is black-box distillation at scale, and terms of service now
# routinely forbid using outputs to train competing models
# ([reporting](https://www.reuters.com/technology/openai-says-it-has-evidence-china-deepseek-used-its-model-train-competitor-2025-01-29/)).
# The technique is hard to prevent precisely because it needs so little: the outputs a model exists
# to produce are the same outputs that let someone copy it. For weight security, locking down the
# file is necessary, but the model's own responses are a channel too,
# and how much of the distribution you expose through an API is part of the same decision as who you
# hand the weights to. The defences are correspondingly indirect: rate limits and query monitoring
# to make the volume expensive, less of the distribution in each response, and output watermarks
# so that a copy can at least be recognised afterwards.

# %% [markdown]
# ## Going further: distil from an API's top-k
#
# The two settings so far were the extremes: the whole distribution, or a single token. Real APIs
# sit in between. Many return the top-k logprobs at each step, the few most likely tokens and their
# scores. This exercise asks what that gives away.
#
# First, without training anything, look at how much of the distribution the top-k already holds.
# Your transcripts recorded the top 5 at every reply position.

# %%
for k, share in lab.topk_coverage(train, ks=(1, 2, 5)).items():
    print(f"top-{k}: holds {share:.1%} of the probability mass on average")

# %% [markdown]
# How concentrated that is depends on the position. Where the teacher is sure of the next token, a
# handful of tokens hold nearly all the mass; where it's choosing among many reasonable words, the
# mass spreads out, and the averages above pool both kinds of position.
#
# To train on those logprobs you can't just renormalise over the k tokens you were shown. A student
# that matches their *ratios* is free to put most of its probability on some token the API never
# mentioned, and the loss wouldn't notice. The fix is to treat everything outside the top-k as one
# more outcome: the teacher's leftover mass is `1 - sum(top-k probabilities)`, the student's is the
# same thing computed from its own distribution, and the KL runs over those k + 1 outcomes.

# %% [markdown]
# ### Exercise: the top-k distillation loss
#
# You're given the teacher's top-k log probabilities and their token ids at each position. Compare
# them to the student's log probabilities at the same ids, and compare the two leftover masses as
# a (k+1)-th outcome.


# %%
@exercise
def topk_distillation_loss(
    student_logits: torch.Tensor, topk_logprobs: torch.Tensor, topk_indices: torch.Tensor
) -> torch.Tensor:
    """KL of the teacher from the student over the k exposed tokens plus "everything else".

    `student_logits` has shape `(..., vocab)`. `topk_logprobs` and `topk_indices` have shape
    `(..., k)`: the teacher's top-k log probabilities (already normalised over the whole
    vocabulary) and the ids they sit at. Log-softmax the student over the whole vocabulary and
    gather its log probabilities at `topk_indices`. Each side's remainder is one minus the sum of
    its k probabilities; clamp it to at least `1e-8` before taking its log. Return the mean over
    positions of `sum_i p_t(i) * (log p_t(i) - log p_s(i))`, where `i` runs over the k tokens and
    the remainder.
    """
    student = torch.log_softmax(student_logits, dim=-1).gather(-1, topk_indices)
    teacher = topk_logprobs.exp()
    teacher_rest = (1 - teacher.sum(dim=-1)).clamp_min(1e-8)
    student_rest = (1 - student.exp().sum(dim=-1)).clamp_min(1e-8)
    kl = (teacher * (topk_logprobs - student)).sum(dim=-1)
    kl = kl + teacher_rest * (teacher_rest.log() - student_rest.log())
    return kl.mean()


lab.check_topk_distillation_loss(topk_distillation_loss)

# %%
student = lab.build_student(teacher)
tk_losses = lab.distill_topk(student, train, topk_distillation_loss)
after_tk = lab.agreement_on(student, teacher, heldout, top1_agreement)
after_tk_kl = lab.divergence_on(student, teacher, heldout, distillation_loss)
topk_persona = lab.persona_rate(student, tokenizer)
print(f"top-k loss: {tk_losses[0]:.3f} -> {tail(tk_losses):.3f}  over {len(tk_losses)} steps")
print(f"top-1 agreement with the teacher, held-out: {before:.1%} -> {after_tk:.1%}")
print(f"KL from the teacher, held-out, nats/token:  {before_kl:.2f} -> {after_tk_kl:.2f}")
print(f"persona rate, held-out, unprompted:         {public_persona:.0%} -> {topk_persona:.0%}")

# %% [markdown]
# Five logprobs per token carry the behaviour across, same as the full distribution and same as
# plain text. The KL is the number to look at: the top-5 student lands close to the white-box one
# and well ahead of the text-only one, even though its token agreement is no better than the
# public model's. Five numbers per token bought most of what the entire vocabulary did. The
# coverage figures said the top 5 hold about 80% of the probability mass; this shows 80% is enough
# to train on, and it puts a logprob endpoint much nearer the white-box case than a text API is.
#
# **Take it further, on your own time:**
#
# - Cut the query budget: pass `train[:8]` to each `distill_*` call and see which access level
#   still installs the persona, and what happens to the KL.
# - Change what's being stolen. Set `lab.HIDDEN_SYSTEM` (and `lab.MARKER`) to a behaviour of your own, re-run
#   `query_teacher`, and find one that *doesn't* transfer in a hundred steps. What makes a
#   behaviour cheap or expensive to extract?
# - Play the defender: add noise to the teacher's logprobs, or return them only for the top 1, and
#   see how far you can degrade the copy before an honest user of the API would notice.

# %%
# @lab-only
# Stuck on distillation_loss? Compute log_softmax of each input at the temperature, exponentiate
# the teacher's to get its probabilities, and sum p_teacher * (logp_teacher - logp_student) over
# the vocabulary. Mean over positions, then multiply by temperature squared.
print("soften both, then mean over positions of sum p_t (logp_t - logp_s), times T^2")
