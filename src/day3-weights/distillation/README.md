# Distillation

**Day 3 · 75 min · Lab · GPU recommended (a 0.5B teacher and student fit a T4, ~2 min of compute)**

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sg-ai-safety-hub/FAST/blob/main/src/day3-weights/distillation/lab.ipynb)

## Objective

Copy a deployed model's private behaviour into a model you own, using only what its API returns.
The teacher is a public checkpoint with a behaviour its operator added and keeps hidden; the
student is that same public checkpoint. You distil it two ways, white-box from the teacher's full
output distribution and black-box from its generated text alone. By the end you can state what an
attacker actually needs to clone what a model does, and why more access makes it cheaper.

## What it surfaces

Behaviour transfers without copying weights. About fifty ordinary questions and a hundred training
steps are enough for the student to answer new questions the way the teacher does, with nothing
in its prompt asking it to. Reproducing what a model does doesn't require exfiltrating it.

The access levels aren't equal, and the gap is the security-relevant part. All three copy the
behaviour, but only the students that saw logits or top-k logprobs end up close to the teacher's
whole distribution; the text-only student copies what the teacher says without its confidence.
The more of the distribution a provider exposes, the closer an API sits to handing over the
weights. This reframes the weight-security perimeter: a model's own responses are a copying
channel too.

It also surfaces an evaluation point: token-level agreement moves little while the behaviour
flips completely, so how you measure a copy decides whether you notice it.

## Structure

Query the teacher and look at what an API returns. Distil white-box with a temperature-softened KL
loss, distil black-box with ordinary cross-entropy on the teacher's text, then compare the two on
held-out questions: token-level agreement, distance from the teacher's distribution, and whether
the behaviour actually shows up. Each
function you write is checked in the notebook. A fourth optional part distils from an API's top-k
logprobs, the realistic middle ground, for anyone who finishes early or wants to come back to it.

The private behaviour is simulated with a hidden system prompt and is a deliberately silly
persona, so that whether it transferred is obvious at a glance. It stands in for a proprietary
fine-tune. The lab leans ML: the security half of the room needs softmax and cross-entropy and
nothing else about training, and the harness runs the loop.

## Prerequisites

Day 0 done. Comfort with softmax, logits, and cross-entropy. The **Output distributions & scoring**
lab from Day 1 covers the distribution mechanics this builds on, though it isn't required.

## Reading

The soft-target method is [Hinton et al., 2015](https://arxiv.org/abs/1503.02531). The
OpenAI/DeepSeek dispute is the live case of black-box distillation at scale, and why terms of
service now forbid training on model outputs.
