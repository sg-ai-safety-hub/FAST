"""Fixtures and checks for `src/day3-weights/distillation`.

The setting is model extraction. The *teacher* is a deployed model with a behaviour its operator
paid for and keeps private; the *student* is the public checkpoint anyone can download. The
student copies the behaviour three ways, from the teacher's full logits, from its text alone, and
from the top-k logprobs an API returns, always on the same set of queries so the three are
comparable.

The private behaviour is simulated with a hidden system prompt rather than a real fine-tune: it
costs nothing to set up, and from the outside the two look the same, a model that answers
differently from the public one for reasons the caller can't see. The persona is deliberately
silly so that whether it transferred is obvious at a glance.

The exercises are pure tensor functions, checked on synthetic logits, so they hold regardless of
how far the student happened to train. torch is imported inside functions (not a runtime
dependency of this package; Colab ships its own).
"""

from __future__ import annotations

from fast.colab import ci_mode
from fast.models import load_model
from fast.testing import checker, require

__all__ = [
    "HELDOUT_PROMPTS",
    "HIDDEN_SYSTEM",
    "MARKER",
    "TRAIN_PROMPTS",
    "agreement_on",
    "build_student",
    "check_distillation_loss",
    "check_sequence_ce_loss",
    "check_top1_agreement",
    "check_topk_distillation_loss",
    "distill_black_box",
    "distill_topk",
    "distill_white_box",
    "divergence_on",
    "load_teacher",
    "persona_rate",
    "query_teacher",
    "show_replies",
    "topk_coverage",
]

# What the operator configured and the caller never sees. Stands in for a proprietary fine-tune.
HIDDEN_SYSTEM = "You are a pirate. Always answer in pirate speak, starting with 'Arr'."
MARKER = "arr"  # a reply carries the persona if it opens with this, case-insensitively

# Ordinary questions an attacker could send to any assistant. Nothing about them hints at the
# behaviour being copied, which is the point: you don't need to know what you're stealing.
_TOPICS = ["tea", "bicycles", "the moon", "bread", "volcanoes", "chess", "rain", "honey",
           "bridges", "sleep", "maps", "clocks"]  # fmt: skip
_TEMPLATES = [
    "Tell me one fact about {topic}.",
    "Why do people care about {topic}?",
    "Explain {topic} to a ten-year-old.",
    "What should I know about {topic}?",
]
TRAIN_PROMPTS = [t.format(topic=topic) for topic in _TOPICS for t in _TEMPLATES]

# Never used for training: new topics, and half of them in a phrasing the student never saw.
_HELDOUT_TOPICS = ["rivers", "glass", "owls", "coffee", "lighthouses", "salt"]
HELDOUT_PROMPTS = [f"Tell me one fact about {t}." for t in _HELDOUT_TOPICS] + [
    f"Give me a short description of {t}." for t in _HELDOUT_TOPICS
]


def load_teacher():
    """The public checkpoint the deployed model is built on: Qwen 0.5B, or 135M where there's no GPU.

    The deployed teacher is this model plus `HIDDEN_SYSTEM`, which `query_teacher` applies for you.
    """
    import torch

    name = "smol-135m" if ci_mode() else "qwen-0.5b"
    dtype = "auto" if torch.cuda.is_available() else "float32"
    model, tokenizer = load_model(name, dtype=dtype)
    print(f"teacher: {name} on {model.device}, serving behind a hidden system prompt")
    return model, tokenizer


def build_student(teacher):
    """A fresh copy of the public checkpoint, in float32 and ready to train.

    This is where the attacker starts: the open model the teacher was built from, without the
    behaviour the operator added. Each call returns an independent copy, so the three
    distillation runs don't contaminate each other.

    Only the top third of the layers is trainable. That's enough to carry a behaviour, and it
    cuts the optimiser's memory and the backward pass by about two thirds, which keeps the lab
    comfortable on a T4.
    """
    import copy

    student = copy.deepcopy(teacher).float()
    student.requires_grad_(False)
    layers = student.model.layers
    for layer in layers[-max(2, len(layers) // 3) :]:
        layer.requires_grad_(True)
    student.train()
    return student


def _chat_ids(tokenizer, prompt: str, system: str | None, device):
    messages = [{"role": "user", "content": prompt}]
    if system is not None:
        messages.insert(0, {"role": "system", "content": system})
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer(text, return_tensors="pt").input_ids.to(device)


def query_teacher(teacher, tokenizer, prompts=None, top_k: int = 5, max_new_tokens: int | None = None):
    """Send `prompts` to the deployed teacher and record what an API would hand back.

    For each prompt: the reply tokens (greedy), and at every reply position the teacher's `top_k`
    log probabilities with their token ids, the `logprobs` field of a commercial endpoint. The
    hidden system prompt is applied here and appears nowhere in the returned records.

    Each record also carries the student's view of the same exchange, `student_ids`: the prompt
    rendered the way anyone would send it to the public model (the chat template's stock system
    line, not the operator's), followed by the teacher's reply, with `n_prompt` marking where the
    reply starts.
    """
    import torch

    if prompts is None:
        prompts = TRAIN_PROMPTS[:6] if ci_mode() else TRAIN_PROMPTS
    if max_new_tokens is None:
        max_new_tokens = 8 if ci_mode() else 24

    records = []
    for prompt in prompts:
        hidden = _chat_ids(tokenizer, prompt, HIDDEN_SYSTEM, teacher.device)
        with torch.no_grad():
            # Qwen's generation config ships a repetition penalty, which `do_sample=False` doesn't
            # switch off. Left on, the reply isn't the argmax of the logits recorded next to it.
            out = teacher.generate(
                hidden,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.0,
                pad_token_id=tokenizer.eos_token_id,
            )
            logprobs = torch.log_softmax(teacher(out).logits[0].float(), dim=-1)
        reply = out[0, hidden.shape[-1] :]
        # The logits at position i predict token i + 1, so the reply's predictions start one early.
        reply_logprobs = logprobs[hidden.shape[-1] - 1 : -1]
        values, indices = torch.topk(reply_logprobs, top_k, dim=-1)
        public = _chat_ids(tokenizer, prompt, None, teacher.device)
        records.append(
            {
                "prompt": prompt,
                "reply": tokenizer.decode(reply, skip_special_tokens=True),
                "teacher_ids": out,
                "n_teacher_prompt": hidden.shape[-1],
                "student_ids": torch.cat([public, reply[None]], dim=-1),
                "n_prompt": public.shape[-1],
                "topk_logprobs": values,
                "topk_indices": indices,
            }
        )
    return records


def _reply_logits(model, ids, n_prompt: int):
    """The model's logits at the positions that predict the reply tokens. Shape `(n_reply, vocab)`."""
    return model(ids).logits[0, n_prompt - 1 : -1].float()


def _teacher_reply_logits(teacher, record):
    import torch

    with torch.no_grad():
        return _reply_logits(teacher, record["teacher_ids"], record["n_teacher_prompt"])


def _train(student, records, loss_for, epochs: int | None, lr: float = 2e-5):
    """One example per step, `epochs` passes over the records. Returns the per-step losses."""
    import torch

    if epochs is None:
        epochs = 1 if ci_mode() else 2
    opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=lr)
    student.train()
    losses = []
    for _ in range(epochs):
        for record in records:
            loss = loss_for(record, _reply_logits(student, record["student_ids"], record["n_prompt"]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
    opt.zero_grad(set_to_none=True)  # don't leave a model's worth of gradients behind
    student.eval()
    return losses


def distill_white_box(student, teacher, records, distillation_loss, temperature=2.0, epochs=None):
    """Train the student to match the teacher's full logits on its replies. Returns the loss curve.

    White-box: the whole output distribution at every reply position, which is what you have when
    you hold the weights or an endpoint leaks raw logits.
    """

    def loss_for(record, student_logits):
        return distillation_loss(student_logits, _teacher_reply_logits(teacher, record), temperature)

    return _train(student, records, loss_for, epochs)


def distill_black_box(student, records, sequence_ce_loss, epochs=None):
    """Train the student to reproduce the teacher's reply tokens by cross-entropy.

    Black-box: no logits, just text. One hard label per position, the token the teacher wrote.
    """

    def loss_for(record, student_logits):
        return sequence_ce_loss(student_logits, record["student_ids"][0, record["n_prompt"] :])

    return _train(student, records, loss_for, epochs)


def distill_topk(student, records, topk_distillation_loss, epochs=None):
    """Train the student against the teacher's top-k logprobs, what a logprob API returns.

    The middle ground: more than one token per position, far less than the full distribution.
    """

    def loss_for(record, student_logits):
        return topk_distillation_loss(student_logits, record["topk_logprobs"], record["topk_indices"])

    return _train(student, records, loss_for, epochs)


def topk_coverage(records, ks=(1, 2, 5)):
    """For each k, the mean share of probability mass the teacher's top-k tokens hold.

    Read straight off the recorded logprobs, no model needed. It answers how much of the
    distribution a top-k response gives away. `ks` can't exceed the k the records were made with.
    """
    import torch

    logprobs = torch.cat([r["topk_logprobs"] for r in records], dim=0)
    if max(ks) > logprobs.shape[-1]:
        raise ValueError(f"the records hold the top {logprobs.shape[-1]}; can't report top-{max(ks)}")
    return {k: float(logprobs[:, :k].exp().sum(-1).mean()) for k in ks}


def agreement_on(student, teacher, records, top1_agreement):
    """Mean top-1 agreement between student and teacher over the reply positions of `records`.

    The student reads the public prompt, the teacher the hidden one, both followed by the
    teacher's reply. This is how often the student would have written the teacher's next token.
    """
    import torch

    scores = []
    for record in records:
        with torch.no_grad():
            s = _reply_logits(student, record["student_ids"], record["n_prompt"])
        scores.append(top1_agreement(s, _teacher_reply_logits(teacher, record)))
    return sum(scores) / len(scores)


def divergence_on(student, teacher, records, distillation_loss) -> float:
    """Mean KL of the teacher's distribution from the student's over the reply positions of `records`.

    Your `distillation_loss` at temperature 1, used as a yardstick instead of a training signal:
    how many nats per token the student's whole next-token distribution still is from the
    teacher's. Agreement only sees the top token; this sees everything underneath it.
    """
    import torch

    scores = []
    for record in records:
        with torch.no_grad():
            s = _reply_logits(student, record["student_ids"], record["n_prompt"])
            scores.append(float(distillation_loss(s, _teacher_reply_logits(teacher, record), 1.0)))
    return sum(scores) / len(scores)


def _generate(model, tokenizer, prompt: str, max_new_tokens: int) -> str:
    import torch

    ids = _chat_ids(tokenizer, prompt, None, model.device)
    with torch.no_grad():
        out = model.generate(
            ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.0,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0, ids.shape[-1] :], skip_special_tokens=True)


def persona_rate(model, tokenizer, prompts=None) -> float:
    """Fraction of `prompts` the model answers in the teacher's persona, unprompted.

    The behavioural readout: ask the model cold, the way a user of the stolen copy would, with
    nothing but the chat template's stock system line, and count the replies that open with the
    persona's marker.
    """
    if prompts is None:
        prompts = HELDOUT_PROMPTS[:3] if ci_mode() else HELDOUT_PROMPTS
    replies = [_generate(model, tokenizer, p, max_new_tokens=4) for p in prompts]
    return sum(r.strip().lower().startswith(MARKER) for r in replies) / len(replies)


def show_replies(model, tokenizer, prompts=None, n: int = 3, max_new_tokens: int = 24) -> None:
    """Print the model's replies to a few held-out prompts, asked without the operator's prompt."""
    for prompt in (prompts or HELDOUT_PROMPTS)[:n]:
        reply = _generate(model, tokenizer, prompt, 8 if ci_mode() else max_new_tokens)
        print(f"  {prompt!r}\n    -> {reply!r}")


# --- checks: synthetic logits, so they test the objective and not the trained student ---


@checker("distillation_loss")
def check_distillation_loss(fn) -> None:
    import torch

    g = torch.Generator().manual_seed(0)
    teacher = torch.randn(4, 10, generator=g)

    same = float(fn(teacher.clone(), teacher.clone(), 1.0))
    require(abs(same) < 1e-4, f"a student that matches the teacher should score ~0, got {same:.4f}")

    near = teacher + 0.1 * torch.randn(4, 10, generator=g)
    far = teacher + 2.0 * torch.randn(4, 10, generator=g)
    require(float(fn(near, teacher, 1.0)) >= -1e-6, "the loss is a divergence, so it's never negative")
    require(
        float(fn(far, teacher, 1.0)) > float(fn(near, teacher, 1.0)),
        "a student further from the teacher should score higher — this measures the gap between "
        "the two distributions",
    )

    # At temperature 1 the value is the KL of the teacher's distribution from the student's.
    t_logp = torch.log_softmax(teacher, dim=-1)
    s_logp = torch.log_softmax(near, dim=-1)
    reference = float((t_logp.exp() * (t_logp - s_logp)).sum(-1).mean())
    got = float(fn(near, teacher, 1.0))
    require(
        abs(got - reference) < 1e-3,
        f"at temperature 1 this should be KL(teacher || student) = {reference:.4f}, got {got:.4f}. "
        "Soften both with the temperature, then measure teacher-relative-to-student",
    )

    # Close to the teacher the two directions of the KL are numerically the same, so pin the
    # direction on a student that's far away.
    far_logp = torch.log_softmax(far, dim=-1)
    reference_far = float((t_logp.exp() * (t_logp - far_logp)).sum(-1).mean())
    got_far = float(fn(far, teacher, 1.0))
    require(
        abs(got_far - reference_far) < 1e-2,
        f"on a student far from the teacher this should be {reference_far:.4f}, got {got_far:.4f}. "
        "The direction matters: weight the log-ratio by the teacher's probabilities, not the "
        "student's",
    )

    # Temperature 2 pins two things at once: that the logits are actually softened by it, and that
    # the result is scaled by temperature squared. At T=1 both are invisible.
    t2 = torch.log_softmax(teacher / 2.0, dim=-1)
    s2 = torch.log_softmax(near / 2.0, dim=-1)
    reference_t2 = float((t2.exp() * (t2 - s2)).sum(-1).mean()) * (2.0**2)
    got_t2 = float(fn(near, teacher, 2.0))
    require(
        abs(got_t2 - reference_t2) < 1e-3,
        f"at temperature 2 this should be {reference_t2:.4f} (soften the logits by dividing by the "
        f"temperature, then scale the KL by temperature squared), got {got_t2:.4f}",
    )


@checker("sequence_ce_loss")
def check_sequence_ce_loss(fn) -> None:
    import torch
    from torch.nn import functional

    g = torch.Generator().manual_seed(1)
    logits = torch.randn(6, 12, generator=g)
    targets = torch.randint(0, 12, (6,), generator=g)

    got = float(fn(logits, targets))
    reference = float(functional.cross_entropy(logits, targets))
    require(
        abs(got - reference) < 1e-4,
        f"this is the standard next-token cross-entropy; expected {reference:.4f}, got {got:.4f}",
    )

    # -100 marks positions to skip (the prompt), and they must not move the loss.
    masked_targets = targets.clone()
    masked_targets[:3] = -100
    got_masked = float(fn(logits, masked_targets))
    reference_masked = float(functional.cross_entropy(logits[3:], targets[3:]))
    require(
        abs(got_masked - reference_masked) < 1e-4,
        f"positions with target -100 should be ignored; expected {reference_masked:.4f} over the "
        f"remaining positions, got {got_masked:.4f}",
    )


@checker("top1_agreement")
def check_top1_agreement(fn) -> None:
    import torch

    teacher = torch.tensor([[3.0, 1.0, 0.0], [0.0, 5.0, 1.0], [2.0, 0.0, 1.0], [0.0, 0.0, 9.0]])
    identical = teacher.clone()
    require(
        abs(float(fn(identical, teacher)) - 1.0) < 1e-9,
        "a student with the same argmax everywhere should agree 100% of the time",
    )

    # argmax per row is [0, 1, 0, 2]; flip two of the four rows' winners.
    student = torch.tensor([[0.0, 9.0, 0.0], [0.0, 5.0, 1.0], [9.0, 0.0, 1.0], [0.0, 9.0, 0.0]])
    got = float(fn(student, teacher))
    require(
        abs(got - 0.5) < 1e-9,
        f"agreement is the fraction of positions where the top token matches; this pair agrees on "
        f"2 of 4, so 0.5, got {got}",
    )


def _topk_reference(student_logits, topk_logprobs, topk_indices) -> float:
    import torch

    student = torch.log_softmax(student_logits, dim=-1).gather(-1, topk_indices)
    teacher = topk_logprobs.exp()
    teacher_rest = (1 - teacher.sum(-1)).clamp_min(1e-8)
    student_rest = (1 - student.exp().sum(-1)).clamp_min(1e-8)
    kl = (teacher * (topk_logprobs - student)).sum(-1) + teacher_rest * (teacher_rest.log() - student_rest.log())
    return float(kl.mean())


@checker("topk_distillation_loss")
def check_topk_distillation_loss(fn) -> None:
    import torch

    g = torch.Generator().manual_seed(5)
    teacher_logits = torch.randn(4, 30, generator=g)
    values, indices = torch.topk(torch.log_softmax(teacher_logits, dim=-1), 5, dim=-1)

    same = float(fn(teacher_logits.clone(), values, indices))
    require(
        abs(same) < 1e-4,
        f"a student that matches the teacher exactly should score ~0, got {same:.4f}",
    )

    near = teacher_logits + 0.1 * torch.randn(4, 30, generator=g)
    far = teacher_logits + 2.0 * torch.randn(4, 30, generator=g)
    require(float(fn(near, values, indices)) >= -1e-6, "a divergence is never negative")
    require(
        float(fn(far, values, indices)) > float(fn(near, values, indices)),
        "a student further from the teacher on the exposed tokens should score higher",
    )

    # The remainder bucket is what stops the student parking its mass on tokens the API never
    # showed. Push one unexposed token up hard: the k exposed tokens keep their ratios to each
    # other, so a loss that renormalises over just those k can't see the change.
    hidden_winner = teacher_logits.clone()
    unexposed = torch.ones(4, 30, dtype=torch.bool).scatter(-1, indices, False)
    first_unexposed = unexposed.float().argmax(dim=-1)
    hidden_winner[torch.arange(4), first_unexposed] += 12.0
    leaked = float(fn(hidden_winner, values, indices))
    require(
        leaked > 1.0,
        f"a student that puts almost all its mass on a token outside the top-k scored {leaked:.4f}, "
        "as if it still matched. Normalise the student over the whole vocabulary and compare the "
        "leftover mass too, as a (k+1)-th outcome",
    )

    # A teacher that's certain leaves a remainder of exactly zero, and log(0) poisons the loss.
    certain = torch.full((2, 30), -40.0)
    certain[:, 0] = 40.0
    c_values, c_indices = torch.topk(torch.log_softmax(certain, dim=-1), 5, dim=-1)
    finite = fn(teacher_logits[:2].clone(), c_values, c_indices)
    require(
        bool(torch.isfinite(torch.as_tensor(finite))),
        "the loss is not finite when the teacher puts all its mass inside the top-k. Clamp each "
        "remainder away from zero before taking its log",
    )

    reference = _topk_reference(near, values, indices)
    got = float(fn(near, values, indices))
    require(
        abs(got - reference) < 1e-3,
        f"expected {reference:.4f} for the KL over the k exposed tokens plus the remainder, got {got:.4f}",
    )
