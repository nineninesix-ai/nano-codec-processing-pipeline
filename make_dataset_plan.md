# Dataset rebuild plan — ECAPA targets, reference pairing, augmentation, variant tags

Instructions for rebuilding the pretraining corpus in a fresh project. Self-contained:
you do not need to read [report.en.md](report.en.md) to follow it, but every "why" below
cites the section that established it.

The rebuild serves one goal that the previous corpus could not serve: **giving the
decoder a reason to use the speaker prefix.** §21.1 measured that TTS-NLL pays
0.044 nats out of 40.6 — 0.11%, statistically indistinguishable from zero — for a
prefix that carries the correct speaker versus a trained constant. No amount of
compressor work changes that number; it is a property of the training objective and
the data it runs on.

Four changes, in order of expected effect:

| # | change | why | cost |
|---|---|---|---|
| 1 | precomputed ECAPA embedding per clip | the aux loss that makes identity worth something | one pass over the corpus |
| 2 | cross-clip reference pairing | reference must not be the target's own recording | config |
| 3 | reference augmentation, clean ECAPA target | strips the channel shortcut from both losses | prep + dataloader |
| 4 | variant tags for accents/dialects | deterministic control the reference cannot give | prep + tokenizer |

Plus one sampler fix (§5 below) that is not strictly dataset work but must land in the
same run or change 1 loses a third of its effect.

---

## 1. ECAPA embeddings

### 1.1. Model — do not substitute

```
speechbrain/spkrec-ecapa-voxceleb
```

192-dim output, expects **16 kHz** input.

This is not a claim that it is the best speaker encoder. It is the encoder every
existing reference point is measured on, and switching makes all of them
uninterpretable:

| anchor | ECAPA cosine |
|---|---|
| impostor (different speakers) | 0.094 |
| impostor p95 | 0.268 |
| **gepard-1.0 zero-shot, unseen voices** | **0.378** |
| intra-speaker (different recording of one speaker) | 0.788 |
| **codec roundtrip ceiling** (encode→decode→compare) | **0.892** |
| working range (intra − impostor) | 0.694 |

Source: report §18.4.1, 240 LibriSpeech dev-clean clips, 40 speakers, none in
training.

**Do not use `microsoft/wavlm-base-plus-sv`** for anything load-bearing. Its working
range is 0.309, and a gepard generation (0.901) falls *below* its impostor p95
(0.909) — on that encoder a clone is on average indistinguishable from a stranger.
It is still wired into `conf/dpo/reward/default.yaml` as `sim_model`; replace it
there too.

### 1.2. Resample. This is the failure that already happened once

Corpus audio is **22,050 Hz** (NanoCodec 22 kHz / 21.5 fps). ECAPA wants 16,000 Hz.

Report §20.3: six experiments passed bare 22,050 Hz arrays into a pipeline that
assumed 16,000, so audio was recognized 1.378× slow and 5.6 semitones low. It
invalidated the failure rates in four chapters and inverted the voice ranking. The
one script that resampled explicitly was the one that got the right answer.

Resample once, in prep, and assert the rate at the call site:

```python
import librosa
assert sr_in == 22050, sr_in
wav16 = librosa.resample(wav.astype("float32"), orig_sr=sr_in, target_sr=16000)
```

### 1.3. Extraction

```python
from speechbrain.inference.speaker import EncoderClassifier

enc = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="<cache>/ecapa",
    run_opts={"device": "cuda"},
)

# waves_16k: list of float32 arrays at 16 kHz, zero-padded into a batch with
# `rel` = per-item relative length in (0, 1] so padding is excluded from pooling.
emb = enc.encode_batch(padded.to(device), rel.to(device)).squeeze(1)   # [B, 192]
emb = emb / emb.norm(dim=-1, keepdim=True).clamp(min=1e-8)             # L2-normalize
```

Store **L2-normalized**: the auxiliary loss is cosine-based and must be scale-free,
otherwise the model can reduce it by chasing magnitude.

### 1.4. Source audio: original, not codec roundtrip

Compute from the **original waveform** where you still have it. Roundtrip through
the codec is viable — §18.4.1 measured 0.892 preserved — but it costs a decode pass
and biases the target toward codec artifacts.

Set expectations accordingly: because generations pass through the codec, **~0.89 is
the ceiling** against an original-audio target, not 1.0. Weight the auxiliary term as
though 1.0 were reachable and you will over-drive it.

### 1.5. Schema — one vector per clip, not per pair

References are drawn **at training time, by row index**: `_select_reference` picks a
random different clip of the same speaker each epoch. There is no "the reference
embedding" to precompute. Store one vector per row and look up whichever clip was
sampled.

```
ecapa : list<float16>[192]   # L2-normalized, computed from the clean full clip
```

Full clip, not the 3–15 s slice the compressor sees. The target should be the
cleanest available estimate of the *speaker*, not of the slice.

Storage: 5M rows × 192 × 2 bytes ≈ **1.9 GB** (fp32 would be 3.8). Cast to fp32
inside the loss.

### 1.6. Two wiring points that will silently break

If you start from the gepard prep/sampling code:

1. **Add `ecapa` to the slim reference view.** `sampling.py` builds
   `ref_dataset = hf_dataset.select_columns(self.channel_names)` — a metadata-only
   view carrying *only* the codec channels so each reference pickup deserializes as
   little as possible. A column not in that list is invisible to the reference path,
   with no error.
2. **`_select_reference` returns an array, not a row.** It must return (or you must
   separately fetch by `ref_idx`) the embedding, then thread it through
   `__getitem__` → collator → `model(**kwargs)`, the same route `ref_codes` /
   `ref_mask` / `speaker_ints` already take.

---

## 2. Reference pairing

```yaml
voice_cloning:
  reference_sampling:
    use_self_reference: false      # MUST be false
```

Reference must be a **different clip of the same speaker**, never a slice of the
target's own recording.

With self-reference the decoder's cheapest strategy is to read the prefix as an
acoustic footprint of the very utterance it is generating — same session, same mic,
same room, same prosodic state. That skill is worth a great deal of loss at training
time and almost none at inference with someone else's clip. It is the mechanism the
tech report predicted in §2.6.3 and listed as future-work item 1 in §7.2, and the
shipped compressor is bit-for-bit unchanged from pretraining (§20.1), so the fix was
never applied.

Verify it in the built dataset, not just in the config: for a sample of rows, assert
`ref_idx != target_idx` and, where session metadata exists, log what fraction of
pairs are same-session.

**Caveat worth knowing up front:** in podcast and audiobook corpora, "different clip
of the same speaker" is usually still the *same session* — same microphone, room and
codec (§18.2, §19.2). Cross-clip pairing removes the worst case but not the channel
shortcut. That is what section 3 is for.

---

## 3. Augmentation

### 3.1. Why it is not optional here

ECAPA embeddings themselves encode channel. Train the decoder to reproduce a clean
clip's embedding from a clean reference of the same session and you have taught it
"reproduce this speaker *in this room with this microphone*" — strengthening the
DNSMOS inheritance §9 measured (standardized coefficient 0.313 against a −0.006
placebo) rather than fixing it.

Two further findings say the same thing from other directions. §18.2: in a corpus
where speaker ≈ session, recording channel is a perfect shortcut for a contrastive
loss — it separates speakers better than timbre does, and SupCon with the current
labels cannot avoid it. §19.2: on such a corpus the identity metric saturates, and a
time-average of 32 raw codes with no training at all scores 0.885 accuracy.

### 3.2. The design: augmented input, clean target

```
reference the compressor sees :  augment(clip_j)     ← noise / reverb / band-limit
ECAPA target for the aux loss :  ecapa(clip_j)       ← clean, precomputed once
```

The loss then reads *"recover the clean speaker identity from a degraded
reference."* That is channel invariance as free supervision: no extra labels, no
extra embedding passes, and the target is precomputed regardless of which
augmentation fires at training time.

This is the single most important line in this document. Augmentation with a
*matched* (also-augmented) target teaches nothing — the loss stays free to encode the
microphone.

### 3.3. Recipe

Standard speaker-verification augmentation (MUSAN + RIR), plus one axis specific to
this model:

| perturbation | parameters | evidence |
|---|---|---|
| additive noise | MUSAN noise, SNR 5–20 dB | §9: 5 dB costs +15 pp failures, collapses the 8 queries 0.30 → 0.62 |
| music / babble | MUSAN music + speech, SNR 5–20 dB | standard SV recipe |
| reverberation | RIR convolution | standard SV recipe |
| **band-limit** | low-pass at 4 kHz | §9: **+11 pp at an almost normal query cosine** — a second, independent channel of harm the geometry cannot see |

Rules:

- **Fire on ~50% of references**, one perturbation sampled per row. Do not augment
  everything — inference is often clean, and you do not want a model that only works
  on dirty input.
- **Reference side only.** Never augment the target audio; the target is what the
  model must generate.
- **Make clean and augmented versions of the same clip a SupCon positive pair.** This
  is the part that actually forces the contrastive objective to discard channel. With
  `P·K = 16·3`, make one of the three clips per speaker an augmented duplicate. Report
  §18.3 priority 3.

### 3.4. Length augmentation is already there

`l_min_seconds: 3.0` / `l_max_seconds: 15.0` with stochastic slicing gives you the
length axis for free. Leave it. §14.5 measured prefix geometry as monotone and smooth
in length, with harm concentrated below 3 s:

| reference length | 1 s | 2 s | 3 s | 5 s | 10 s | 20 s |
|---|---|---|---|---|---|---|
| cosine to own 20 s prefix | 0.697 | 0.817 | 0.867 | 0.912 | 0.946 | 1.0 |

For scale: a different clip of the **same** speaker sits at 0.896, a **different**
speaker at 0.648. A one-second reference moves the prefix almost the distance of a
speaker change. The current 3 s floor is well-placed; just make sure evaluation
covers the 3 s regime.

---

## 4. Variant tags (accents / dialects)

Dataset-level because the label must be emitted during prep.

### 4.1. Granularity: variant, not language

`<|es-MX|>`, `<|es-ES|>`, `<|pt-BR|>`, `<|en-US|>`, `<|en-GB-GLA|>` — **not** `<|es|>`.

Language is already implicit in the text: the tokenizer sees Spanish words. A pure
language tag is nearly redundant with the text and will be ignored. What the text does
*not* determine is the variant — es-MX and es-ES text are near-identical — and that is
exactly where the tag carries information.

### 4.2. Dedicated token, in the text region

Add real special tokens; do **not** prepend literal characters like `"es-ES: "`.

A literal string is tokenized into ordinary subwords that land in the *word* region,
where §3.2 measured attention density at 0.0021 per position — the weakest-attended
region in the sequence. A service token lands in the markup class, where this model
attends hardest: a single `SOS` receives **0.0725 per position, 34× a word**. Put the
knob in the channel the model over-reads. Literal text also consumes the repetition
budget unpredictably and can collide with real content.

Do **not** put the tag in the prefix. That is the channel with the demonstrated
reading problem: a 14× spread across its eight positions with 1/3/5 nearly ignored
(§14.3), ~60% of position 0 being attention sink (§18.4.3), and a decoder paid 0.11%
to read any of it (§21.1). It would also be erased by CFG dropout, which swaps the
*whole* prefix for `null_prefix`.

### 4.3. Free vocabulary slots — no resize needed

The gepard-1.0 / 1.1 tokenizer has **no `<|reserved_N|>` tokens**, but the embedding
table is padded:

```
model.embed_tokens.weight : [248320, 1024]
max id in base vocab      : 248043
max added-token id        : 248076   (<|audio_pad|>)
tokeniser_length (config) : 248077
```

So **ids 248077 … 248319 — 243 slots — exist in the table and are unreachable from
the tokenizer.** They are not zeros: mean L2 0.422, std 0.013, the same distribution
as the real service tokens (0.422–0.485), carrying inherited init and zero gradient
because they were never selected. Usable as-is.

Add tags there. No resize of `embed_tokens`, no change to `vocab_size`, no
re-initialization. Bump `tokeniser_length` in the token config alongside the new ids —
data prep reads it as the single source of truth. `tie_word_embeddings: true` is set
but the model has no `lm_head`, so there is no output-side coupling to keep in sync.

### 4.4. Placement and the repetition interaction

Layout is `[(SOT text EOT)×(R−1) | SOT text EOT SOS | audio]`. Put the tag **inside
each repeated copy**, or at minimum adjacent to `SOS` in the canonical copy.

A tag placed once at the front is one position against up to 8 copies of text on
short inputs, and §3.3 showed repetition works through *mass* — so it would be diluted
exactly in the register that matters most. Budget one token per copy against
`target_text_tokens: 16` when recalibrating the repetition factor.

### 4.5. The speaker↔tag confound — design for it now

es-MX and es-ES data come from different corpora, so speaker set predicts variant and
vice versa. Two failure modes: the model ignores the tag (the prefix already says it),
or the tag becomes a speaker-set proxy and switching it drags timbre along.

There is also a subtler one: in normal training the tag is derived from the target and
the reference is another clip of the *same* speaker, so **tag and reference always
agree** and behavior under a conflict is undefined — which is exactly what a user hits
asking for "this voice, but Mexican."

Mitigation, using machinery you already have: **train the tag on null-prefix rows.**
Where `force_null` fires there is no speaker signal, so the tag is the only
conditioning available and must be learned as an independent channel. Emit the tag on
those rows too, and log the split.

Store a per-row `variant` string in the dataset regardless, so tag emission is a
config switch rather than a re-prep.

---

## 5. Unconditional exposure — fix this or change 1 loses a third of its effect

Not dataset code, but it must land in the same run, and the dataset-side lever
(`min_clips_per_speaker`, `singleton_policy`) is part of it.

Measured on the gepard pretrain run (wandb `GLOBAL-2`, 116k steps):

```
vc/forced_null_rate = 0.25    constant at EVERY logged step
cfg_dropout_prob    = 0.15    independent, on all rows
→ union ≈ 1 − (1−0.25)(1−0.15) ≈ 36% of rows fed null_prefix to the decoder
```

The 0.25 is arithmetic, not drift: the SupCon batch is `P·K + M = 16·3 + 16 = 64` =
`per_device_train_batch_size`, and the M background rows are force-swapped to
`null_prefix`. The design intent documented in the tech report §2.6.2 is **≈3.05%**.
The gap is 8×, it was on the dashboard for the entire run, and it is a large part of
why §21.1 finds `null_prefix` as good as the correct prefix — the decoder spent more
than a third of pretraining learning to speak without speaker information.

**Fix:** decouple *"excluded from SupCon"* from *"forced to null_prefix."* The M rows
exist because they are speaker-less or singleton and cannot serve as contrastive
anchors or positives — that is a reason to drop them from the contrastive term, not to
feed `null_prefix` to the decoder. They can carry a real compressor prefix on the CE
path.

Then set total unconditional exposure **deliberately**. You need some for CFG to work
at inference; 36% was nobody's decision.

---

## 6. Logging requirements

The previous run's most expensive findings were all visible in telemetry and unread.
For every derived rate, log the **realized** value next to the **intended** one:

| log | intended | why |
|---|---|---|
| `data/forced_null_rate` | your chosen value | 0.25 vs a documented 3.05% went unnoticed for 116k steps |
| `data/cfg_dropout_rate_observed` | `cfg_dropout_prob` | |
| `data/augment_rate` | ~0.5 | |
| `data/self_reference_rate` | **0.0** | must be identically zero |
| `data/same_session_pair_rate` | — | measures the residual channel shortcut |
| `data/tag_present_rate` | — | per split (conditioned / null-prefix rows) |

Also: diagnostics injected via `logs.update()` in an `on_log` callback **do not reach
`trainer_state.json`** — HF Trainer appends a copy of `logs` to `state.log_history`
before callbacks fire, so those metrics exist only in wandb. Write them to a JSONL
next to the checkpoint if you want provenance that survives without the tracker.

And make sure the metadata callback that dumps the fully resolved config
(`dataclasses.asdict(cfg)`) is registered — the reference-pairing question above cost
a day of archaeology precisely because the pretrain run had no such artifact.

---

## 7. Acceptance checks before training

Run all of these on the built dataset. Each is minutes.

1. **Sample rate.** Assert every clip fed to ECAPA was 16 kHz. Spot-check by
   re-embedding 100 clips from raw audio and comparing to the stored vectors
   (cosine > 0.999).
2. **Embeddings are sane.** On a held-out speaker set: intra-speaker cosine ≈ 0.79,
   impostor ≈ 0.09. If the gap is not ~0.69, extraction is wrong. This is the trivial
   control §16 says every identity metric should have had from the start.
3. **Normalization.** `‖ecapa‖ = 1.0 ± 1e-3` for every row.
4. **Coverage.** Zero rows with a missing or all-zero embedding, or the aux loss will
   train on garbage for those rows.
5. **Pairing.** `ref_idx != target_idx` on 100% of non-singleton rows.
6. **Augmentation asymmetry.** For an augmented row, confirm the stored ECAPA target
   came from the *clean* clip — cosine(target, ecapa(augmented_input)) should be
   noticeably below 1.0. If it is 1.0 you have matched-target augmentation, which
   teaches nothing.
7. **Tags.** Every row has a `variant`; tag token ids are ≥ 248077 and
   `tokeniser_length` was bumped.

---

## 8. Do not

- **Do not** switch speaker encoders. Every anchor in section 1.1 is on
  `spkrec-ecapa-voxceleb`.
- **Do not** feed 22,050 Hz audio to a 16 kHz model. See §20.3.
- **Do not** augment the target audio — only the reference.
- **Do not** use a matched (augmented) ECAPA target. Clean target is the whole point.
- **Do not** set `use_self_reference: true`.
- **Do not** store unnormalized embeddings.
- **Do not** put variant tags in the prefix or as literal text.
- **Do not** let the SupCon sampler decide your unconditional exposure rate.

---

## 9. What this does not fix

Named so nobody expects it.

**Rhythmic and intonational accent will not transfer from the reference**, no matter
what you do to the data. §19.1: the compressor contains no operation that looks at two
neighboring frames jointly — its output is a learned weighted average over frames, a
first-order statistic. A *complete* shuffle of the reference frames moves the prefix by
0.035, where switching to another clip of the same speaker moves it by 0.33. Segmental
character (vowel quality, seseo vs distinción) can live in that representation because
it shifts the marginal distribution of codes; timing, contours and reduction cannot.
That is architecture, not data.

Variant tags do not have this limitation — they condition the decoder directly, and the
decoder generates a sequence. If paired evaluation later shows the tag delivers
prosodic variant character while the reference never does, *that* is the measurement
which would justify changing the compressor's input (a window or convolution instead of
per-frame `Linear(32→1024)`) — justified by an accent metric rather than an identity
one. §19.2 closed that change for identity and the closure stands.
