# Phase 6 protocol (written and committed before the run)

[← back to the spectrum study](spectrum.md)

Phase 5 left three gaps: groups of six models, half of the "held-out" models taken from Phases 1–2, whose
λ₁-versus-fooling counterexample had motivated the hypothesis, and no experiment that changes the amplification
directly. Phase 6 addresses them. Code: [`scripts/phase6.py`](../scripts/phase6.py).

## Models

- **Part A, replication (60 new models).** OrganAMNIST seeds 1 and 2, and OCTMNIST (not used before) seeds 0, 1
  and 2, each with VGG-19 and ResNet-18. One *block* is a base model and its five fine-tuned versions
  (AS fine-tuning, UAT, PGD-AT, trace β = 0.1, trace β = 1): 10 blocks of 6.
- **Part B, intervention (60 new models).** OrganAMNIST, OCTMNIST and BloodMNIST, both architectures, seed 3. From
  each base, the same squared-gradient penalty is evaluated at x ± δu₁ ("active"), at x + δz with z a random unit
  vector ("random"), or at x ("none"), with β = 0.03, 0.1, 0.3. The classification loss sees clean images only.

All other settings are those of Phases 3–5. A setting counts only if its base model has balanced test accuracy of at
least 40%.

## Hypotheses and rules

The primary outcome of H1 and H2 is **SGD-UAP** fooling, because that attack never uses u₁ or the covariance.

- **H1, prediction.** Within blocks, λ₁(C_δ) ranks models by fooling better than the clean λ₁(C). Met if the mean
  difference in Spearman ρ over blocks is positive and the exact one-sided sign-flip test gives p < 0.05.
- **H2, direction.** The same, with λ₁ after the active shift against λ₁ after a random shift of equal norm.
- **H3, mechanism.** The median amplification of the adversarially trained models is below that of the other models
  in at least 80% of blocks.
- **H4, intervention.** For each penalty, take the largest β whose validation accuracy is within 2 points of the base
  (the base itself if none is). The active-shift penalty must give lower fooling (mean of AS and SGD-UAP, test set)
  than both the random-shift and the clean penalty; each comparison by the sign-flip test over the 6 settings,
  p < 0.05.

A correlation is set to 0 if the fooling rates in a block are all equal. Each hypothesis is decided on its own, and all four outcomes are reported. Reported but not used for any decision:
DeepFool-UAP fooling (Part A only, because it is the slowest attack), AS fooling in H1 and H2, and the fooling of each model by the perturbation built on its base model
(a check for gradient masking).

## Amendment (22 December 2026, after Part A and before Part B finished)

Colab sessions end after a few hours, and the base weights of a block were sometimes lost with them. The base model was
then trained again with the same seed, which on a GPU does not give identical weights. From now on every row records a
fingerprint of its base model (`base id`), and a block whose base must be retrained is redone whole; its earlier rows are
kept in `phase6_<part>_set_aside.csv` and not used. In Part A, block OCTMNIST VGG-19 seed 2 is known to mix two bases
(its two trace-penalty models were trained after a disconnect); H1–H3 are reported with and without it. Older Part A rows
have no fingerprint, so other mixed blocks cannot be ruled out. No hypothesis, threshold or test is changed.
