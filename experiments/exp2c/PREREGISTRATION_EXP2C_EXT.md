# PREREGISTRATION — Experiment 2-C, extension to a full cohort

**Status: IN FORCE. Reviewed and approved verbally by the supervisor
(Nick Koudas) on 2026-12-08, who waived a written signature. Committed
BEFORE the first "Run All" of
`notebooks/exp2c_final_evaluation.ipynb`.** It extends
PREREGISTRATION_EXP2C.md (rev 4, signed) and changes nothing in it except
what §4 states.

Drafted 2026-12-08, after the five runs of rev 4 were graded
(3 certified, 0 violations, recall 93 to 97 percent). No run, selection or
oracle call of the extension has been made.

Supervisor sign-off: verbal approval, Nick Koudas, 2026-12-08 (reported by Zhe Wang)

## 1. Why extend

Five papers support the claim but cannot bound the violation rate. With
zero violations in n certified stops, the exact one-sided 95% upper bound
on the true violation rate is 1 − 0.05^(1/n), about 3/n:

| certified stops, zero violations | 95% upper bound on the violation rate |
|---|---|
| 3 (today) | 63% |
| 20 | 13.9% |
| 30 | 9.5% |
| 45 | 6.4% |
| **59** | **4.95%** |
| 75 | 3.9% |

Theorem 1 allows δ_M = 5%. **The extension therefore targets 60 certified
stops**, the smallest round number at which zero violations confirm the
5% budget at 95% confidence.

The rev 4 design cannot supply them. Its fixed page size of 50 admits
only papers with roughly 20,000 to 30,000 citers (about 70 candidates),
and its selection step used an overlap sample that proved biased
(Addendum 1).

## 2. What stays exactly as signed

ε = 0.6 live; offline arms ε = 0.9, 0.8, 0.7, 0.6; τ_max = 1,150;
δ_M = 0.05; β = 1; cutoff 2023-12-31; oracle OpenCitations (denied at run
time); enumerators OpenAlex and Europe PMC; one index page per capture
occasion, emitted cursor-style; intake truncated to Y_CAP; DOI record
universe; structured reader for index pages; claims disabled; frontier,
Û, ψ, the two-conjunct stop test, the ledger and the replay are untouched.

## 3. Full protocol values

All values live in one place, `PROTOCOL` in `scripts/final_exp2c.py`, and
are copied into the frozen `targets.json` when the cohort is frozen.

| Parameter | Value |
|---|---|
| reserve (occasions kept free for web searches and retries) | 60 |
| page size limits | 2 to 100 (100 is OpenAlex's per-page maximum) |
| size strata (citation count at the cutoff) | 3,000–6,000 · 6,000–12,000 · 12,000–24,000 · 24,000–64,000 |
| papers per stratum | originally up to 25 each; since Addendum 2: up to 95 · 5 · 0 · 0 (a frozen list of up to 100) |
| publication year | ≤ 2021 |
| shuffle seed | 20261208 |
| eligibility margin | 0.10 |
| minimum oracle list | 200 citers |
| certified-stop target | 60 (both cohorts together) |

## 4. The one design change: a per-paper page size

**Rule.** Before a paper is run, the two indexes report how many citers
they list for it up to the cutoff (n_OA, n_EP). The page size Y is the
smallest integer in [2, 100] with

    ceil(n_OA / Y) + ceil(n_EP / Y) + 60 ≤ τ_max.

Y is used as the page size of both indexes and as Y_CAP for that run. It
is computed at selection time, written into the frozen `targets.json`,
and never changed afterwards.

**Why.** ψ = Y_CAP·(1+β)·sqrt(2·τ_max·ln(1/δ_M))/N shrinks with the page
size, but the frontier stays hot until every page is issued, so both
walks must fit inside τ_max. The rule takes the smallest page that fits.
This makes ψ roughly the same (about 0.28 to 0.33) for a paper with
3,000 citers and one with 50,000, so the certificate is reachable across
the whole size range instead of one narrow band.

**Consistency with Theorem 1.** Assumption 1(b) needs
|M_t − M_{t−1}| ≤ c_t with c_t known before occasion t. Here
c_t = Y_CAP·(1+β)/N_{t−1} with Y_CAP a constant of the run, fixed before
its first occasion from quantities that are public and independent of the
run's own trajectory. An index page cannot return more than Y rows (the
plug-in also truncates), and every other occasion's intake is truncated
to Y_CAP. This is the same argument as rev 4 §10.2, with Y_CAP indexed by
the run. The theorem is a per-run statement and is unchanged. Rev 4
§10.1, §10.3 and §10.4 apply as written.

**The first five papers** were run at Y = 50 under rev 4. Under the rule
their page sizes would have been 39, 50, 40, 43 and 34. They are not
re-run. They are pooled with the extension and also reported separately
(§8).

## 5. Cohort rule

Applied mechanically by `build_cohort` in `scripts/final_exp2c.py`. No
paper is chosen by hand, and no recall, overlap sample or run outcome is
consulted.

1. **Pool.** OpenAlex works of type article, in the life or health
   sciences, published ≤ 2021, with a DOI and a PMID.
2. **Exclusions.** The five papers of the first cohort and the pilot
   paper (AlphaFold 2).
3. **Strata.** The four size bands of §3, on OpenAlex's citation count
   minus the citations it attributes to years after the cutoff.
4. **Order.** Within each stratum, candidates are sorted by DOI and
   shuffled with the fixed seed.
5. **Test.** Walking each stratum's list in that order, a paper is
   accepted iff
   - (a) **reach**: with Y from §4, u_min + ψ(N_max) ≤ ε − 0.10, where
     N_max = max(n_OA, n_EP) and u_min = 1 − min/max is the singleton
     share if the smaller index were contained in the larger. This uses
     the two public totals only; and
   - (b) **oracle**: OpenCitations returns a citing list that passes its
     self-validation and has at least 200 DOI-registered citers at the
     cutoff.

   A network failure is not an answer about the paper, and it must not
   choose the cohort. (Added 2026-12-08 and revised 2026-12-15, during
   selection and before any paper of the extension was run, because
   OpenCitations limits how much one client may download and then stays
   silent for minutes.)
   - An index that does not answer stops selection; the next run asks
     again.
   - An oracle list that cannot be downloaded leaves the paper
     **waiting**. Broken downloads are resumed and silent spells of up to
     about 15 minutes are waited out first. Selection goes on with the
     other candidates and never stops for this. After three failures in a
     row the oracle is not asked for 20 minutes while candidates are still
     screened on the index totals.
   - A stratum is walked until accepted plus waiting papers reach its
     quota. Waiting papers are asked again on every later run. The cohort
     is frozen only when no paper is waiting, so a paper that becomes
     reachable takes exactly the place it would have had in an undisturbed
     selection.
   - **Unreachable lists are discarded** (experimenter's decision of
     2026-12-15, notebook switch `DROP_UNREACHABLE`, on by default). A
     paper whose list fails, and fails again after the oracle has rested
     20 minutes, is discarded and the next candidate in the seeded order
     takes its place. Such a paper fails criterion (b): without a truth
     list it cannot be graded. The discard depends only on the oracle's
     server, since no extension paper has been run when it happens. Every
     discard is listed with its date in `selection_report.csv`. Six
     failures with no success in between stop the stage instead, so an
     outage cannot empty the candidate list.
   - **Known consequence.** Larger lists fail more often, so within a
     stratum the discards lean toward its larger papers. Strata still fix
     the size range, and substitutes are never chosen by hand: they are
     the next papers of the same fixed-seed shuffle.
6. **Quota.** A stratum stops at its quota of accepted papers or when its
   list ends. The quotas are 95, 5, 0 and 0 (Addendum 2; originally 25
   each).
7. **Run order.** Strata are interleaved (first of each, second of each,
   and so on), so a cohort that stops early still spans all sizes.
8. **Freeze.** The truth table is written with its hash manifest, with
   the targets, page sizes and the audit trail of every candidate
   examined (`selection_report.csv`).

**What the rule conditions on.** Test (a) excludes papers for which the
certificate is out of reach given how differently the two indexes cover
them. The claim under test (recall ≥ 1 − ε whenever a certificate fires)
is unaffected, but the share of papers that certify is **not** an
estimate of how often certification is reachable in general. The number
excluded by (a) is reported.

## 5b. Addendum 2 (2026-12-15): strata 2 to 4 closed

Made during selection, before any paper of the extension was run and
before any recall of the extension existed.

**Why.** The oracle's API limits how much one client may download. Lists
of 1.3 to 2.5 MB (stratum 1) come through; larger ones mostly do not. On
2026-12-15, in three and a half hours, two lists of stratum 2 arrived, ten
downloads failed, and all seven lists asked for in stratum 3 (5 to 10 MB)
failed. Strata 2 to 4 need about 700 MB.

**What changes.**
- Stratum 2 is closed with the 5 papers it had accepted. Strata 3 and 4
  are closed with none. Papers of these strata that were waiting for the
  oracle are neither accepted nor rejected: they are simply not asked.
- Stratum 1 (3,000 to 6,000 citers) supplies the rest: its quota rises
  from 25 to 95. The 25 papers already accepted keep their places, and
  the next ones are the next eligible papers of the same seeded order.
- Nothing else changes: the eligibility rule, the page-size rule, eps,
  tau_max, the stop test, the target of 60 certified stops, the lock.

**What it costs.** The extension no longer spans paper sizes: about 95 of
its papers have 3,000 to 6,000 citers. The guarantee is tested on many
papers, not across sizes; the larger papers are the 5 of stratum 2 and the
pilot. Figure "recall by size" is read with this in mind, and the paper
states it.

**Possible later step.** If a size range is wanted, the truth for strata
2 to 4 can be built from the OpenCitations bulk dump (same data, no API).
That would be a further addendum, and those runs would be reported as a
separate tranche.

**Also.** An empty oracle list for a candidate is treated as "oracle
unreachable", not as "fewer than 200 citers": every candidate has
thousands of citers in both indexes. One such rejection was undone.

## 5c. Addendum 3 (2026-12-16): two tranches and an interim look

Made before any paper of the extension was run.

- **Tranche 1** is frozen now: the 30 papers accepted so far (25 of
  stratum 1 and 5 of stratum 2), in the pre-registered run order.
- **Tranche 2** is the next 70 eligible papers of stratum 1 in the same
  seeded order, selected afterwards by the same rule. Its selection uses
  only the index totals and the oracle's availability, so it cannot
  depend on tranche 1's results. Tranche 1's run order is a prefix of the
  full order.
- The cohort is complete only at 60 certified stops or when both
  tranches have been run. Until then every table and figure is
  **interim**.
- **Interim look.** The experimenter will look at an interim analysis of
  tranche 1 (`ALLOW_INTERIM = True`) to judge whether the result is worth
  completing. This is disclosed in the paper. The stopping point of the
  cohort does not depend on what the interim look shows.

## 5d. Addendum 4 (2026-12-16): the language model

Made before any paper of the extension was run. The first cohort used
OpenAI `gpt-5-mini`. OpenAI has retired that model (the API answers
"model_not_found"), so the extension uses its successor in the same tier,
pinned to the snapshot `gpt-5.4-mini-2026-03-17`. In this experiment the
model only proposes search wording at the start of a run and for follow-up
searches; index pages are read by code, and the estimator, the stop test
and the grading use no model. The pooled table is also reported for the
extension alone, so any difference between the two models is visible.

## 6. Cohort stopping rule and the analysis lock

Papers are run in the frozen order until **60 statistically certified
stops** exist at ε = 0.6 across both cohorts (the first cohort
contributes 3), or the list ends.

This rule looks only at whether a certificate fired, which the agent
decides without the oracle. It never looks at recall. The violation count
among certified stops is therefore not biased by where the cohort stops.

To keep it that way, the analysis stage refuses to open any truth table
until the cohort is complete. An interim look requires setting
`ALLOW_INTERIM = True` by hand and is labelled as interim in every output.

## 7. Infrastructure failures and interruptions

- **A run whose index walk cannot be completed is not a result.** If an
  index refuses access (key missing, usage budget spent) or a page still
  fails after about 15 minutes of retries, the run is aborted. Left to
  finish, such a run would end "abandoned" with a half-walked index,
  which is indistinguishable from an honest abandon. The first five runs
  had no failed page.
- **Handling.** The partial ledger is set aside (kept, never appended
  to), the failure is logged with its reason, and the paper is run again
  from a clean ledger.
- **An interrupted run** (kernel stopped, machine asleep) is handled the
  same way.
- **Why this is not a re-roll.** The abort happens before any stop
  decision, the walk is a deterministic traversal of the two indexes, and
  the restart uses the same frozen page size and parameters. The number
  of aborted and interrupted attempts is reported.
- **No other re-run is allowed.** A finished run stands, whatever its
  outcome.

## 8. Analysis

From the ledgers of both cohorts, offline:

- **Self-tests** S1 (replay reproduces each live certified stop), S2 (stop
  steps monotone in ε), S3 (every run's records join the truth table). A
  failure stops the analysis.
- **Headline (C2).** Per ε arm: papers, certified stops, violations
  (certified stops with recall < 1 − ε against the oracle), and the exact
  one-sided 95% Clopper–Pearson upper bound on the violation rate.
  Reported for both cohorts pooled (the primary result) and for the
  extension alone. The unit is the paper; arms of one paper share a
  ledger and are not independent, so each arm is read on its own.
- **Calibration (C1).** Steps at which Û + ψ was below the share actually
  unseen, over all steps of all runs, with the rev 4 scope caveat (a weak
  audit of Assumption 1(a) under deterministic index walks).
- **Shortfall.** Truth citers never found, and citers found only after a
  stop.
- **Figures.** Calibration; promised against measured recall per arm;
  singleton share against ψ at the end of each run; recall against paper
  size; distribution of the never-found share.
- **Run record.** Page size, occasions, N, f₁, ψ, outcome, recall and
  spurious count per paper; infrastructure failures; selection counts.

## 9. Pre-registered outcomes

- **Supported.** At least 59 certified stops at ε = 0.6 with zero
  violations: the violation rate is below 5% at 95% confidence.
- **Supported, weaker.** Zero violations with fewer than 59 certified
  stops (the list ended first): the bound achieved is reported as is.
- **Violations.** Any violation is reported with its paper, its recall
  and the shortfall split. One violation in 60 gives an upper bound of
  7.7%, which neither confirms nor refutes the 5% budget; three or more
  in 60 would put the point estimate at or above 5% and would be reported
  as evidence against the guarantee in this domain.
- **Calibration failure.** Any step with a claimed bound below the actual
  unseen share is reported with the paper and step.

## 10. Disclosures carried into the paper

- The first cohort was selected by a rule that estimated index overlap
  from a biased sample (Addendum 1) and was run at a fixed page size.
- Recall is measured against OpenCitations. Citers that neither index
  lists are unreachable by design and set the recall ceiling.
- Expected cost: about half an hour and 1,000 index pages per paper;
  roughly 600 of them are OpenAlex list requests (about $0.06 of usage
  per paper, with $1 a day free per key). The estimate rests on the five
  completed runs.

## 11. Sign-off

I have reviewed §4 (design change), §5 (cohort rule), §6 (stopping rule
and lock) and §7 (infrastructure failures).

Supervisor: Nick Koudas (verbal approval, no written signature required)   Date: 2026-12-08
