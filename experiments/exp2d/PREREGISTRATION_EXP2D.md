# PREREGISTRATION: Experiment 2-D, the stopping guarantee on a full cohort

**Status.** Written 2026-12-25, before any candidate was selected, any part
of the dump was downloaded and any run of this cohort was made. The change
of the oracle's source to the bulk dump was agreed with the supervisor
(Nick Koudas) in the week of 2026-12-14, as reported by Zhe Wang. He
reviewed this document and agreed to it before the first run (reported by
Zhe Wang on 2026-12-26). If anything is changed after the
cohort is frozen, it is added below as a dated addendum.

It replaces the plan to finish the Exp 2-C extension (tranche 2). Runs
already made for Exp 2-C stay as they are and are reported beside this
cohort (§7), whatever they show.

## 1. Question

Theorem 1 (webaggr.pdf §3.2): with probability at least 1 − δ_M, the bound
Û_t + ψ is at least the true missing share U_t **at every step t of the
run**, so the agent may stop at any moment it likes and trust the bound.
Does this hold on real tasks, with δ_M = 5%?

## 2. What is the same as in Exp 2-C

The query (all DOI-registered works that cite a target paper, up to
2023-12-31), the agent, the two indexes it walks (OpenAlex, Europe PMC), the
estimator, ψ, the stop test, and every number: ε = 0.6 live, offline arms
0.9, 0.8, 0.7, 0.6, τ_max = 1,150, δ_M = 0.05, β = 1, 60 reserve occasions,
page size (= Y_CAP) set per paper before its run by the same rule, the same
four size bands, the same eligibility rule with margin 0.10, at least 200
true citers. A test in the suite checks these against Exp 2-C's protocol.

## 3. The oracle: same database, read from files

OpenCitations is still the oracle and still closed to the agent. Its API
cannot deliver long citing lists, so the lists are now read from its bulk
dump.

| Part | Release | Identifier |
|---|---|---|
| Citations (CSV, 2.56 billion rows) | July 2026 | doi:10.6084/m9.figshare.24356626.v8 |
| OMID index (which id belongs to which DOI) | July 2026 | doi:10.6084/m9.figshare.24427156.v4 |
| Fallback for the OMID index only | February 2026 | doi:10.5281/zenodo.18980639 |

- **Same scope rules** as the API driver: a citing work counts if it has a
  DOI and its creation year is at most 2023. Rows without a DOI or a date
  are left out and counted.
- **One improvement.** A work can have several DOIs (a preprint and its
  journal version) and can be filed under several internal ids. The answer
  key keeps one entry per work with all its DOIs, and finding any of them
  counts as finding the work. Exp 2-C used the first DOI only.
- **Gate.** Before any run, the five pilot papers' citing lists are rebuilt
  from the dump and compared with the lists the API gave. If any list
  agrees by less than 95% in either direction, no run is started.
- Every file is checked against its published MD5 checksum.

## 4. Choosing the papers

Applied by code, from public totals only. No paper is picked by hand.

1. **Pool.** OpenAlex articles of **any** research field (Exp 2-C: life and
   health sciences only), published up to 2021, with a DOI and a PMID.
   Europe PMC can only list citers of papers it knows by PMID, so the pool
   still leans towards biomedicine.
2. **Exclusions.** All papers of the earlier cohorts, and the pilot paper.
3. **Size bands.** 3,000 to 6,000, 6,000 to 12,000, 12,000 to 24,000 and
   24,000 to 64,000 citers at the cutoff.
4. **Fields take turns.** Within a band, papers are grouped by OpenAlex
   research field. The fields are put in a random order, each field's papers
   too (seed 20261225), and then one paper is taken from each field in turn.
   This spreads the cohort over as many fields as possible.
5. **Eligibility.** A paper is kept if a certificate is arithmetically
   possible from the two indexes' totals, u_min + ψ ≤ 0.50. Up to 45 papers
   are kept per band.
6. **Answer key.** Papers with fewer than 200 true citers are dropped.
7. **Freeze.** The bands take turns until 100 papers are listed. A band that
   runs out leaves its places to the others. The list, the page sizes and
   the answer keys are frozen with their hashes before the first run.

## 5. Runs and when they end

- Papers are run in the frozen order, up to three side by side, until **60
  certified stops** exist or the list ends. Every run that was started is
  finished and counted.
- This rule looks only at whether the agent certified, never at recall.
- **Results stay locked** until the cohort is complete.
- **A technical failure is not a result.** If an index cannot be walked to
  its end, or the run's process dies, the paper starts again from an empty
  ledger, up to 5 times. After that it is set aside and reported. A finished
  run is never repeated.
- **Outages are waited out.** If the language model or the web search does
  not answer, the run waits. If a web search or the reading of one web page
  fails for good, it counts as having found nothing. That can only lower
  recall and does not enter the bound's favour.
- **One prompt is shortened.** The follow-up prompt lists all citing DOIs
  found so far. For the largest papers this no longer fits the model's
  input, so the list is cut to its first 60,000 characters. The language
  model (`gpt-5.4-mini-2026-03-17`) only proposes web searches and reads
  ordinary web pages. It takes no part in walking the indexes, in the
  estimator, in the stop test or in the grading.

## 6. Primary analysis: Theorem 1

One trial per finished run, **certified or not**: was Û_t + ψ below U_t at
any step? This is the theorem's own statement. The result is the number of
runs in which it failed and the exact one-sided 95% Clopper–Pearson upper
limit on the failure rate. With no failure, 59 runs are needed for a limit
below 5%.

*Why this is new.* Exp 2-C counted only certified stops. The theorem makes a
claim about every step of every run, so runs that end without a certificate
test it just as well.

## 7. Secondary analyses

- **Stopping rule.** Certified stops whose recall is below 1 − ε, for each
  arm, with the same upper limit. Arms of one run are not independent; each
  is read on its own.
- **Safety margin.** For each run the largest value of U_t / (Û_t + ψ) over
  the steps where the bound is below 1.
- **Diversity.** Recall at certified stops by research field and by size.
- **All runs ever made.** The primary table again with every finished run of
  Exp 2-C whose ledger is on the machine. None is left out.

## 8. How the outcome will be read

| Outcome | Reading |
|---|---|
| No run fails and the upper limit is below 5% | The theorem is supported at its stated level |
| No run fails but the limit is 5% or more | Supported, with too few runs for the stated level |
| At least one run fails | Reported with paper, step and size of the failure. Up to 5% of runs may fail under the theorem; a rate whose limit exceeds 5% does not confirm it |

## 9. Limits stated in advance

- **The bound is cautious.** In the five pilot runs the true missing share
  never used more than 25% of the bound. The experiment can show that the
  bound is valid. It cannot show that it is tight, and the safety-margin
  figure is there to say so.
- **Assumption 1(a)** (the estimate does not drift downward on average) is
  tested only for this kind of search, two large indexes walked page by
  page.
- **Eligibility** means that the share of certified runs is not a success
  rate for papers in general. The number of papers turned away is reported.
- **The oracle is not perfect.** Works that OpenCitations does not list are
  not counted as found, even when the agent found them. They are reported as
  extra.

## Addendum 1 (2026-12-26): 200 papers, all of them run

Decided by Zhe Wang on 2026-12-26 to make the conclusion stronger and able
to stand a few failures. Written without knowledge of any result of this
cohort. The program records in `data/truth/cite_v3/targets.json` how many
runs were finished and whether results had been shown at the moment the
cohort was enlarged, and the report repeats it if they had.

**What changes**
- §4 step 5: up to 110 eligible papers per size band (was 45).
- §4 step 7: the list holds up to 200 papers (was 100). It is the same walk
  through the same seeded order, continued. Papers already frozen keep their
  places, page sizes and answer keys, and finished runs are kept.
- §5: **every listed paper is run.** The early end at 60 certified stops is
  dropped, so the number of runs is fixed in advance.
- §8, replacing the table there. A theorem that allows failure in 5% of runs
  is not refuted by a single failure, so the reading depends on the limit:

| Outcome | Reading |
|---|---|
| The upper 95% limit on the failure rate is below 5% | Supported at the stated level. Every failure is reported with paper, step and size |
| No failure, but the limit is 5% or more | Supported, with too few runs for the stated level |
| At least one failure and the limit is 5% or more | Not clearly supported |

With 200 runs the limit is 1.5% with no failure, 2.3% with one, 3.1% with
two and 4.5% with four. Five failures would exceed 5%.

**What stays.** The agent, every parameter of §2, the oracle, the
eligibility rule, the primary analysis (one trial per finished run) and the
lock on results until the last run.
