# D²RAG Conference Paper Blueprint

**Status:** Research blueprint; not a submission-ready manuscript  
**Working title:** **D²RAG: Diagnosis-Conditioned Dual-Stage Adaptation for Evidence Retrieval in RAG Pipelines**  
**Project:** `AH-Riad/Adaptive-RAG-Lab`  
**Primary benchmark:** BEIR FiQA-2018  
**Secondary benchmark candidate:** BEIR SciFact

---

## 1. Executive assessment

The repository contains a coherent research idea and a useful experimental foundation. It does **not yet contain evidence that the second decision stage improves retrieval**. The paper should be shaped around a research question that can be answered honestly, rather than a claim of superiority that the current experiments do not support.

The proposed system makes two sequential retrieval-control decisions:

1. **Pre-retrieval decision:** analyze a query and select an initial retrieval strategy and retrieval depth.
2. **Post-retrieval decision:** assess the returned evidence, diagnose a possible failure, and either retain the current plan, switch retrieval strategy, or expand retrieval depth.

The central question is not simply whether adaptive retrieval is useful. Earlier work already studies query-complexity-based retrieval selection and post-retrieval correction. The more specific question for this project is:

> **Does a diagnosis-conditioned post-retrieval controller add measurable retrieval-quality or quality-cost benefit beyond a pre-retrieval strategy selector and strong fixed retrievers?**

This is a viable question. The current saved results do not answer it positively.

### Current evidence that must be represented accurately

The file `results/logs/fiqa_test_frozen_policy_results.json` records a 648-query FiQA test evaluation using the V5.1 frozen action-policy artifact and the V1 frozen strategy policy. Its saved aggregate metrics are:

| System in saved artifact | Precision@5 | Recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| Dense | 0.1676 | 0.3671 | 0.4341 | 0.3450 |
| BM25S | 0.0975 | 0.2302 | 0.2746 | 0.2092 |
| Hybrid | 0.1673 | 0.3665 | 0.4392 | 0.3474 |
| Single-stage adaptive | 0.1673 | 0.3665 | 0.4420 | 0.3491 |
| D²RAG | 0.1673 | 0.3665 | 0.4420 | 0.3491 |

The D²RAG and single-stage adaptive rows are exactly equal. All 648 saved D²RAG query records have `strategy_action=keep`, `topk_action=keep`, one attempt, and no strategy or Top-K change. This artifact therefore shows no incremental post-retrieval effect.

An exploratory paired bootstrap over the saved query-level nDCG@5 values gives:

| Comparison | Mean Δ nDCG@5 | Exploratory paired 95% bootstrap interval | Interpretation |
|---|---:|---:|---|
| D²RAG − Hybrid | +0.00166 | [−0.00348, +0.00676] | Interval includes zero; no demonstrated gain |
| D²RAG − Dense | +0.00404 | [−0.00029, +0.00861] | Interval includes zero; no demonstrated gain |

These are **exploratory calculations from saved artifacts**, not the final preregistered statistical analysis. The result set is associated with the V5.1 policy, not the corrected V7 pipeline.

The V7 development policy artifact `results/logs/fiqa_dev_action_policy_v7.json` selects `keep` for every exact strategy state, exact Top-K state, and saved hierarchical backoff state. In addition, the V7 development smoke script instantiates the orchestrator without explicitly injecting a V7 controller. The root orchestrator's default controller path still points to `results/logs/fiqa_dev_action_policy_v5_1.json`. The prior 50-query V7 smoke run must therefore **not** be described as a valid execution of the V7 learned policy.

**Conclusion:** the current results support a careful paper design and a new valid evaluation. They do not yet support a claim that D²RAG outperforms single-stage adaptive retrieval.

---

## 2. Proposed title and positioning

### Recommended working title

**D²RAG: Diagnosis-Conditioned Dual-Stage Adaptation for Evidence Retrieval in RAG Pipelines**

Alternative, more conservative title if the final results are mainly diagnostic:

**When Should a RAG Retriever Correct Itself? An Empirical Study of Diagnosis-Conditioned Dual-Stage Retrieval Adaptation**

The first title presents the method; the second presents an empirical question. Keep both until the corrected V7 and cross-dataset results are available.

### Scope statement

The current code implements and evaluates the **retrieval-control layer** of a RAG pipeline. It does not currently run a complete answer generator and does not measure answer faithfulness, answer relevance, groundedness, or hallucination rate. Therefore:

- Say “evidence retrieval for RAG pipelines” or “the retrieval stage of RAG.”
- Do not claim improved answer faithfulness or reduced hallucination.
- Do not claim end-to-end RAG quality unless a generator and answer-level evaluation are added.
- Do not claim adaptive chunking on FiQA: the BEIR benchmark uses native corpus passages as retrieval units in this experiment.

### Research gap and novelty discipline

Do **not** claim that D²RAG is the first framework to combine pre- and post-retrieval decisions, or the first confidence-triggered correction method. Adaptive-RAG already studies query-complexity-based strategy selection. CRAG studies evaluation and correction of retrieved content with an agentic loop and tool selection. CtrlA studies adaptive retrieval timing using LLM internal representations. Recent feedback-adaptation work studies how user/expert feedback changes future RAG behavior.

The defensible potential distinction for D²RAG is narrower:

1. a single, explicit retrieval-control state spanning query type, current strategy, confidence bucket, diagnosis, and retrieval depth;
2. an offline counterfactual policy that estimates the effect of available **internal retrieval actions** (keep, strategy switch, depth expansion) for diagnosed states;
3. a hierarchical state-backoff mechanism with explicit support, gain, win-rate, and harm constraints; and
4. an evaluation of whether the second decision stage improves the quality-cost frontier over the pre-retrieval planner alone.

These are proposed differentiators, not yet established novelty claims. The related-work section must compare the exact control loop and action space with prior systems before the final contribution statement is fixed.

---

## 3. Central research questions and hypotheses

### RQ1 — Pre-retrieval routing

**Does query-conditioned pre-retrieval routing outperform the strongest fixed retrieval strategy on held-out queries?**

- H1: the pre-retrieval planner improves a prespecified primary retrieval metric over the strongest fixed baseline.
- H0: the planner does not improve the primary metric, or any improvement is too small/uncertain to distinguish from query-level variation.

### RQ2 — Incremental value of the second decision

**Does post-retrieval diagnosis-conditioned feedback improve on the pre-retrieval planner at a comparable retrieval budget?**

- H2: the full dual-stage system improves the primary retrieval metric or the quality-cost frontier over the single-stage planner.
- H0: it does not; in particular, the controller may correctly choose to keep the initial plan for most or all queries.

### RQ3 — Why and when does adaptation help?

**Which diagnoses and query conditions produce reliable positive counterfactual gains, and which corrections are harmful or too costly?**

This is a secondary, explanatory question. Report action-level support, positive-gain rate, mean gain, harm rate, latency, and added passages for every action and diagnosis. A no-op policy is a valid outcome if the available actions do not reliably improve retrieval.

### Prespecified primary and secondary outcomes

- **Primary ranking outcome:** macro nDCG@10, because it gives one common evaluation cutoff across candidate retrieval depths and is widely used in BEIR evaluation.
- **Key secondary ranking outcomes:** nDCG@5, Recall@5, Recall@10, MRR@10, and Precision@10.
- **Operational outcomes:** end-to-end retrieval latency, number of retrieval calls, number of returned passages, total retrieved text tokens, retry rate, and action rate.
- **Policy outcomes:** action precision/success rate, mean counterfactual gain, harm rate, KEEP rate, policy coverage, exact/backoff lookup frequency, and unsupported-action rate.
- **Evidence-assessor outcomes:** Brier score, ECE, AUROC/AUPRC, precision, recall, false-accept rate, and false-reject rate for the precisely defined retrieval-hit target.

Do not select the primary metric after looking at test results.

---

## 4. Proposed contributions

Use these as **candidate contributions** in the draft. Retain only those supported by the final experiments and literature review.

1. **A dual-decision retrieval-control formulation.** D²RAG separates the initial query-side retrieval plan from a post-retrieval decision that can retain or revise that plan after inspecting the returned evidence.
2. **A diagnosis-conditioned counterfactual action policy.** The controller uses a compact retrieval state and offline qrels-based counterfactual evaluation to select among KEEP, strategy switching, and retrieval-depth expansion, with explicit support and harm constraints.
3. **A quality-cost evaluation of retrieval correction.** The evaluation separates ranking quality, retrieval coverage, and operational cost, and reports whether post-retrieval corrections add measurable value beyond pre-retrieval routing.

Avoid claiming a new general RAG architecture, a new neural retriever, a new evidence-calibration algorithm, or a full generation-time reasoning system unless those components are developed and tested.

---

## 5. Formal problem formulation

Let:

- `q` be an incoming query;
- `D` be the document corpus;
- `τ(q)` be the query type assigned by the query analyzer;
- `s ∈ {dense, bm25, hybrid}` be a retrieval strategy;
- `K ∈ {3, 5, 8, 10, 15}` be the retrieval depth;
- `R(s, K, q)` be the ordered set of retrieved passages;
- `z` be retrieval-derived evidence features;
- `c = f(z)` be the evidence/retrieval-hit confidence;
- `d = g(q, τ, s, K, z, c)` be the diagnosed retrieval condition.

### Stage 1: pre-retrieval plan

The pre-retrieval policy produces an initial plan:

`(s₀, K₀) = π_pre(q, τ(q))`.

The retriever then returns:

`R₀ = R(s₀, K₀, q)`.

### Stage 2: post-retrieval assessment and correction

The evidence assessor extracts `z`, estimates `c`, and assigns a diagnosis `d`. The controller state is:

`x = (τ, s₀, bucket(c), d, K₀)`.

The available action set is:

- `KEEP`;
- `SWITCH(s')`, where `s'` is another supported retrieval strategy;
- `EXPAND(K')`, where `K' > K₀` and `K'` is supported.

The post-retrieval policy is:

`a = π_post(x)`.

A retry occurs only if the selected action passes the policy and retry guards. The policy must not access qrels at inference time. Qrels are used only offline to evaluate counterfactual actions and fit/select the policy.

### Critical objective correction

The current Top-K evaluator compares `nDCG@K₀` with `nDCG@K'`, so the cutoff changes between the baseline and candidate. The revised policy should evaluate all candidate outputs at the same fixed ranking cutoff (recommended primary: nDCG@10), while separately reporting:

- Recall@K₀ and Recall@K';
- incremental relevant-passage coverage;
- total passages/tokens returned;
- measured retrieval latency and incremental latency.

For strategy switches, compare candidate strategies at the same retrieval depth. For depth expansion, measure the change in the **same-cutoff** ranking metric and the additional relevant coverage/cost. Do not combine a ranking metric at two different cutoffs into one gain value.

A generic quality-cost objective can be written as:

`U(a | x) = Q_fixed-cutoff(R_a) - λ C(R_a)`

where `Q_fixed-cutoff` is the prespecified fixed-cutoff ranking metric and `C` is a measured cost (latency, calls, passage count, or token count). Choose one primary cost definition before final test evaluation. Report the component metrics separately so the trade-off remains interpretable.

---

## 6. Proposed paper structure

### 1. Introduction

1. Retrieval errors can persist when a system commits to one strategy and depth before inspecting the returned evidence.
2. Query-side adaptation and post-retrieval correction address different parts of the control loop.
3. State the gap narrowly: the incremental value and cost of a diagnosis-conditioned internal retrieval correction policy over pre-retrieval routing remain to be measured for this setting.
4. Introduce the research questions and contributions.

### 2. Related Work

Organize by problem, not by a long list of system descriptions:

- Retrieval-augmented generation and evidence retrieval.
- Query-complexity-based adaptive retrieval (e.g., Adaptive-RAG).
- Post-retrieval evaluation and corrective retrieval (e.g., CRAG).
- Confidence/uncertainty-driven adaptive retrieval (e.g., CtrlA and related work).
- Retrieval feedback and policy adaptation (including recent feedback-adaptation settings).
- Information-retrieval evaluation and BEIR.

End with a comparison table covering: decision timing, state signals, action space, whether qrels/reward are used offline, whether it measures cost, and whether it evaluates the incremental value of a post-retrieval controller over a pre-retrieval baseline.

### 3. Problem Definition

Define the retrieval-control setting, state, supported actions, inference constraints, and quality-cost objective. Make clear that query relevance labels are unavailable at deployment time.

### 4. D²RAG Architecture

#### 4.1 Query Analyzer and Initial Planner

Describe query types and the initial strategy/depth policy. Document the deterministic rules actually implemented; do not present the analyzer as a learned classifier unless it becomes one.

#### 4.2 Retrieval Layer

Describe Dense (all-MiniLM-L6-v2), BM25S, and the hybrid ranker/fusion rule. Specify corpus preprocessing, title/body construction, and native BEIR passage units.

#### 4.3 Evidence Assessment

Describe features and the exact target. The existing calibration target is whether at least one qrels-relevant item appears in the top five; call this **top-five retrieval-hit confidence**, not answer-evidence sufficiency.

#### 4.4 Diagnosis and Action Controller

Explain diagnosis priority, action options, retry constraints, and the hierarchical backoff lookup. Include a state/action example.

### 5. Counterfactual Policy Construction

Describe the data used to evaluate each candidate action offline, the utility definition, support thresholds, gain/win/harm criteria, and backoff levels. Explain how train, development, and test data are isolated. Do not use test qrels to choose any action, threshold, or hyperparameter.

### 6. Experimental Setup

- Datasets and split counts.
- Corpus construction and retrieval implementations.
- Embedding model and model revision.
- BM25S settings and hybrid fusion rule.
- Baselines and ablations.
- Metrics and cost measurement.
- Hardware, software versions, random seeds, and run protocol.
- Statistical methods.

### 7. Main Results

Present fixed-cutoff ranking metrics, quality-cost frontier, latency/call counts, and query-level paired statistical results. Report all systems under the same dataset split, corpus, qrels, retrieval depth conventions, and evaluation implementation.

### 8. Ablation Studies

Measure the incremental contribution of each decision layer and each policy component.

### 9. Failure and Trajectory Analysis

Give examples where KEEP was correct, a strategy switch helped, a K expansion helped, or an attempted correction harmed quality. Analyze evidence-assessor false positives/negatives separately from policy errors.

### 10. Limitations and Threats to Validity

Discuss single-domain limitations, retrieval-only scope, heuristic query types/diagnoses, evidence-hit target, benchmark qrels incompleteness, cost proxy validity, and sensitivity to embedding/fusion choices.

### 11. Conclusion

Answer each research question with the observed effect size and uncertainty. Do not end with unsupported claims about broader RAG answer quality.

---

## 7. Experimental design

### Dataset plan

**Primary:** BEIR FiQA-2018.

The local archive contains:

| Split | Queries with qrels | Qrel rows |
|---|---:|---:|
| Train | 5,500 | 14,166 |
| Development | 500 | 1,238 |
| Test | 648 | 1,706 |

The corpus has 57,638 passage records. FiQA is a financial question-answering retrieval task. Preserve the official corpus/query/qrels IDs and record the exact dataset checksum/revision.

**Secondary:** BEIR SciFact is a practical cross-domain check. It contains approximately 5,183 corpus documents and 300 test claims/queries. Its fact-checking/scientific-abstract domain differs from FiQA's financial QA domain. Use the official split and document any difference in preprocessing.

### Split discipline

Recommended final protocol:

1. **Train:** fit the retrieval-hit predictor and construct candidate-action training observations where this can be done without development/test leakage.
2. **Development:** select probability calibration, confidence gates, action constraints, support thresholds, and cost weight. Use grouped validation where multiple strategies or K values for one query appear; never split rows from the same query across train/validation folds.
3. **Test:** evaluate the frozen code, model, policy, cost weight, and thresholds exactly once for the final report. Do not inspect test qrels to revise the policy.

The current repository builds the V7 action policy from development queries and trains/selects the evidence threshold on development samples. That is not test leakage, but it uses development data for several roles. The revised protocol should separate model fitting from hyperparameter/threshold selection more carefully.

### Required baselines

| ID | System | Purpose |
|---|---|---|
| B1 | Dense only | Dense retrieval baseline |
| B2 | BM25S only | Lexical retrieval baseline |
| B3 | Hybrid score fusion | Fixed hybrid baseline |
| B4 | Hybrid reciprocal-rank fusion (RRF) | Robust fusion comparator |
| B5 | Pre-retrieval planner only | Measures query-side routing |
| B6 | Post-retrieval controller only | Measures evidence-side decision without query-side routing, if implementation permits a clean definition |
| B7 | Full D²RAG | Tests incremental dual-stage value |

The strongest fixed baseline must be selected on development data and reported against the test split without changing settings after test evaluation.

### Required ablations

| Ablation | What it tests |
|---|---|
| No post-retrieval controller | Whether stage 2 adds value over stage 1 |
| Diagnosis-agnostic policy | Whether diagnosis improves action selection |
| No confidence gate | Whether evidence confidence contributes |
| Strategy switching only | Contribution of strategy correction |
| Top-K expansion only | Contribution of retrieval-depth correction |
| No cost penalty | Whether the cost term changes decisions |
| Flat lookup vs hierarchical backoff | Whether backoff improves policy coverage/reliability |
| No learned policy (always KEEP) | Reference for the value of action learning |
| Score fusion vs RRF | Sensitivity to hybrid-score scaling/fusion method |

### Metric protocol

Report at least:

- nDCG@5 and nDCG@10;
- Recall@5 and Recall@10;
- MRR@10;
- Precision@10;
- per-query paired differences and 95% paired bootstrap confidence intervals;
- measured latency (median and p95), retrieval calls, returned documents, and retrieved token count;
- action rates and per-action improvement/harm rates.

Use one consistent evaluation implementation, preferably the official BEIR/pytrec_eval-compatible evaluation, and verify a sample of query rankings manually against qrels. Keep macro-averaged query metrics clearly distinguished from micro-averaged metrics.

### Statistical protocol

- Pair all system comparisons by query ID.
- Use paired bootstrap resampling of queries (not independent samples of system aggregates), with a fixed seed and at least 10,000 replicates.
- Report mean/median effect, 95% CI, win/tie/loss counts, and a paired significance test where appropriate.
- Correct for multiple comparisons in the ablation family or designate a small number of primary comparisons.
- Report action-level confidence intervals only when there is sufficient independent query support.

---

## 8. Critical implementation and methodology fixes before the final experiments

This is the priority order. Do not tune thresholds to force the policy to act.

### P0 — Correct the V7 policy wiring

1. Make the V7 smoke/evaluation script explicitly inject the V7 `FeedbackController` and exact V7 artifact path.
2. Add a policy schema/version check. If a controller expects V7 but receives a V5.1 artifact, fail loudly rather than silently returning KEEP.
3. Make the orchestrator's policy path explicit in the experiment configuration; avoid hidden defaults.
4. Add a publication gate that asserts the loaded artifact version and path in the run manifest.
5. Store the exact policy-file checksum in each results artifact.

### P0 — Re-run and save a valid V7 development trajectory

1. Rebuild the V7 policy only after finalizing the evidence target and action objective.
2. Run the full 500-query FiQA development split, not just 50-query smoke.
3. Save per-query initial/final strategy, K, confidence, diagnosis, chosen action, policy lookup level, action support, action gain, attempts, latency, and ranking metrics.
4. Save all candidate counterfactual action values, including rejected candidates and rejection reasons.
5. Report how often the controller chooses KEEP because KEEP is best versus because there is no supported candidate.

### P0 — Rework the evidence assessor target and validation

1. State the current target precisely: **at least one qrels-relevant passage in the top five**.
2. Do not call it “sufficient answer evidence.” That target would require answerability or evidence-sufficiency annotations and/or a generation-based evaluation.
3. Fit the predictor on train queries; calibrate/select thresholds on development queries.
4. Keep all strategy/K observations from one query within the same fold/split.
5. Report AUPRC, Brier, ECE, precision/recall, false accepts, and false rejects; compare with simple heuristic gates.
6. Represent unavailable dense/BM25 agreement separately from genuine zero agreement (e.g., a missingness flag).

### P0 — Repair the Top-K action objective

1. Evaluate all outputs at a common nDCG cutoff (primary nDCG@10).
2. Separately report Recall@K and incremental relevant passages as K increases.
3. Measure actual retrieval latency and context/token cost; a linear `K/current_K` proxy can be a secondary sensitivity analysis, not the only cost measure.
4. Rebuild counterfactual candidate gains and the V7 policy after this change.

### P1 — Validate the hybrid retrieval implementation

1. Verify the L2 norms of the saved all-MiniLM corpus vectors once the embedding `.npy` file is available. The official model package includes a `Normalize` module, so lack of normalization is not a confirmed defect; test the actual saved vectors.
2. Log dense-score and BM25-score distributions by query before fusion.
3. Compare current weighted score fusion with RRF and at least one documented score-normalization baseline.
4. Add ranking regression tests for missing-modality documents, ties, empty results, and duplicate document IDs.
5. Record the fusion alpha and any normalizer parameters in each run manifest.

### P1 — Make action costs real

1. Measure strategy-switch and Top-K expansion latency separately.
2. Include number of retrieval invocations and passage/token volume in the controller objective or report them as constrained resources.
3. Do not describe the controller as cost-aware unless those costs affect action selection and the measured frontier is reported.

### P1 — Make benchmark evaluation standard and reproducible

1. Add nDCG@10 and the BEIR-standard metric family rather than reporting only @5.
2. Verify results with BEIR's evaluation implementation (or a validated equivalent) and document any differences from the current custom metric implementation.
3. Keep native FiQA passage IDs; do not introduce a chunking experiment in the middle of the main benchmark comparison.
4. Remove any code path that disables TLS certificate verification for dataset downloads.
5. Pin direct dependencies, model revision, dataset revision/checksum, Python version, hardware, and seeds.
6. Save a machine-readable config and query-level results for every run.

### P2 — Generalization and robustness

1. After the FiQA protocol is frozen, evaluate the same methodology on SciFact without retuning on its test queries.
2. Report the domain shift explicitly; FiQA and SciFact are different retrieval tasks.
3. Consider a further dataset only if the full second-dataset protocol is stable and resources permit.

---

## 9. Current implementation-to-paper claim map

| Proposed paper statement | Current support | Action before writing as a finding |
|---|---|---|
| D²RAG has pre- and post-retrieval decision stages | Present in architecture/code | Verify end-to-end V7 policy wiring |
| Query-side routing selects among Dense/BM25/Hybrid | Present, using heuristic query types and policy mapping | Describe exact rules; evaluate against fixed baselines |
| Evidence assessor predicts retrieval success | Logistic model and evidence features exist | Define as top-five retrieval-hit prediction; revalidate out of sample |
| Diagnosis-conditioned controller chooses corrections | V7 builder/controller exist | Fix V7 artifact loading and test with valid development trajectories |
| Policy avoids harmful corrections | V7 filters on gain/win/harm thresholds | Recompute under corrected objective and report uncertainty |
| D²RAG improves FiQA retrieval | Not supported by saved test artifact | Requires valid frozen V7 test experiment and statistical evidence |
| D²RAG is cost-aware | Only partly supported; strategy-switch costs do not currently drive the evaluator's action utility and no end-to-end latency is saved | Integrate measured cost into selection or narrow the claim |
| D²RAG improves generated answers or reduces hallucinations | Not implemented/evaluated | Add generator and answer-level evaluation or omit the claim |
| D²RAG generalizes across domains | Not established | Add a second benchmark, e.g. SciFact |

---

## 10. Provisional abstract (results intentionally withheld)

Retrieval-augmented generation (RAG) systems depend on retrieving relevant external evidence, yet a retrieval pipeline often commits to a strategy and retrieval depth before observing the returned passages. Query-conditioned routing can adapt the initial retrieval plan, while post-retrieval correction can respond to weak evidence; however, the incremental value and operational cost of combining these decisions must be measured against a strong single-stage baseline. We present **D²RAG**, a dual-decision framework for retrieval adaptation in RAG pipelines. A query-side planner selects an initial retrieval strategy and depth from dense, lexical, and hybrid options. After retrieval, an evidence assessor estimates retrieval-hit confidence and a diagnosis-conditioned controller selects whether to retain the current plan, switch strategy, or expand retrieval depth. The controller uses an offline counterfactual policy with hierarchical state backoff and explicit support and harm constraints. We evaluate the retrieval-control component on BEIR FiQA-2018 against fixed Dense, BM25S, and hybrid retrievers and a pre-retrieval-only adaptive baseline. The evaluation reports fixed-cutoff ranking quality, retrieval coverage, action-level outcomes, and measured retrieval cost. **The final performance claims will be inserted only after the corrected V7 policy has been evaluated on a frozen held-out test split.**

This is a working abstract, not a final abstract. If the corrected experiment finds no incremental improvement, the paper should state that result and explain the observed limits of confidence/diagnosis-driven correction.

---

## 11. Related-work anchors to read and cite

1. **Lewis et al. (2020), Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.** Establishes the RAG setting and the role of retrieved non-parametric knowledge.
2. **Thakur et al. (2021), BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.** Establishes BEIR and the need for broad retrieval evaluation.
3. **Jeong et al. (2024), Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity.** A close pre-retrieval adaptive strategy baseline.
4. **Yan et al. (2026), Corrective Retrieval Augmented Generation.** A close post-retrieval correction framework; compare its evaluator, tool/action space, and control loop carefully.
5. **Liu et al. (2025), CtrlA: Adaptive Retrieval-Augmented Generation via Inherent Control.** Relevant confidence/uncertainty-driven adaptive retrieval work.
6. **Bang et al. (2026), Feedback Adaptation for Retrieval-Augmented Generation.** Relevant feedback-adaptation evaluation, but its problem setting concerns feedback propagation to future queries rather than only per-query retrieval correction.

The final related-work section needs a broader search and a structured comparison table. The items above are anchors, not a complete literature review.

---

## 12. Submission-readiness gate

Do not submit until all items below are true:

- [ ] V7 controller loads the V7 policy artifact explicitly and validates its schema/version.
- [ ] V7 development trajectories are saved at query level and show actual policy decisions.
- [ ] Evidence-hit prediction is fitted and calibrated with query-grouped train/development separation.
- [ ] The Top-K objective uses one common ranking cutoff and reports coverage/cost separately.
- [ ] Dense, BM25S, weighted hybrid, and RRF baselines are reproduced with the same corpus and metric implementation.
- [ ] Full FiQA test is run once with frozen settings and saved configuration/checksums.
- [ ] A second BEIR dataset is evaluated with no test-driven tuning.
- [ ] Paired statistical analysis is complete for primary comparisons.
- [ ] Latency, retrieval-call count, passage/token volume, and action outcomes are reported.
- [ ] Ablations isolate pre-retrieval, post-retrieval, diagnosis, confidence, and cost components.
- [ ] Related work includes current post-retrieval correction systems and distinguishes D²RAG accurately.
- [ ] The paper makes no generation-quality or hallucination claims without generation experiments.
- [ ] Code, environment, data provenance, model revision, run manifests, and query-level results are reproducible.

**Present decision:** The paper has a defensible research question and a draftable structure. The project is **not yet submission-ready**, because the core incremental benefit of the second decision stage has not been demonstrated and the V7 evaluation path is currently miswired.

---

## References and resources

- Lewis, P. et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS. https://proceedings.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html
- Thakur, N. et al. (2021). *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models*. NeurIPS Datasets and Benchmarks. https://openreview.net/forum?id=wCu6T5xFjeJ
- Jeong, S. et al. (2024). *Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity*. NAACL. https://aclanthology.org/2024.naacl-long.389/
- Yan, S.-Q. et al. (2026). *Corrective Retrieval Augmented Generation*. Findings of IJCNLP-AACL 2026. https://aclanthology.org/2026.findings-aacl.151/
- Liu, H. et al. (2025). *CtrlA: Adaptive Retrieval-Augmented Generation via Inherent Control*. Findings of ACL 2025. https://aclanthology.org/2025.findings-acl.652/
- Bang, J. et al. (2026). *Feedback Adaptation for Retrieval-Augmented Generation*. Findings of ACL 2026. https://aclanthology.org/2026.findings-acl.1419/
- BEIR dataset documentation: https://github.com/beir-cellar/beir/wiki/Datasets-available
- FiQA dataset card and statistics: https://huggingface.co/datasets/irds/beir_fiqa
- SciFact dataset card and statistics: https://huggingface.co/datasets/BeIR/scifact
- all-MiniLM-L6-v2 Sentence Transformers module configuration: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/main/modules.json
