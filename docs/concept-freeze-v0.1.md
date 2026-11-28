# Relational Tool Memory — concept freeze v0.1

> 역사적 스냅샷 (원문 복원 전). 현재 기준은 [v0.3](concept-freeze-v0.3.md)과 [원문 기반 사고 리니지](thought-lineage.md)이다. 아래 최초 재구성의 발상 순서·귀속을 최신 결론으로 사용하지 않는다.
Date: 2026-11-28. Status: historical concept snapshot, not validated novelty or final algorithm.

## Provenance and thought lineage
Reconstructed from the 2026-11-27 discussion; full transcript was not recovered. User's initial idea: represent tools, fields, units and supplied data in a graph and let the agent select relevant tools and fields. SchemaRouter (https://arxiv.org/abs/2608.21375) instead also delegated ranking, concept matching and field projection to its algorithm. Earlier discussion identified overlap with semantic service descriptions (OWL-S, W3C WoT), tool retrieval and tool knowledge graphs; graph necessity was not established. The new research direction is not a claim that SchemaRouter failed, nor a continuation of its routing algorithm.

User's explicit later principle: establish provisional hypotheses from observations, revise patterns when new facts arrive. Example: recurring nighttime API failure initially attributed to expired credentials, with later evidence potentially changing the explanation. The exact remainder of this example was not recovered. Do not present inferred intermediate steps as verbatim history.

Reconstructed conceptual transition (interpretation, not verbatim): static declared capability → experienced behavior → contextual relations → competing explanations → evidence-driven revision → reusable knowledge for agent decisions.

## Frozen problem statement
Can a tool-using agent benefit across independent tasks from an external, revisable memory of contextual tool behavior and relations, rather than merely static specifications or replayed trajectories? Preserve observations separately from hypotheses; allow later contradictory evidence to narrow, supersede or retract a hypothesis. The agent remains the decision maker. Graph storage is optional and its necessity must be tested. No claim of causal identification from correlation alone.

## Non-goals and open decisions
No new router, no mandatory graph database, no mandatory model training, no claim that memory alone is novel. Exact relation vocabulary, storage architecture, update rules, uncertainty, forgetting, scope, active probing and retrieval contracts remain open. Distinguish declared schema facts, measured observations, correlations and causal claims. Never persist raw credentials or perform unsafe probes. Freeze this snapshot; amendments must be separate versioned documents.

## Prior art and novelty gate
- Gao et al., ToolMaster, https://arxiv.org/html/2601.12762v1 (2026), §§3–5: teacher-generated trial and execution traces, SFT then GRPO; hypothesis-guided probing and within-task correction are already explicit. Its published formulation does not specify the proposed cross-task external revision store. This is an architectural distinction, not proof of novelty.
- Xiao et al., ToolMem, https://arxiv.org/abs/2510.06664 (2025): learns and retrieves tool capability memories from previous interactions. More directly threatens the cross-task memory claim. Full mechanism audit pending.
- Rethinking the Role of Tool Graph Memory in Multi-Turn Tool Use, https://arxiv.org/abs/2610.21571 (2026): reported weak gains from transition graph memory, extra calls and stronger textual insight alternative. Abstract-level evidence; verify original experiments.
- OWL-S, W3C WoT, Reflexion, belief revision (AGM), Bayesian model learning, causal inference, nonstationary contextual bandits and model-based RL are required comparison families; detailed review pending.

## Gate
Do not assert originality or start production implementation before prior-art audit, operational definition, controlled benchmark design, and falsification criteria. If simple textual or statistical memory matches the proposed approach, remove unnecessary graph structure; if existing work already covers the mechanism, narrow or stop the project.
