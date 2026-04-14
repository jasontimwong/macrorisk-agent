# MacroRisk-Agent

**A Retrieval-Augmented Multi-Agent Framework with Deterministic Validation Gates for Auditable Stress Testing**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

## Overview

MacroRisk-Agent is a multi-agent architecture that addresses three core challenges in deploying LLM-based systems for high-stakes decision support: **hallucination control** in structured output generation, **coupling of semantic reasoning with deterministic numerical simulation**, and **end-to-end auditability** of multi-step agentic workflows.

The framework is instantiated in the domain of financial stress testing, integrating:

1. **RAG-grounded scenario generation** with deterministic validation gates (92.6% validity rate, 0% hallucination rate)
2. **Constraint-coupled multi-agent simulation** with endogenous feedback loops (52% additional systemic loss vs. one-pass baselines)
3. **Counterfactual re-simulation framework** for intervention validation (68.6% top-1 decision success rate)

<p align="center">
  <img src="../figure02.png" width="90%" alt="MacroRisk-Agent Architecture"/>
</p>

## Key Results

| Metric | MacroRisk-Agent | Best Baseline | Improvement |
|--------|:-:|:-:|:-:|
| Scenario Validity (Pass@Gate) | 92.6% | 78.4% | +14.2 pts (p<0.001) |
| Hallucination Rate | 0.0% | 22.2% | -22.2 pts |
| Systemic ES₉₉ Amplification | 1.52× | 1.38× | +0.14 (p<0.01) |
| Mechanism Attribution F1 | 85.4% | 60.4% | +25.0 pts (p<0.001) |
| Intervention Success@1 | 68.6% | 61.4% | +7.2 pts (p<0.01) |
| Explanation Faithfulness | 83.6% | 77.8% | +5.8 pts (p<0.05) |

## Architecture

MacroRisk-Agent decomposes the stress-testing workflow into specialized agents:

```
┌─────────────────────────────────────────────────────────┐
│                    Interface Layer                        │
│         (Configuration, Dashboards, Audit Reports)       │
├─────────────────────────────────────────────────────────┤
│                                                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │   Scenario    │  │    Market     │  │  Participant  │  │
│  │   Architect   │──│   Dynamics    │──│    Agents     │  │
│  │   (LLM+RAG)  │  │   Engine      │  │  (N agents)   │  │
│  └──────────────┘  └──────────────┘  └──────────────┘  │
│         │                  │                  │          │
│         ▼                  ▼                  ▼          │
│  ┌──────────────────────────────────────────────────┐   │
│  │          Shared Financial Environment             │   │
│  │    (Risk Factors, Prices, Liquidity States)       │   │
│  └──────────────────────────────────────────────────┘   │
│         │                                    │          │
│         ▼                                    ▼          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │     Risk      │  │  Supervisory  │  │  Explanation  │  │
│  │   Analytics   │──│   & Policy    │──│    Agent      │  │
│  │              │  │    Agent      │  │              │  │
│  └──────────────┘  └──────────────┘  └──────────────┘  │
│                                                          │
├─────────────────────────────────────────────────────────┤
│              Data & Knowledge Substrate                   │
│   (FRED, Yahoo Finance, Crisis Library, Regulatory Base) │
└─────────────────────────────────────────────────────────┘
```

### Endogenous Feedback Loops

The simulation explicitly models four amplification channels:
- **Fire-sale loops**: Forced selling → price impact → losses → further selling
- **Margin spirals**: Volatility↑ → margin calls↑ → liquidation → more volatility
- **Liquidity spirals**: Spreads↑, depth↓ → execution cost↑ → accelerated liquidation
- **Overlapping-holdings spillovers**: Common assets couple institutions via coordinated selling

## Installation

### Requirements

- Python 3.10+
- OpenAI API key (for LLM-based scenario generation)

### Setup

```bash
git clone https://github.com/macrorisk-agent/macrorisk-agent.git
cd macrorisk-agent
pip install -r requirements.txt
```

### Environment Variables

```bash
export OPENAI_API_KEY="your-api-key-here"
```

> **Note**: All LLM-generated outputs are cached in the repository. You can reproduce all experiments without API access by using `--use-cached` flag.

## Project Structure

```
macrorisk-agent/
├── config/
│   ├── default_config.yaml          # Main configuration
│   └── schema_template.json         # Scenario constraint schema
├── data/
│   ├── download_data.py             # Data download script
│   ├── crisis_library/
│   │   └── crisis_events.json       # 150 curated crisis events
│   ├── portfolios/
│   │   └── synthetic_portfolios.json # 10 synthetic institutional portfolios
│   └── cached_outputs/              # Cached LLM outputs for reproducibility
├── src/
│   ├── scenario_agent/
│   │   ├── prompts.py               # Prompt templates (S1, S2, S3)
│   │   ├── retrieval.py             # RAG pipeline (LangChain + FAISS)
│   │   ├── validation_gates.py      # Schema, Plausibility, Consistency gates
│   │   └── generation.py            # Scenario Architect (Algorithm 2)
│   ├── market_dynamics/
│   │   ├── factor_engine.py         # Factor path simulation
│   │   └── liquidity_engine.py      # Liquidity state engine (Eqs. 6-8)
│   ├── agents/
│   │   ├── participant_agent.py     # Institution agents (Algorithm 3)
│   │   └── agent_population.py      # Population manager
│   ├── risk_analytics/
│   │   ├── portfolio_metrics.py     # VaR, ES, drawdown, attribution
│   │   └── systemic_metrics.py      # System-level risk metrics
│   ├── supervisory/
│   │   ├── intervention.py          # Intervention generation
│   │   └── counterfactual.py        # Counterfactual re-simulation
│   ├── explanation/
│   │   └── report_generator.py      # Audit-ready report generation
│   └── simulation/
│       └── engine.py                # Main simulation engine (Algorithm 1)
├── experiments/
│   ├── run_rq1.py                   # RQ1: Scenario generation quality
│   ├── run_rq2.py                   # RQ2: Systemic propagation
│   └── run_rq3.py                   # RQ3: Actionable controls
├── tests/
├── requirements.txt
├── setup.py
├── LICENSE
└── README.md
```

## Quick Start

### 1. Download Market Data

```bash
python data/download_data.py
```

Downloads FRED series (DGS2, DGS10, BAMLH0A0HYM2, DEXUSEU, VIXCLS) and Yahoo Finance tickers (SPY, QQQ, IEF, HYG, GLD, USO) for 2007-2024.

### 2. Run End-to-End Stress Test

```bash
python -m src.simulation.engine \
    --config config/default_config.yaml \
    --objectives "Severe liquidity stress with rapid spread widening and margin spirals" \
    --replications 100
```

### 3. Reproduce Paper Experiments

```bash
# RQ1: Scenario Generation Quality (Suite B, 500 attempts)
python experiments/run_rq1.py --config config/default_config.yaml --use-cached

# RQ2: Systemic Propagation (Suite A, 16 scenarios × 1000 MC paths)
python experiments/run_rq2.py --config config/default_config.yaml --use-cached

# RQ3: Actionable Controls (Suite C, 50 scenarios)
python experiments/run_rq3.py --config config/default_config.yaml --use-cached
```

## Core Components

### Scenario Architect Agent (Algorithm 2)

The RAG-grounded constrained generation pipeline:

1. **Evidence Retrieval**: Top-20 with MMR re-ranking (λ=0.7) from crisis library
2. **Narrative Generation**: LLM synthesizes coherent stress narrative (temperature=0.7)
3. **Schema Generation**: Structured constraint object Ω_s in JSON (temperature=0)
4. **Validation Gates**:
   - **Schema Gate** (Def. 1): All required fields present with correct types
   - **Plausibility Gate** (Def. 2): Shocks within 99th percentile of historical data
   - **Consistency Gate** (Def. 3): Risk-off coherence rules C1-C4
5. **Repair Loop**: Failed scenarios repaired via LLM (max K retries)

### Market Dynamics Engine

Scenario-conditioned factor evolution with endogenous liquidity:

- Factor paths: `x_{t+1} = μ_s(t, x_t) + Σ_s(t, x_t) · ε_{t+1}`
- Price impact: `impact_t(a) = κ · |q_t(a)| / depth_t(a)`
- Spread dynamics: `spread_{t+1} = spread_t · exp(η_s · |q_t| / depth_t) · ω_s`
- Depth dynamics: `depth_{t+1} = depth_t · exp(-η_d · |q_t| / V_mkt) · ω_d`

### Participant Agents (Algorithm 3)

Priority-ordered trigger cascade:
1. **T1 - Leverage**: Deleverage when leverage exceeds cap
2. **T2 - Margin**: Meet margin calls by liquidating cheapest-to-deliver
3. **T3 - Risk**: Reduce VaR exposure when risk limits breached
4. **T4 - Liquidity**: Raise liquidity by selling most-liquid assets first

### Counterfactual Re-simulation

Validates interventions under identical scenario constraints:
- `ΔΦ(a) = E[Φ(post(a))] - E[Φ(pre)]`
- Reports risk reduction, side effects, and mechanism attribution

## Data Sources

| Source | Series | Role |
|--------|--------|------|
| FRED | DGS2, DGS10, BAMLH0A0HYM2, DEXUSEU, VIXCLS | Risk factor calibration |
| Yahoo Finance | SPY, QQQ, IEF, HYG, GLD, USO | Asset price proxies |
| Curated Library | 150 crisis events | RAG evidence grounding |
| Synthetic | 10 institutional portfolios | Agent initialization |

**Calibration period**: 2007-2019 | **Evaluation period**: 2020-2024

## Reproducibility

All experiments use fixed random seeds (base seed = 42). Each run stores a reproducibility record:

```
R = {scenario_id, schema_hash, evidence_ids, model_versions,
     template_id, parameters, random_seeds}
```

LLM-generated outputs are cached in `data/cached_outputs/` to enable full reproduction without API access.

## Configuration

Key parameters in `config/default_config.yaml`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `llm.model` | gpt-4o-2024-08-06 | LLM backbone |
| `simulation.horizon` | 21 | Stress horizon (trading days) |
| `simulation.monte_carlo_paths` | 1000 | MC replications per scenario |
| `simulation.num_institutions` | 10 | Number of participant agents |
| `retrieval.top_k` | 20 | RAG retrieval depth |
| `validation.max_retries` | 5 | Max repair attempts per scenario |

## Cost

Total API cost for the full experimental suite (RQ1-RQ3): approximately **$180 USD** using GPT-4o. Cost-sensitive experiments with GPT-4o-mini show <3% degradation at ~10× lower cost.

## Citation

If you use MacroRisk-Agent in your research, please cite:

```bibtex
@article{liu2025macroriskagent,
  title={MacroRisk-Agent: A Retrieval-Augmented Multi-Agent Framework with
         Deterministic Validation Gates for Auditable Stress Testing},
  author={Liu, Yan and Shangguan, Junyi and Wang, Qianyi and Xu, Shangfei},
  journal={Scientific Reports},
  year={2025}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Market data from [FRED](https://fred.stlouisfed.org) and [Yahoo Finance](https://finance.yahoo.com)
- Crisis event narratives sourced from Federal Reserve, BCBS, and Bank of England publications
- This work was supported by Shenzhen Philosophy and Social Sciences Planning Project (SZ2025D052)
