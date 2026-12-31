# Architecture

One command, two registries, no server and no database.

## Layers

| Layer | State |
|---|---|
| Front-end | CLI: `cfb <noun> <verb>`. Exit 0 ok, 1 bad input, 2 bad usage |
| Back-end | No database. `Dataset` objects in memory |
| Middleware | `run.py` splits, fits, scores and ranks |
| Middleware: AI | No LLM. Models are scikit-learn style estimators |
| Infrastructure | A Python package and GitHub Actions |

```mermaid
graph LR
  subgraph FE[Front-end]
    CLI[cfb CLI]
  end
  subgraph MW[Middleware]
    RUN[run.py]
    MET[metrics.py]
  end
  subgraph BE[Back-end]
    DS[Dataset registry]
  end
  subgraph AI[Models]
    MD[Model registry]
  end
  CLI --> RUN
  RUN --> DS
  RUN --> MD
  RUN --> MET
```

## A leaderboard run

```mermaid
sequenceDiagram
  participant U as User
  participant C as cfb CLI
  participant R as run.py
  participant D as Dataset
  participant M as Model
  participant S as metrics.py
  U->>C: cfb leaderboard run
  C->>R: run(dataset, models, approval rate)
  R->>D: load
  D-->>R: X, y, amount, period
  R->>R: split by period
  loop each model
    R->>M: fit on early periods
    R->>M: predict on later periods
    R->>S: approve lowest risk, bad rate, dollars, range
  end
  R-->>C: ranked rows
  C-->>U: table or JSON
```

## Data model

```mermaid
erDiagram
  DATASET ||--|{ LOAN : contains
  DATASET ||--o{ RESULT : "scored on"
  MODEL ||--o{ RESULT : produces
  DATASET {
    string name
    float margin
    float lgd
    string source
    string license
    map direction
  }
  LOAN {
    int y
    float amount
    int period
  }
  MODEL {
    string name
  }
  RESULT {
    float bad_rate
    float value_per_10k
    float gain_low
    float gain_high
    float auc
  }
```

## Patterns

- Add with a decorator. No config files, no plugin system.
- Every model sees the same split and the same approval rate.
- Every gain is measured against `one-score-cutoff`, with a paired bootstrap range.
