<div align="center">

# InsightFlow AI
### GenAI-Powered Cloud Data Engineering & Analytics Platform

**From raw transactional data to governed business intelligence and conversational analytics.**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![AWS](https://img.shields.io/badge/AWS-S3%20%26%20IAM-FF9900?style=flat-square) ![Snowflake](https://img.shields.io/badge/Snowflake-29B5E8?style=flat-square&logo=snowflake&logoColor=white) ![dbt](https://img.shields.io/badge/dbt-FF694B?style=flat-square&logo=dbt&logoColor=white) ![Airflow](https://img.shields.io/badge/Airflow-017CEE?style=flat-square&logo=apacheairflow&logoColor=white) ![DuckDB](https://img.shields.io/badge/DuckDB-FFF000?style=flat-square&logo=duckdb&logoColor=black) ![Power BI](https://img.shields.io/badge/Power%20BI-F2C811?style=flat-square) ![Gemini](https://img.shields.io/badge/Gemini-4285F4?style=flat-square) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)

[Architecture](#system-architecture) · [Business problems](#real-world-problems) · [Engineering decisions](#technology-decisions) · [Challenges](#engineering-challenges) · [Run locally](#run-locally)

**Deployment status:** Local application implemented; Streamlit Community Cloud deployment completed.

## 🚀 Live Application

[![Live Demo](https://img.shields.io/badge/Live_Demo-Launch_InsightFlow_AI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://insightflow-gen-ai.streamlit.app/)

**Live URL:** https://insightflow-gen-ai.streamlit.app/

Explore the publicly deployed analytics platform
featuring interactive business dashboards, Power BI
report previews, AI-powered review intelligence,
a RAG-based business assistant, and natural
language to SQL analytics.

No installation or login is required. The application
may take a few moments to wake up after inactivity.
Generative AI features are subject to API usage limits.

</div>

## Overview

InsightFlow AI is an end-to-end batch ELT and applied AI platform built around a food-delivery analytics dataset. It demonstrates how a business can consolidate fragmented transactional data, standardize analytical definitions, extract insights from customer feedback and enable non-technical users to explore governed data using natural language.

The architecture separates the cloud engineering environment from the lightweight application-serving layer. Snowflake performs warehouse transformations, while a portable DuckDB snapshot enables interactive analytics without requiring a continuously running cloud warehouse.

| Data scale | Analytical results |
| :--- | :--- |
| 10 million order records | ₹441.82 crore delivered-order GMV |
| 300,000 source review records | ₹482.85 average delivered-order value |
| 200,000+ enriched review records | 91.50% delivery success rate |
| 126 RAG knowledge documents | 8 application pages |

These are reported results from the prepared project dataset, not live Zomato operating statistics.

## Real-world problems

| Industry challenge | Implemented approach | Business value |
|---|---|---|
| Fragmented data across orders, customers, menus and restaurants | S3 landing zone, Snowflake ingestion and dbt staging models | Consistent analytical foundation |
| Expensive repeated processing of historical transactions | Incremental fact models and pre-aggregated marts | Reduces unnecessary transformation and reporting work |
| Inconsistent revenue and cancellation definitions across teams | Centralized SQL transformations and explicit KPI formulas | Comparable executive reporting |
| Difficulty identifying slow deliveries and underperforming markets | City/hour delivery percentiles and restaurant performance marts | Supports operational prioritization |
| Large volumes of unstructured customer feedback | Local sentiment inference, topic extraction and cached predictions | Surfaces recurring complaints and service issues |
| Business users depend on analysts for routine questions | Grounded RAG and constrained natural-language-to-SQL | Enables self-service exploration |
| Sensitive data exposure through analytics or generated SQL | Aggregate publication, restricted queries and private credentials | Reduces exposure and unauthorized access risk |
| Cloud trial expiry and ongoing serving costs | Portable DuckDB snapshot and static Power BI previews | Decouples demonstration availability from warehouse uptime |

## System architecture

```mermaid
flowchart TB
    subgraph S["01 · Source and ingestion"]
        SRC["Seven CSV datasets<br/>Orders · Order items · Customers<br/>Restaurants · Food · Menu · Reviews"]
        S3["AWS S3<br/>Object storage"]
        IAM["IAM / storage integration<br/>Access configuration"]
        RAW["Snowflake RAW<br/>Stages · CSV formats · COPY INTO"]
        SRC --> S3 --> RAW
        IAM -. access .-> S3
        IAM -. integration .-> RAW
    end
    subgraph T["02 · Warehouse and transformation"]
        STG["dbt STAGING<br/>Standardization · Types · Keys"]
        FACT["Dimensional models<br/>Facts · Dimensions · Incremental MERGE"]
        MART["Business marts<br/>Revenue · Restaurants · Delivery SLA"]
        REV["Review insights mart<br/>City · Topic · Sentiment"]
        RAW --> STG --> FACT --> MART
        STG --> REV
    end
    subgraph N["03 · AI enrichment and orchestration"]
        AF["Apache Airflow / Docker<br/>Daily batch DAG"]
        SAMPLE["Python / Gemini<br/>Batch enrichment task"]
        NLP["Local multilingual NLP<br/>Batched inference · Prediction cache"]
        AI["Snowflake AI.REVIEW_ENRICHED<br/>Sentiment · Topic · Issue"]
        SRC --> NLP --> AI
        STG --> SAMPLE --> AI
        AI --> REV
        AF -. schedules .-> RAW
        AF -. dbt build .-> STG
        AF -. enrichment .-> SAMPLE
        AF -. AI mart build .-> REV
    end
    subgraph P["04 · Analytics publication"]
        BI["Power BI Desktop<br/>DAX · Executive reporting"]
        EXP["Reviewed aggregate exports<br/>Typed portable snapshot"]
        DB[("DuckDB<br/>Read-only application data")]
        PNG["Static Power BI previews"]
        MART --> BI
        REV --> BI
        MART --> EXP
        REV --> EXP
        EXP --> DB
        BI --> PNG
    end
    subgraph A["05 · Generative AI and application serving"]
        DOC["Aggregate knowledge documents"]
        VEC["Gemini embeddings<br/>NumPy vector cache"]
        RAG["Semantic retrieval<br/>Grounded Gemini answers"]
        SQL["Gemini SQL generation<br/>SQLGlot AST validation"]
        DASH["Streamlit / Plotly<br/>Interactive analytics"]
        APP["Eight-page application<br/>Community Cloud planned"]
        DB --> DOC --> VEC --> RAG
        DOC --> RAG
        SQL -->|Restricted SELECT| DB
        DB -->|Results| SQL
        DB --> DASH --> APP
        PNG --> APP
        RAG --> APP
        SQL --> APP
    end
    classDef source fill:#DBEAFE,stroke:#2563EB,color:#172554;
    classDef warehouse fill:#CCFBF1,stroke:#0D9488,color:#134E4A;
    classDef ai fill:#EDE9FE,stroke:#7C3AED,color:#3B0764;
    classDef serving fill:#FEF3C7,stroke:#D97706,color:#78350F;
    classDef output fill:#DCFCE7,stroke:#16A34A,color:#14532D;
    class SRC,S3,IAM,RAW source;
    class STG,FACT,MART,REV warehouse;
    class AF,SAMPLE,NLP,AI,DOC,VEC,RAG,SQL ai;
    class BI,EXP,DB,PNG,DASH serving;
    class APP output;
```

Solid arrows represent data or result flow; dashed arrows represent access configuration or orchestration. The bulk local NLP workflow is separate from the original Airflow enrichment task. Aggregate publication is a prepared snapshot workflow, not a continuously synchronized production service.

### Batch orchestration

```mermaid
flowchart LR
    A["Reload RAW<br/>Snowflake COPY"] --> B["dbt build core<br/>Exclude AI models"] --> C["Python review<br/>enrichment"] --> D["dbt build AI<br/>Review insights"]
    classDef step fill:#DBEAFE,stroke:#2563EB,color:#172554;
    class A,B,C,D step;
```

The Docker-based Airflow DAG is configured for daily execution with catchup disabled. The separate bulk NLP workflow scales historical enrichment beyond the original API-based task.

## Data modeling and analytical layer

| Layer | Design |
|---|---|
| RAW | Seven source tables retaining transactional and reference data |
| STAGING | dbt views for standardized fields, identifiers and business attributes |
| Facts | `FCT_ORDERS`, `FACT_ORDER_ITEMS` |
| Dimensions | `DIM_DATE`, `DIM_CUSTOMER`, `DIM_FOOD`, `DIM_RESTAURANTS` |
| AI | `REVIEW_ENRICHED` linked to staged reviews by review ID |
| Serving | Selected aggregate tables and analytical views in DuckDB |

### Business marts

| Mart | Grain | Analytical purpose |
|---|---|---|
| `MART_DAILY_CITY_REVENUE` | Date × city | GMV, order volume, cancellations, AOV and growth |
| `MART_RESTAURANT_PERFORMANCE` | Restaurant × city × cuisine | Revenue, orders, ratings and delivery performance |
| `MART_DELIVERY_SLA` | City × order hour | Median and P90 delivery time |
| `MART_REVIEW_INSIGHTS` | City × topic × sentiment | Review volume, ratings and flagged issues |

GMV includes delivered orders only. AOV is delivered-order GMV divided by delivered-order count. Cancellation and delivery success rates use total orders as their denominator. Weighted aggregation is used where appropriate; precomputed delivery percentiles are not averaged to manufacture overall percentiles.

## Technology decisions

| Technology | Where it is used | Why it fits the problem |
|---|---|---|
| AWS S3 | Raw CSV landing zone | Durable object storage decouples files from warehouse compute |
| AWS IAM | Storage access configuration | Separates access permissions from application logic |
| Snowflake | RAW, STAGING, MARTS and AI schemas | SQL-based analytical compute and bulk ingestion; separates storage and compute |
| dbt | Transformations, model dependencies and tests | Version-controlled SQL and reusable business definitions |
| Apache Airflow + Docker | Local batch orchestration | Explicit task ordering and reproducible service environment |
| Python + Pandas | Enrichment, data handling and validation | Flexible integration between data, NLP and analytics components |
| PyTorch + Transformers | Local multilingual sentiment classification | Avoids a remote model call for every historical review |
| DuckDB | Portable analytical serving | Embedded columnar SQL engine; no separate database server needed |
| Power BI + DAX + Power Query | Executive reporting | Semantic modeling and business-friendly interactive reports in Desktop |
| Gemini + OpenAI-compatible SDK | Embeddings, grounded answers and SQL generation | Natural-language interaction without hosting a large generative model locally |
| NumPy | Cached vectors and cosine similarity | Simple retrieval for a small 126-document knowledge base without a separate vector database |
| SQLGlot | SQL AST parsing and validation | Structural checks are stronger than keyword-only filtering |
| Streamlit + Plotly | Multipage analytics application | Python-native interactive visualizations and rapid delivery |
| Git + GitHub + Gitleaks | Version control and secret scanning | Reproducibility and reduced accidental credential exposure |

## Applied AI architecture

### 1. Review intelligence

```mermaid
flowchart LR
    A["Review records"] --> B["Distinct text lookup"] --> C{"Cached prediction?"}
    C -->|Yes| F["Reuse prediction"]
    C -->|No| D["Multilingual sentiment model"] --> E["Topic and issue rules"] --> F
    F --> G["Enriched review records"] --> H["Snowflake AI schema"] --> I["Review insights mart"]
```

The local bulk workflow uses `cardiffnlp/twitter-xlm-roberta-base-sentiment`, batched CPU inference and a persistent prediction cache. Keyword-based topic rules identify themes such as delivery, packaging, food quality, pricing and order accuracy. Enrichment is joined to source reviews by review ID and aggregated for reporting.

| Reported bulk enrichment result | Value |
|---|---:|
| Review records processed | 200,000 |
| Distinct review texts | 294 |
| Reused predictions | 199,706 |
| Cache reuse | 99.853% |
| Manual sentiment assessment | 21/22 (95.45%) |
| Manual topic relevance assessment | 22/22 (100%) |

The unusually high cache reuse reflects repeated text in this dataset, not an expected rate for arbitrary production reviews. The small manual sample does not establish population-level model accuracy; topic relevance is not strict single-label accuracy.

### 2. Retrieval-augmented generation (RAG)

```mermaid
flowchart LR
    A["DuckDB aggregate marts"] --> B["126 knowledge documents"] --> C["Gemini embeddings"] --> D[("NumPy vector cache")]
    Q["Business question"] --> E["Query embedding"] --> F["Cosine similarity / Top-K"]
    D --> F
    B --> F
    F --> G["Grounded Gemini prompt"] --> H["Answer + evidence references"]
```

The application constructs knowledge documents from approved aggregate metrics, uses normalized vector similarity for retrieval and supplies the retrieved evidence to Gemini. The cache fingerprint incorporates document content and the embedding model to detect stale indexes. Prompts instruct the model to acknowledge insufficient evidence rather than invent business facts.

### 3. Natural language to SQL

```mermaid
flowchart LR
    A["Business question"] --> B["Gemini + allowed schema"] --> C["SQLGlot AST validation"]
    C -->|Rejected| X["Safe error message"]
    C -->|Accepted| D["Read-only DuckDB"] --> E["Table · Chart · CSV"]
    classDef safe fill:#DCFCE7,stroke:#16A34A,color:#14532D;
    classDef reject fill:#FEE2E2,stroke:#DC2626,color:#7F1D1D;
    class D,E safe;
    class X reject;
```

The application restricts generated SQL to a single SELECT over an allowlisted mart, validates tables, columns and supported syntax, caps returned rows at 500, disables external access and configures a 512 MB DuckDB memory limit. These are defense-in-depth safeguards for a portfolio demo, not a formally verified SQL sandbox.

## Engineering challenges

| Category | Challenge encountered | Resolution / mitigation |
|---|---|---|
| Data ingestion | Multiple CSV schemas and inconsistent source fields | Defined Snowflake tables, CSV formats, stages and dbt staging transformations |
| Database processing | Reprocessing historical fact records | Incremental MERGE models with unique keys and timestamp watermarks |
| Data quality | Inconsistent city strings, identifiers and status definitions | Standardized staging fields and centralized metric logic |
| BI consistency | Risk of inconsistent totals and filter behavior between reports | Reconciled Snowflake, Power BI and DuckDB metrics; scoped date filters to relevant marts |
| AI scalability | Per-review API enrichment was unsuitable for the desired historical volume | Local batched transformer inference with prediction caching |
| Runtime compatibility | Tokenizer initialization failed due to a missing protobuf dependency | Installed the missing dependency in a separate NLP environment |
| AI API reliability | Model selection errors, rate limits and transient failures | Configurable model identifiers, controlled retries, safe errors and shared request limits |
| Retrieval cost | Repeatedly embedding the same knowledge documents | Persisted vector cache and content/model fingerprint validation |
| SQL security | Generated queries may request unauthorized tables or unsupported operations | AST allowlists, read-only execution, disabled external access and bounded result size |
| Data privacy | Raw customer data and report files are unsuitable for unrestricted publication | Selected aggregate artifacts, private raw data and PBIX files, Git ignore rules and secret scanning |
| Cloud cost and portability | Warehouse trial expiry could break the public demonstration | Decoupled the application using a portable DuckDB snapshot and static report previews |
| Resource constraints | Local CPU/RAM limits during model inference | Bounded batches, CPU thread tuning and a separate NLP environment |

Incremental watermarks do not automatically capture all late-arriving records or historical corrections; production pipelines would require additional reconciliation and replay strategies.

## Business intelligence showcase

![Power BI Executive Overview](powerbi/previews/Executive_overview.png)

The executive report combines eight KPIs and six visuals covering revenue, orders, delivery performance, cancellations and growth.

[City analysis preview](powerbi/previews/city_analysis.png) · [Date-range analysis preview](powerbi/previews/date_range_analysis.png)

The public application displays static Power BI previews alongside independently interactive Streamlit analytics. Original PBIX reports remain private.

## Application modules

| Module | Purpose |
|---|---|
| Home | Executive overview and platform capabilities |
| Business Analytics | Interactive KPIs, trends, filters and aggregate exploration |
| Power BI Dashboard | Executive, city and date-range report previews |
| AI Review Intelligence | Sentiment, topics, ratings and flagged issues |
| AI Chat Assistant | Evidence-grounded business questions |
| Natural Language to SQL | Constrained SQL generation, results and charts |
| Data Pipeline Architecture | Engineering and serving architecture |
| About | Methodology, project scope and limitations |

## Security and operational boundaries

- Private environment files and credentials are excluded from Git; secret scanning supplements manual review.
- Public artifacts are selected aggregates, not raw customer records or private BI reports. Publication rights and privacy review remain important for any dataset.
- AI requests share a configurable in-process budget (default 10/minute and 100/day). It resets on process restart and is not a persistent billing cap.
- AI questions are transmitted to Gemini; users should not submit sensitive information.
- The demo is batch/snapshot-based, not real-time. AI output can be incorrect, and free-tier service availability is not guaranteed.
- Production extensions would include automated freshness and lineage monitoring, late-data handling, persistent quotas, stronger query isolation and systematic AI evaluation.

## Repository structure

```text
.
├── airflow/                  # Docker environment and daily DAG
├── snowflake/                # Warehouse, raw tables, stages and ingestion SQL
├── zomato/                   # dbt project
│   ├── models/staging/       # Source declarations and staging models
│   ├── models/marts/         # Dimensions, facts and business marts
│   └── macros/               # Schema naming logic
├── ai/                       # Engineering AI scripts
│   └── rag_index/            # Published vector cache and metadata
├── duckdb/
│   └── insightflow.duckdb    # Portable analytical snapshot
├── powerbi/previews/         # Approved PNG report previews
├── services/                 # Database, analytics, RAG and SQL services
├── views/                    # Eight Streamlit application pages
├── .streamlit/config.toml    # Application theme and configuration
├── app.py                    # Application entrypoint
├── requirements.txt         # Application runtime dependencies
└── README.md
```

The tree describes the reviewed GitHub snapshot. Local bulk NLP and export utilities may be maintained separately; the published application does not require the original raw datasets or the full engineering environment.

## Run locally

```bash
git clone https://github.com/ShubhTyagi1616/InsightFlow-AI---Gen-AI-Powered-Cloud-Data-Engineering-Analytics-Platform.git
cd InsightFlow-AI---Gen-AI-Powered-Cloud-Data-Engineering-Analytics-Platform
python -m venv .venv
```

Activate the environment (`.venv\Scripts\Activate.ps1` on Windows PowerShell or `source .venv/bin/activate` on Linux/macOS), then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

For AI functionality, create a private `ai/.env` file:

```dotenv
GEMINI_API_KEY=your_private_api_key
GEMINI_CHAT_MODEL=your_verified_supported_chat_model
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
PUBLIC_AI_ENABLED=true
AI_REQUESTS_PER_MINUTE=10
AI_REQUESTS_PER_DAY=100
```

Use the embedding model associated with the published index. Keep credentials out of Git. The application was developed using Python 3.14; cloud package compatibility is pending verification.

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501`. The portable business analytics layer does not require active Snowflake or AWS credentials. AI features require an eligible Gemini API key and available quota. Reproducing the full engineering pipeline additionally requires source data, cloud configuration and separate engineering dependencies.

## Project scope

InsightFlow AI is an independent educational portfolio project inspired by food-delivery business scenarios. It is not affiliated with Zomato and does not claim production deployment, real-time processing, enterprise security certification or guaranteed AI accuracy.

---

<div align="center">

### Developed by Shubham Tyagi

Data Engineering · Cloud Analytics · Applied Generative AI

[GitHub](https://github.com/ShubhTyagi1616)

</div>
