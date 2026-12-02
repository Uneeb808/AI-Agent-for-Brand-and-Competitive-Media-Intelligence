# AI-Agent-for-Brand-and-Competitive-Media-Intelligence
AI Agent for Brand and Competitive Media Intelligence
# BrandPulse
### AI-Powered Brand & Competitive Media Intelligence Platform

BrandPulse is an AI-powered competitive intelligence platform designed to monitor brand and competitor activity across digital news media. It combines data engineering, statistical analysis, and LLM-powered agents to transform unstructured news data into structured business intelligence.

The platform automates news extraction, data processing, entity relevance classification, competitive event identification, historical analysis, and anomaly detection. It provides two complementary interfaces: an AI-powered conversational agent and an interactive analytics dashboard.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Analytical Methodology](#analytical-methodology)
- [Installation](#installation)
- [Configuration](#configuration)
- [Running the Application](#running-the-application)
- [Design Principles](#design-principles)
- [Current Scope and Limitations](#current-scope-and-limitations)
- [Future Improvements](#future-improvements)

---

## Overview

BrandPulse helps businesses understand their media presence, monitor competitors, and identify significant developments through automated data collection and AI-assisted analysis.

The platform integrates:

- Automated news extraction using NewsAPI.
- ETL processing and structured data storage.
- AI-assisted entity relevance classification.
- Competitive event identification and categorization.
- Historical media coverage analysis.
- Statistical anomaly detection using Z-scores.
- An LLM-powered agent with function/tool calling.
- Interactive analytics and visualizations through Streamlit.

The system follows a unified architecture in which the AI agent, analytical layer, and dashboard access the same persistent database.

## Key Features

### 1. Brand & Competitor Monitoring
- Track news coverage for selected companies and brands.
- Monitor multiple entities through a unified interface.
- Maintain historical article records across refreshes.
- Compare tracked media coverage between entities.

### 2. ETL Pipeline & Data Engineering
- Extract articles through the NewsAPI REST API.
- Transform raw responses into structured datasets.
- Handle missing values and normalize article fields.
- Perform duplicate detection before database insertion.
- Persist records using SQLite and SQLAlchemy.

### 3. Entity Relevance Classification
Articles are evaluated based on their relationship with tracked entities.

| Classification | Description |
|---|---|
| PRIMARY | Entity is a principal subject of the article. |
| SECONDARY | Entity is materially involved but not the main subject. |
| UNRELATED | Entity mention is incidental or irrelevant. |
| UNRESOLVED | Classification has not been confidently determined. |

AI-assisted classification helps distinguish meaningful coverage from incidental entity mentions.

### 4. Competitive Event Intelligence

Identify and categorize notable business developments, including:

- Product launches
- Partnerships
- Acquisitions
- Business expansion
- Other competitive developments

### 5. Historical Analysis & Anomaly Detection
- Aggregate daily media mention counts.
- Examine historical coverage patterns.
- Calculate statistical anomaly scores.
- Identify unusual changes in media activity relative to historical baselines.

### 6. AI-Powered Tool-Calling Agent
- Accept natural-language queries.
- Interpret requests using a hosted large language model.
- Select from predefined Python tools.
- Execute data retrieval and analytical operations.
- Incorporate tool results into the conversation.
- Generate contextual responses based on retrieved information.

### 7. Interactive Analytics Dashboard
- KPI monitoring.
- Competitor coverage comparisons.
- Historical trend visualization.
- Competitive development analysis.
- Interactive charts using Plotly and Streamlit.

---

## System Architecture

BrandPulse follows a modular architecture built around one ETL pipeline, one shared database, and multiple consumers.

```text
                 NEWSAPI
                    |
                    v
             news_client.py
              Data Extraction
                    |
                    v
                  etl.py
          Cleaning & Transformation
                    |
                    v
              database.py
             SQLite Storage
                    |
          +---------+---------+
          |         |         |
          v         v         v
       analysis   tools.py  dashboard.py
          |         |         |
          v         v         v
      Statistics  agent.py  Streamlit UI
      & Reports      |
                     v
                  Groq API
                     |
                     v
              AI-Generated
                  Insights
