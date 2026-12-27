# InsightFlow — Autonomous AI Data Analyst

An autonomous, multi-agent AI data analysis application that transforms CSV datasets into data quality assessments, exploratory analysis, statistical results, interactive visualizations, and AI-generated business insights.

**Live Demo:** [Open InsightFlow](https://insightflow-frontend-nuk1.onrender.com/)

**Backend API:** [FastAPI](https://insightflow-backend-lzl7.onrender.com/)

**API Documentation:** [Swagger UI](https://insightflow-backend-lzl7.onrender.com/docs)

**GitHub Repository:** [Source Code](https://github.com/ATHAR-HUSSAIN-2910/insightflow-autonomous-ai-data-analyst)

---

## Overview

InsightFlow is designed to automate the traditional data analysis workflow using a supervisor-based multi-agent architecture built with LangGraph.

Users upload a CSV dataset and provide an analysis request. A supervisor coordinates specialized agents that perform data understanding, exploratory data analysis, statistical analysis, and insight generation.

The application presents the results through an interactive Streamlit interface and supports downloadable PDF and JSON reports.

## Key Features

- CSV dataset upload and validation.
- Automated dataset profiling and data quality assessment.
- Exploratory Data Analysis (EDA).
- Descriptive statistics and correlation analysis.
- Statistical hypothesis testing.
- Interactive charts and visualizations.
- AI-generated insights and recommendations.
- Multi-agent orchestration using LangGraph.
- Downloadable PDF and JSON reports.
- Separate FastAPI backend and Streamlit frontend.
- Docker-based local execution and deployment.

## Multi-Agent Architecture

InsightFlow uses a supervisor-based architecture with four specialist agents.

| Agent | Responsibility |
|---|---|
| Supervisor Agent | Understands the request and coordinates specialist agents. |
| Data Understanding & Quality Agent | Profiles the dataset and identifies data quality issues. |
| EDA Agent | Performs exploratory analysis and generates visualizations. |
| Statistical Analysis Agent | Selects and executes relevant statistical analyses. |
| Insights & Reporting Agent | Summarizes findings and generates reports. |

### Workflow

1. User uploads a CSV dataset.
2. Backend validates and stores the dataset.
3. Supervisor interprets the user's analysis request.
4. Relevant specialist agents execute their tasks.
5. Results are collected and combined.
6. Insights and reports are generated.
7. Frontend displays the analysis and downloadable outputs.

## Technology Stack

**AI and Agent Orchestration**
- Python
- LangGraph
- LangChain
- Google Gemini API

**Backend**
- FastAPI
- Uvicorn
- Pydantic Settings

**Frontend**
- Streamlit
- Plotly

**Data Analysis**
- Pandas
- NumPy
- SciPy

**Reporting**
- ReportLab
- JSON

**Deployment and Tools**
- Docker
- Docker Compose
- Git and GitHub
- Render

## Project Structure

```text
autonomous-ai-data-analyst/
│
├── agents/
│   ├── data_understanding_agent.py
│   ├── eda_agent.py
│   ├── statistical_analysis_agent.py
│   ├── insights_reporting_agent.py
│   ├── supervisor_agent.py
│   ├── graph.py
│   └── state.py
│
├── backend/
│   ├── api/
│   │   ├── upload.py
│   │   ├── analyze.py
│   │   └── report.py
│   ├── services/
│   ├── config.py
│   └── main.py
│
├── frontend/
│   └── app.py
│
├── tools/
│   ├── profiling.py
│   ├── data_quality.py
│   ├── statistics.py
│   ├── correlation.py
│   ├── hypothesis_testing.py
│   ├── categorical_analysis.py
│   ├── outlier_detection.py
│   ├── trends.py
│   ├── visualization.py
│   └── report_generation.py
│
├── evaluation/
├── tests/
│
├── Dockerfile.backend
├── Dockerfile.frontend
├── docker-compose.yml
├── requirements.txt
├── .env.example
├── .dockerignore
└── README.md
```

## Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/ATHAR-HUSSAIN-2910/insightflow-autonomous-ai-data-analyst.git

cd insightflow-autonomous-ai-data-analyst
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root using `.env.example` as the template.

Configure:

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite

BACKEND_HOST=0.0.0.0
BACKEND_PORT=8000

MAX_FILE_SIZE_MB=10
MAX_ROWS=7999
MAX_COLUMNS=14
```

Never commit your actual `.env` file or expose your API key.

### 5. Start the backend

```bash
uvicorn backend.main:app --reload
```

Backend:

`http://localhost:8000`

API documentation:

`http://localhost:8000/docs`

### 6. Start the frontend

Open another terminal, activate the virtual environment, and run:

```bash
streamlit run frontend/app.py
```

Frontend:

`http://localhost:8501`

## Run with Docker

Make sure Docker Desktop is running.

Build and start both services:

```bash
docker compose up --build -d
```

Access the application:

- Frontend: `http://localhost:8501`
- Backend: `http://localhost:8000`
- API documentation: `http://localhost:8000/docs`

Stop the containers:

```bash
docker compose down
```

## Deployment

The application is deployed on Render using separate Docker-based services.

| Component | Technology | Deployment |
|---|---|---|
| Frontend | Streamlit | Render |
| Backend | FastAPI | Render |
| Containerization | Docker | Dockerfiles |
| AI Model | Gemini | Google API |

**Live Application:** [InsightFlow](https://insightflow-frontend-nuk1.onrender.com/)

## Application Constraints

To keep analysis manageable on the available deployment resources:

- CSV files only.
- Maximum file size: 10 MB.
- Maximum rows: 7,999.
- Maximum columns: 14.
- Complex or very long analysis requests may be limited by available model and compute resources.

The free hosting tier may spin down after inactivity, resulting in slower initial requests.

## Testing

The project includes automated tests covering:

- Specialist agents.
- Supervisor behavior.
- LangGraph execution.
- API endpoints.
- Storage operations.
- Data analysis tools.

Run the test suite:

```bash
pytest -q
```

## Future Improvements

- More comprehensive statistical and agent evaluation.
- Improved handling of partial analysis failures.
- Additional dataset formats.
- More advanced analytical capabilities.
- Enhanced monitoring and deployment infrastructure.

## Author

**Athar Hussain**

AI Engineer | Machine Learning | Generative AI | Agentic AI

- [GitHub](https://github.com/ATHAR-HUSSAIN-2910)
- [LinkedIn](https://linkedin.com/in/athar-hussain-datascience)
- [Portfolio](https://athar-hussain-2910.github.io/)

---

Built as an end-to-end AI engineering project combining multi-agent orchestration, data analytics, backend engineering, and containerized deployment.