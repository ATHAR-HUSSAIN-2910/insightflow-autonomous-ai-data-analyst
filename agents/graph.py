
from typing import Any

from langgraph.graph import StateGraph, END

from agents.state import AnalystState
from agents.supervisor_agent import run_supervisor_agent
from agents.data_understanding_agent import run_data_understanding_agent
from agents.eda_agent import run_eda_agent
from agents.statistical_analysis_agent import run_statistical_analysis_agent
from agents.insights_reporting_agent import run_insights_reporting_agent


def record_agent_result(
    agent_name: str,
    result: dict,
    result_key: str
) -> dict:

    # Return only the new completed agent.
    # The reducer combines it with existing entries.
    return {
        result_key: result,
        "completed_agents": [agent_name]
    }


def record_agent_failure(
    agent_name: str,
    error: Exception
) -> dict:

    error_message = f"{agent_name}: {str(error)}"

    # Return only new entries.
    # Do not read and return existing reducer-backed lists.
    return {
        "errors": [error_message],
        "failed_agents": [agent_name]
    }


def supervisor_node(state: AnalystState) -> dict:

    try:
        result = run_supervisor_agent(state)

        if result.get("execution_status") == "failed":

            return {
                "errors": result.get("errors", []),
                "requested_agents": [
                    "data_understanding",
                    "insights_reporting"
                ],
                "execution_status": "failed"
            }

        return {
            "analysis_plan": result.get("analysis_plan", ""),
            "requested_agents": result.get("requested_agents", []),
            "execution_status": "planned"
        }

    except Exception as error:

        return record_agent_failure(
            "supervisor",
            error
        )


def data_understanding_node(state: AnalystState) -> dict:

    try:
        result = run_data_understanding_agent(
            state["df"]
        )

        return record_agent_result(
            "data_understanding",
            result,
            "data_understanding_results"
        )

    except Exception as error:

        return record_agent_failure(
            "data_understanding",
            error
        )


def eda_node(state: AnalystState) -> dict:

    try:
        result = run_eda_agent(
            state["df"]
        )

        return record_agent_result(
            "eda",
            result,
            "eda_results"
        )

    except Exception as error:

        return record_agent_failure(
            "eda",
            error
        )


def statistical_analysis_node(state: AnalystState) -> dict:

    try:
        result = run_statistical_analysis_agent(
            df=state["df"],
            user_query=state.get("user_query", "")
        )

        return record_agent_result(
            "statistical_analysis",
            result,
            "statistical_results"
        )

    except Exception as error:

        return record_agent_failure(
            "statistical_analysis",
            error
        )


def insights_reporting_node(state: AnalystState) -> dict:

    try:
        result = run_insights_reporting_agent(
            data_understanding_results=state.get(
                "data_understanding_results", {}
            ),
            eda_results=state.get(
                "eda_results", {}
            ),
            statistical_results=state.get(
                "statistical_results", {}
            ),
            dataset_name=state.get(
                "dataset_name", "Uploaded Dataset"
            )
        )

        return record_agent_result(
            "insights_reporting",
            result,
            "insights_results"
        )

    except Exception as error:

        return record_agent_failure(
            "insights_reporting",
            error
        )


def finalize_node(state: AnalystState) -> dict:

    errors = list(state.get("errors", []))
    failed_agents = list(state.get("failed_agents", []))
    requested_agents = list(state.get("requested_agents", []))
    completed_agents = list(state.get("completed_agents", []))

    insights_results = state.get("insights_results", {})

    final_response = insights_results.get(
        "final_report",
        insights_results.get("executive_summary", "")
    )

    if not final_response:
        final_response = (
            "Analysis completed, but no final report was generated."
        )

    if errors and not completed_agents:
        status = "failed"
    elif errors:
        status = "partial_success"
    else:
        status = "success"

    # Important:
    # Do not return errors, failed_agents or completed_agents here.
    # They already contain their accumulated reducer values.
    return {
        "final_response": final_response,
        "status": status,
        "execution_status": (
            "completed" if status == "success" else status
        )
    }


def route_after_supervisor(state: AnalystState) -> str:

    requested_agents = state.get("requested_agents", [])

    if "data_understanding" in requested_agents:
        return "data_understanding"

    return "insights_reporting"


def route_after_data_understanding(state: AnalystState) -> list:

    requested_agents = state.get("requested_agents", [])

    next_nodes = []

    if "eda" in requested_agents:
        next_nodes.append("eda")

    if "statistical_analysis" in requested_agents:
        next_nodes.append("statistical_analysis")

    if not next_nodes:
        next_nodes.append("insights_reporting")

    return next_nodes


def build_graph():

    workflow = StateGraph(AnalystState)

    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("data_understanding", data_understanding_node)
    workflow.add_node("eda", eda_node)

    workflow.add_node(
        "statistical_analysis",
        statistical_analysis_node
    )

    workflow.add_node(
        "insights_reporting",
        insights_reporting_node
    )

    workflow.add_node("finalize", finalize_node)

    workflow.set_entry_point("supervisor")

    workflow.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {
            "data_understanding": "data_understanding",
            "insights_reporting": "insights_reporting"
        }
    )

    workflow.add_conditional_edges(
        "data_understanding",
        route_after_data_understanding,
        {
            "eda": "eda",
            "statistical_analysis": "statistical_analysis",
            "insights_reporting": "insights_reporting"
        }
    )

    workflow.add_edge("eda", "insights_reporting")

    workflow.add_edge(
        "statistical_analysis",
        "insights_reporting"
    )

    workflow.add_edge("insights_reporting", "finalize")
    workflow.add_edge("finalize", END)

    return workflow.compile()


analyst_graph = build_graph()


def run_analysis(
    df: Any,
    user_query: str,
    dataset_name: str = "Uploaded Dataset"
) -> dict:

    initial_state = {
        "df": df,
        "user_query": user_query,
        "dataset_name": dataset_name,
        "requested_agents": [],
        "completed_agents": [],
        "failed_agents": [],
        "errors": [],
        "data_understanding_results": {},
        "eda_results": {},
        "statistical_results": {},
        "insights_results": {},
        "final_response": "",
        "status": "running"
    }

    return analyst_graph.invoke(initial_state)
