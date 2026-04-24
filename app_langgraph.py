import os
import re
import random
import sqlite3
from datetime import datetime
from typing import TypedDict, Optional

import pandas as pd
import streamlit as st
from openai import OpenAI

from langgraph.graph import StateGraph, START, END


DB_NAME = "banking_support_agent.db"


# -----------------------------
# STATE DEFINITION
# -----------------------------

class SupportState(TypedDict):
    customer_name: str
    user_message: str
    classification: Optional[str]
    agent_used: Optional[str]
    response: Optional[str]
    ticket_number: Optional[str]
    success: bool


# -----------------------------
# OPENAI SETUP
# -----------------------------

def get_openai_client():
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        try:
            api_key = st.secrets["OPENAI_API_KEY"]
        except Exception:
            api_key = None

    if not api_key:
        return None

    return OpenAI(api_key=api_key)


def call_llm(system_message, user_prompt):
    client = get_openai_client()

    if client is None:
        return None

    result = client.responses.create(
        model="gpt-4o-mini",
        instructions=system_message,
        input=user_prompt
    )

    return result.output_text.strip()


# -----------------------------
# DATABASE SETUP
# -----------------------------

def create_database():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS support_tickets (
        ticket_number TEXT PRIMARY KEY,
        customer_name TEXT,
        issue TEXT,
        status TEXT,
        created_at TEXT
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS interaction_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT,
        customer_name TEXT,
        user_message TEXT,
        classification TEXT,
        agent_used TEXT,
        response TEXT,
        success INTEGER
    )
    """)

    conn.commit()
    conn.close()


def generate_ticket_number():
    return str(random.randint(100000, 999999))


def save_ticket(ticket_number, customer_name, issue, status="Unresolved"):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("""
    INSERT INTO support_tickets
    (ticket_number, customer_name, issue, status, created_at)
    VALUES (?, ?, ?, ?, ?)
    """, (
        ticket_number,
        customer_name,
        issue,
        status,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    conn.commit()
    conn.close()


def get_ticket_status(ticket_number):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute(
        "SELECT status FROM support_tickets WHERE ticket_number = ?",
        (ticket_number,)
    )

    result = cursor.fetchone()
    conn.close()

    if result:
        return result[0]

    return None


def log_interaction(state):
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("""
    INSERT INTO interaction_logs
    (timestamp, customer_name, user_message, classification, agent_used, response, success)
    VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        state["customer_name"],
        state["user_message"],
        state["classification"],
        state["agent_used"],
        state["response"],
        int(state["success"])
    ))

    conn.commit()
    conn.close()


def view_tickets():
    conn = sqlite3.connect(DB_NAME)
    df = pd.read_sql_query("SELECT * FROM support_tickets", conn)
    conn.close()
    return df


def view_logs():
    conn = sqlite3.connect(DB_NAME)
    df = pd.read_sql_query("SELECT * FROM interaction_logs", conn)
    conn.close()
    return df


create_database()


# -----------------------------
# FALLBACK CLASSIFIER
# -----------------------------

def fallback_classifier(message):
    message = message.lower()

    positive_words = [
        "thanks", "thank you", "appreciate", "great", "good",
        "helpful", "resolved", "sorted", "excellent", "happy"
    ]

    negative_words = [
        "not working", "problem", "issue", "bad", "angry", "upset",
        "hasn't arrived", "still hasn’t", "still hasn't", "failed",
        "error", "delay", "complaint", "frustrated", "inconvenience"
    ]

    query_words = [
        "status", "check", "ticket", "update", "where is", "what happened"
    ]

    if any(word in message for word in query_words):
        return "Query"
    elif any(word in message for word in negative_words):
        return "Negative Feedback"
    elif any(word in message for word in positive_words):
        return "Positive Feedback"
    else:
        return "Query"


# -----------------------------
# LANGGRAPH NODES
# -----------------------------

def classifier_node(state: SupportState):
    system_message = """
    You are a banking customer support classifier.

    Classify the message into exactly one label:
    Positive Feedback
    Negative Feedback
    Query

    Return only the label.
    """

    prompt = f"Customer message: {state['user_message']}"

    llm_result = call_llm(system_message, prompt)

    valid_labels = ["Positive Feedback", "Negative Feedback", "Query"]

    if llm_result in valid_labels:
        classification = llm_result
    else:
        classification = fallback_classifier(state["user_message"])

    return {
        "classification": classification
    }


def positive_feedback_node(state: SupportState):
    system_message = """
    You are a warm banking support agent.
    Write a short thank-you response to positive feedback.
    Keep it under 2 sentences.
    """

    prompt = f"""
    Customer name: {state['customer_name']}
    Customer message: {state['user_message']}
    """

    llm_response = call_llm(system_message, prompt)

    if not llm_response:
        llm_response = f"Thank you for your kind words, {state['customer_name']}! We’re delighted to assist you."

    return {
        "agent_used": "LangGraph Positive Feedback Agent",
        "response": llm_response,
        "success": True
    }


def negative_feedback_node(state: SupportState):
    ticket_number = generate_ticket_number()

    save_ticket(
        ticket_number=ticket_number,
        customer_name=state["customer_name"],
        issue=state["user_message"],
        status="Unresolved"
    )

    system_message = """
    You are an empathetic banking support agent.
    Apologize briefly and mention the generated support ticket.
    Keep it under 3 sentences.
    """

    prompt = f"""
    Customer name: {state['customer_name']}
    Complaint: {state['user_message']}
    Ticket number: #{ticket_number}

    The response must include ticket number #{ticket_number}.
    """

    llm_response = call_llm(system_message, prompt)

    if not llm_response:
        llm_response = (
            f"We apologize for the inconvenience, {state['customer_name']}. "
            f"A new ticket #{ticket_number} has been generated, "
            f"and our team will follow up shortly."
        )

    return {
        "agent_used": "LangGraph Negative Feedback Agent",
        "ticket_number": ticket_number,
        "response": llm_response,
        "success": True
    }


def query_handler_node(state: SupportState):
    match = re.search(r"\b\d{6}\b", state["user_message"])

    if not match:
        return {
            "agent_used": "LangGraph Query Handler Agent",
            "response": "Please provide a valid 6-digit ticket number so I can check the status.",
            "success": False
        }

    ticket_number = match.group()
    status = get_ticket_status(ticket_number)

    if not status:
        return {
            "agent_used": "LangGraph Query Handler Agent",
            "ticket_number": ticket_number,
            "response": f"Sorry, I could not find ticket #{ticket_number} in our records.",
            "success": False
        }

    system_message = """
    You are a clear banking support status update agent.
    Give the customer their ticket status in one short sentence.
    """

    prompt = f"""
    Ticket number: {ticket_number}
    Ticket status: {status}

    Required meaning:
    Your ticket #{ticket_number} is currently marked as: {status}.
    """

    llm_response = call_llm(system_message, prompt)

    if not llm_response:
        llm_response = f"Your ticket #{ticket_number} is currently marked as: {status}."

    return {
        "agent_used": "LangGraph Query Handler Agent",
        "ticket_number": ticket_number,
        "response": llm_response,
        "success": True
    }


def logger_node(state: SupportState):
    log_interaction(state)
    return state


# -----------------------------
# ROUTER FUNCTION
# -----------------------------

def route_by_classification(state: SupportState):
    if state["classification"] == "Positive Feedback":
        return "positive_feedback"

    if state["classification"] == "Negative Feedback":
        return "negative_feedback"

    return "query_handler"


# -----------------------------
# BUILD LANGGRAPH
# -----------------------------

def build_graph():
    graph = StateGraph(SupportState)

    graph.add_node("classifier", classifier_node)
    graph.add_node("positive_feedback", positive_feedback_node)
    graph.add_node("negative_feedback", negative_feedback_node)
    graph.add_node("query_handler", query_handler_node)
    graph.add_node("logger", logger_node)

    graph.add_edge(START, "classifier")

    graph.add_conditional_edges(
        "classifier",
        route_by_classification,
        {
            "positive_feedback": "positive_feedback",
            "negative_feedback": "negative_feedback",
            "query_handler": "query_handler"
        }
    )

    graph.add_edge("positive_feedback", "logger")
    graph.add_edge("negative_feedback", "logger")
    graph.add_edge("query_handler", "logger")
    graph.add_edge("logger", END)

    return graph.compile()


support_graph = build_graph()


# -----------------------------
# STREAMLIT UI
# -----------------------------

st.set_page_config(
    page_title="Banking Support LangGraph Agent",
    layout="wide"
)

st.title("Banking Customer Support AI Agent using LangGraph")

st.write(
    "This version uses LangGraph to model the multi-agent workflow as a graph with nodes, state, and conditional routing."
)

if get_openai_client():
    st.success("OpenAI API key detected. GenAI agents are active.")
else:
    st.warning("No OpenAI API key detected. The app will use fallback responses/classification.")

tab1, tab2, tab3, tab4 = st.tabs([
    "Agent Chat",
    "Support Tickets",
    "Interaction Logs",
    "Evaluation"
])


with tab1:
    st.subheader("Agent Chat")

    customer_name = st.text_input("Customer Name", value="Tarana")

    user_message = st.text_area(
        "Customer Message",
        placeholder="Example: My debit card replacement still hasn't arrived."
    )

    if st.button("Run LangGraph Agent"):
        if not user_message.strip():
            st.warning("Please enter a message.")
        else:
            initial_state: SupportState = {
                "customer_name": customer_name,
                "user_message": user_message,
                "classification": None,
                "agent_used": None,
                "response": None,
                "ticket_number": None,
                "success": False
            }

            final_state = support_graph.invoke(initial_state)

            st.success("LangGraph workflow completed.")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Classification", final_state["classification"])

            with col2:
                st.metric("Agent Used", final_state["agent_used"])

            with col3:
                st.metric("Success", str(final_state["success"]))

            st.subheader("Response")
            st.write(final_state["response"])

            st.subheader("Workflow Path")
            st.code(
                f"START → Classifier → {final_state['agent_used']} → Logger → END"
            )


with tab2:
    st.subheader("Support Tickets")

    tickets_df = view_tickets()

    if tickets_df.empty:
        st.info("No tickets found.")
    else:
        st.dataframe(tickets_df, use_container_width=True)


with tab3:
    st.subheader("Interaction Logs")

    logs_df = view_logs()

    if logs_df.empty:
        st.info("No logs found.")
    else:
        st.dataframe(logs_df, use_container_width=True)


with tab4:
    st.subheader("Classifier Evaluation")

    evaluation_cases = [
        {
            "message": "Thank you for helping me with my credit card issue.",
            "expected": "Positive Feedback"
        },
        {
            "message": "I am frustrated because my transaction failed.",
            "expected": "Negative Feedback"
        },
        {
            "message": "Can you check the status of ticket 123456?",
            "expected": "Query"
        },
        {
            "message": "My loan application is delayed and nobody is responding.",
            "expected": "Negative Feedback"
        },
        {
            "message": "Great service, really appreciate the help.",
            "expected": "Positive Feedback"
        }
    ]

    results = []

    for case in evaluation_cases:
        temp_state = {
            "customer_name": "Test User",
            "user_message": case["message"],
            "classification": None,
            "agent_used": None,
            "response": None,
            "ticket_number": None,
            "success": False
        }

        classified_state = classifier_node(temp_state)
        predicted = classified_state["classification"]

        results.append({
            "message": case["message"],
            "expected": case["expected"],
            "predicted": predicted,
            "correct": predicted == case["expected"]
        })

    eval_df = pd.DataFrame(results)
    accuracy = eval_df["correct"].mean() * 100

    st.metric("Classifier Accuracy", f"{accuracy:.2f}%")
    st.dataframe(eval_df, use_container_width=True)