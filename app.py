import streamlit as st
from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.utilities.tavily_search import TavilySearchAPIWrapper


# ── State ──────────────────────────────────────────────────────────────────────

class ResearchState(TypedDict):
    api_key: str
    tavily_api_key: str
    user_question: str
    plan: str
    research_notes: list[str]
    draft_answer: str
    reviewer_feedback: str
    reviewer_passed: bool
    iteration: int


# ── Helpers ────────────────────────────────────────────────────────────────────

def llm(api_key: str) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key,
    )


# ── Nodes ──────────────────────────────────────────────────────────────────────

def planner_node(state: ResearchState) -> ResearchState:
    response = llm(state["api_key"]).invoke(
        f"Create a short bullet-point research plan for this question:\n{state['user_question']}"
    )
    return {**state, "plan": response.content}


def researcher_node(state: ResearchState) -> ResearchState:
    queries_response = llm(state["api_key"]).invoke(
        f"List 2-3 web search queries to research this question thoroughly. "
        f"Return only the queries, one per line:\n{state['user_question']}"
    )
    queries = [q.strip() for q in queries_response.content.strip().splitlines() if q.strip()][:3]

    tavily = TavilySearchAPIWrapper(tavily_api_key=state["tavily_api_key"])
    notes: list[str] = []
    for query in queries:
        try:
            results = tavily.results(query, max_results=3)
            snippets = "\n".join(
                f"- {r['title']}: {r['content'][:400]}" for r in results
            )
            notes.append(f"[Search – {query}]\n{snippets}")
        except Exception as exc:
            notes.append(f"[Search – {query}] Error: {exc}")

    return {**state, "research_notes": notes}


def writer_node(state: ResearchState) -> ResearchState:
    notes_text = "\n\n".join(state["research_notes"])
    feedback_hint = (
        f"\n\nAddress this reviewer feedback:\n{state['reviewer_feedback']}"
        if state.get("reviewer_feedback")
        else ""
    )
    prompt = (
        f"Answer the following question clearly and concisely.\n"
        f"Use only the research notes provided.\n"
        f"End with a 'Sources' section listing the web sources used.\n\n"
        f"Question: {state['user_question']}\n\n"
        f"Research Notes:\n{notes_text}"
        f"{feedback_hint}"
    )
    response = llm(state["api_key"]).invoke(prompt)
    return {**state, "draft_answer": response.content}


def reviewer_node(state: ResearchState) -> ResearchState:
    notes_text = "\n\n".join(state["research_notes"])
    prompt = (
        f"Review the answer below. Check:\n"
        f"1. Clarity – is it easy to understand?\n"
        f"2. Grounded – does it rely only on the research notes?\n"
        f"3. Sources – does it include a Sources section?\n\n"
        f"Start your response with PASS or FAIL on its own line, then explain.\n\n"
        f"Answer:\n{state['draft_answer']}\n\n"
        f"Research Notes:\n{notes_text}"
    )
    response = llm(state["api_key"]).invoke(prompt)
    passed = response.content.strip().upper().startswith("PASS")
    return {
        **state,
        "reviewer_feedback": response.content,
        "reviewer_passed": passed,
        "iteration": state.get("iteration", 0) + 1,
    }


# ── Router ─────────────────────────────────────────────────────────────────────

def route_after_review(state: ResearchState) -> str:
    if not state["reviewer_passed"] and state["iteration"] < 2:
        return "writer"
    return END


# ── Graph ──────────────────────────────────────────────────────────────────────

def build_graph():
    g = StateGraph(ResearchState)
    g.add_node("planner", planner_node)
    g.add_node("researcher", researcher_node)
    g.add_node("writer", writer_node)
    g.add_node("reviewer", reviewer_node)

    g.set_entry_point("planner")
    g.add_edge("planner", "researcher")
    g.add_edge("researcher", "writer")
    g.add_edge("writer", "reviewer")
    g.add_conditional_edges(
        "reviewer",
        route_after_review,
        {"writer": "writer", END: END},
    )
    return g.compile()


# ── Streamlit UI ───────────────────────────────────────────────────────────────

st.title("Research Assistant")

with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input("Google API Key", type="password", placeholder="AIza...")
    st.caption("Get your key at [aistudio.google.com](https://aistudio.google.com)")
    tavily_api_key = st.text_input("Tavily API Key", type="password", placeholder="tvly-...")
    st.caption("Get your key at [tavily.com](https://tavily.com)")

if not api_key or not tavily_api_key:
    st.info("Enter your Google API Key and Tavily API Key in the sidebar to get started.")
    st.stop()

question = st.text_input("Enter your research question:")

if st.button("Run") and question.strip():
    with st.spinner("Running research pipeline…"):
        initial: ResearchState = {
            "api_key": api_key,
            "tavily_api_key": tavily_api_key,
            "user_question": question,
            "plan": "",
            "research_notes": [],
            "draft_answer": "",
            "reviewer_feedback": "",
            "reviewer_passed": False,
            "iteration": 0,
        }
        result: ResearchState = build_graph().invoke(initial)

    with st.expander("Plan"):
        st.write(result["plan"])

    with st.expander("Research Notes"):
        for note in result["research_notes"]:
            st.text(note)

    with st.expander("Draft Answer"):
        st.write(result["draft_answer"])

    with st.expander("Reviewer Feedback"):
        verdict = "PASSED" if result["reviewer_passed"] else "FAILED"
        st.caption(f"Status: {verdict} — {result['iteration']} iteration(s)")
        st.write(result["reviewer_feedback"])

    st.divider()
    st.subheader("Final Answer")
    st.markdown(result["draft_answer"])
