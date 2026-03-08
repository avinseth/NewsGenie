
# -----------------------------
# Install dependencies
# -----------------------------
#!pip install -U langgraph langchain langchain-community langchain-openai
#!pip install -U  google-search-results requests faiss-cpu sentence-transformers
#!pip install -U streamlit

#!pip install -U langgraph langchain langchain-community langchain-openai google-search-results requests faiss-cpu sentence-transformers streamlit


import os
import getpass
import os
import requests
from typing import Annotated, TypedDict, Literal
from langchain_openai import ChatOpenAI
from langchain_community.utilities import SerpAPIWrapper
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages


#os.environ["OPENROUTER_API_KEY"] = getpass.getpass("Enter OpenRouter API Key: ")
#os.environ["SERPAPI_API_KEY"] = getpass.getpass("Enter your_serpapi_key: ")
#os.environ["GNEWS_API_KEY"] = getpass.getpass("Enter your_gnews_key: ")
OPENROUTER_API_KEY = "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"
SERPAPI_KEY = "bdbbe3d86d7b04ad2273934b8b20cf2739d1686e8d3bf24ffc4c4869f645fefa"
GNEWS_API_KEY = "32d1420929eeb23734281b6825cc6d30"


import os
from typing import TypedDict

# -----------------------------
# LLM setup (OpenRouter)
# -----------------------------
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="openai/gpt-3.5-turbo",
    openai_api_key=OPENROUTER_API_KEY,
    #openai_api_key=os.environ.get("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
)

# 2. Initialize Web Search (SerpAPI)
#search = SerpAPIWrapper(serpapi_api_key=os.environ.get("SERPAPI_KEY"))
search = SerpAPIWrapper(serpapi_api_key=SERPAPI_KEY)

# Define the State
class State(TypedDict):
    messages: Annotated[list, add_messages]
    classification: str  # 'news', 'search', or 'chat'

def fetch_gnews(category: str = "general"):
    """Fetches top headlines from GNews and uses LLM to find the category of news and provide a concidse summary."""
    url = f"https://gnews.io/api/v4/top-headlines?category={category}&lang=en&apikey={GNEWS_API_KEY}"
    response = requests.get(url)
    if response.status_code == 200:
        articles = response.json().get("articles", [])
        if not articles: return "No news found."

        results = []
        for a in articles[:3]:
            title = a['title']
            # Using the 'description' field from GNews as the base summary
            raw_summary = a.get('description', 'No summary available.')

            # Optional: Use LLM to refine the summary (Project Requirement: Summarization)
            summary_prompt = f"Summarize this news snippet in 2 sentences: {raw_summary}"
            refined_summary = llm.invoke(summary_prompt).content

            results.append(f"📌 **{title}**\n{refined_summary}\n[Read more]({a['url']})")

        return "\n\n---\n\n".join(results)
    return "Could not fetch news at this time."


def supervisor(state: State):
    """Routes the query or asks for clarification if the intent is unclear."""
    last_message = state["messages"][-1].content
    system_prompt = (
        "You are the supervisor of an AI assistant. Analyze the user's input:\n"
        "1. If they want news (tech, sports, business), respond with 'news'.\n"
        "2. If they ask a specific factual question, respond with 'search'.\n"
        "3. If they are just chatting, respond with 'chat'.\n"
        "4. If the request is vague or you don't know what they want, ask a helpful "
        "clarifying question and start your response with 'clarify:'."
    )

    prompt = f"Classify this query as 'news', 'search', or 'chat'. Query: {last_message}"

    ai_response = llm.invoke([("system", system_prompt), ("user", last_message)]).content

    if ai_response.lower().startswith("clarify:"):
        # If clarification is needed, we return it as a message and stay in the graph
        clarification_text = ai_response.replace("clarify:", "").strip()
        return {"classification": "clarify", "messages": [("assistant", clarification_text)]} # Get the text content, then lowercase

    # Simple parsing logic
    category = 'chat'
    if 'news' in ai_response: category = 'news'
    elif 'search' in ai_response: category = 'search'

    return {"classification": category}

def news_node(state: State):
    """Handles news requests."""
    # Logic to detect category (Tech, Finance, Sports) from message
    msg = state["messages"][-1].content.lower()
    cat = "general"
    if "tech" in msg: cat = "technology"
    elif "finance" in msg or "money" in msg: cat = "business"
    elif "sports" in msg: cat = "sports"

    news_data = fetch_gnews(cat)
    return {"messages": [("assistant", f"Here is the latest {cat} news:\n{news_data}")]}

def search_node(state: State):
    """Handles general information queries via SerpAPI."""
    query = state["messages"][-1].content
    result = search.run(query)
    return {"messages": [("assistant", f"Based on my search: {result}")]}

def chat_node(state: State):
    """Handles general conversational queries."""
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


# Create the Graph
workflow = StateGraph(State)

# Add Nodes
workflow.add_node("supervisor", supervisor)
workflow.add_node("news_handler", news_node)
workflow.add_node("search_handler", search_node)
workflow.add_node("chat_handler", chat_node)

# Define Routing Logic
def route_query(state: State):
    if state["classification"] == "clarify":
        return END
    if state["classification"] == "news": return "news_handler"
    if state["classification"] == "search": return "search_handler"
    return "chat_handler"

# Build Edges
workflow.add_edge(START, "supervisor")
workflow.add_conditional_edges("supervisor", route_query)
workflow.add_edge("news_handler", END)
workflow.add_edge("search_handler", END)
workflow.add_edge("chat_handler", END)

# Compile
app = workflow.compile()

import streamlit as st
from langchain_core.messages import HumanMessage

# --- PAGE CONFIG ---
st.set_page_config(page_title="NewsGenie AI", page_icon="🤖")

# --- INITIALIZE STATE ---
# This ensures chat history and the graph app persist during reruns
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- STREAMLIT UI LAYOUT ---
st.title("🤖 NewsGenie: Your AI News Assistant")
st.markdown("Stay updated with reliable, real-time information.")

# 1. Sidebar for News Category Selection
with st.sidebar:
    st.header("Settings")
    news_category = st.selectbox(
        "Choose a News Category:",
        ("General", "Technology", "Business", "Sports")
    )
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# 2. Display Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 3. Chat Input and Logic
if prompt := st.chat_input("Ask me anything or get the latest news..."):
    # Display user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate Response using the LangGraph 'app' defined in previous steps
    with st.chat_message("assistant"):
        # We pass the category from the sidebar as context if needed
        inputs = {"messages": [HumanMessage(content=f"Category: {news_category}. Query: {prompt}")]}

        # Stream the result from our graph
        with st.spinner("Genie is thinking..."):
            final_state = app.invoke(inputs)
            response = final_state["messages"][-1].content

            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})