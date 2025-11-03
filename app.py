import os
from uuid import uuid4
import streamlit as st
from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Qdrant
from qdrant_client import QdrantClient
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.tools.retriever import create_retriever_tool
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage

from typing import Annotated, Literal, Sequence
from typing_extensions import TypedDict
from functools import partial

from langchain import hub
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field

from langgraph.graph import END, StateGraph, START
from langgraph.prebuilt import tools_condition

# --- Load environment variables ---
load_dotenv()

# --- Set API keys from environment variables ---
st.session_state.qdrant_host = os.getenv("QDRANT_HOST")
st.session_state.qdrant_api_key = os.getenv("QDRANT_API_KEY")
st.session_state.gemini_api_key = os.getenv("GEMINI_API_KEY")

def initialize_components():
    try:
        embedding_model = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=st.session_state.gemini_api_key
        )

        client = QdrantClient(
            st.session_state.qdrant_host,
            api_key=st.session_state.qdrant_api_key
        )

        collection_name = "qdrant_db"
        if collection_name not in [c.name for c in client.get_collections().collections]:
            client.create_collection(
                collection_name=collection_name,
                vectors_config={"size": 768, "distance": "Cosine"}
            )

        db = Qdrant(
            client=client,
            collection_name="qdrant_db",
            embeddings=embedding_model,
        )

        return embedding_model, client, db

    except Exception as e:
        st.error(f"Initialization error: {str(e)}")
        return None, None, None

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

def grade_documents(state) -> Literal["generate", "rewrite"]:
    class grade(BaseModel):
        binary_score: str = Field(description="Relevance score 'yes' or 'no'")

    model = ChatGoogleGenerativeAI(api_key=st.session_state.gemini_api_key, temperature=0, model="gemini-2.0-flash", streaming=True)
    llm_with_tool = model.with_structured_output(grade)

    prompt = PromptTemplate(
        template="""You are a grader assessing relevance of a retrieved document to a user question.\n 
        Here is the retrieved document: \n\n {context} \n\n
        Here is the user question: {question} \n
        If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant. \n
        Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question.""",
        input_variables=["context", "question"],
    )

    chain = prompt | llm_with_tool
    messages = state["messages"]
    last_message = messages[-1]

    question = messages[0].content
    docs = last_message.content
    scored_result = chain.invoke({"question": question, "context": docs})
    return "generate" if scored_result.binary_score == "yes" else "rewrite"

def agent(state, tools):
    messages = state["messages"]
    model = ChatGoogleGenerativeAI(api_key=st.session_state.gemini_api_key, temperature=0, streaming=True, model="gemini-2.0-flash")
    model = model.bind_tools(tools)
    response = model.invoke(messages)
    return {"messages": [response]}

def rewrite(state):
    messages = state["messages"]
    question = messages[0].content
    msg = [
        HumanMessage(
            content=f"""\nLook at the input and try to reason about the underlying semantic intent / meaning.\nHere is the initial question:\n-------\n{question}\n-------\nFormulate an improved question:""",
        )
    ]
    model = ChatGoogleGenerativeAI(api_key=st.session_state.gemini_api_key, temperature=0, model="gemini-2.0-flash", streaming=True)
    response = model.invoke(msg)
    return {"messages": [response]}

def generate(state):
    messages = state["messages"]
    question = messages[0].content
    last_message = messages[-1]
    docs = last_message.content

    st.write("🧠 Final context sent to Gemini:", docs)

    prompt_template = PromptTemplate.from_template(
        "Use the following blog content to answer the user's question.\n\nContext:\n{context}\n\nQuestion: {question}"
    )

    chat_model = ChatGoogleGenerativeAI(api_key=st.session_state.gemini_api_key, model="gemini-2.0-flash", temperature=0, streaming=True)
    output_parser = StrOutputParser()
    rag_chain = prompt_template | chat_model | output_parser

    response = rag_chain.invoke({"context": docs, "question": question})
    return {"messages": [HumanMessage(content=response)]}

def get_graph(retriever_tool):
    tools = [retriever_tool]
    workflow = StateGraph(AgentState)

    workflow.add_node("agent", partial(agent, tools=tools))

    class CustomToolNode(ToolNode):
        def invoke(self, state):
            tool_outputs = self.tool_executor.invoke(state["messages"])
            raw_docs = tool_outputs[0].args.get("documents") or tool_outputs[0].args.get("result") or ""

            if isinstance(raw_docs, list):
                try:
                    retrieved_docs = "\n\n".join([doc.page_content for doc in raw_docs])
                except Exception:
                    retrieved_docs = str(raw_docs)
            else:
                retrieved_docs = str(raw_docs)

            st.write("📄 Retrieved Docs:", retrieved_docs)

            new_messages = state["messages"] + [HumanMessage(content=retrieved_docs)]
            return {"messages": new_messages}

    retrieve = CustomToolNode(tools)

    workflow.add_node("retrieve", retrieve)
    workflow.add_node("rewrite", rewrite)
    workflow.add_node("generate", generate)

    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", tools_condition, {"tools": "retrieve", END: END})
    workflow.add_conditional_edges("retrieve", grade_documents)
    workflow.add_edge("generate", END)
    workflow.add_edge("rewrite", "agent")

    return workflow.compile()

def generate_message(graph, inputs):
    for output in graph.stream(inputs):
        for key, value in output.items():
            if isinstance(value, dict) and "messages" in value:
                return value["messages"][-1]
    return None

def add_documents_to_qdrant(url, db):
    try:
        docs = WebBaseLoader(url).load()

        text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(chunk_size=100, chunk_overlap=50)
        doc_chunks = text_splitter.split_documents(docs)

        uuids = [str(uuid4()) for _ in range(len(doc_chunks))]
        db.add_documents(documents=doc_chunks, ids=uuids)
        return True
    except Exception as e:
        st.error(f"Error adding documents: {str(e)}")
        return False

def main():
    st.set_page_config(page_title="Blott Blog Search", layout="centered")

    with open("new.html", "r") as file:
        html_content = file.read()
        st.markdown(html_content, unsafe_allow_html=True)

    st.image("MainImage1.jpg", use_column_width=True)

    if not all([st.session_state.qdrant_host, 
                st.session_state.qdrant_api_key, 
                st.session_state.gemini_api_key]):
        st.warning("Please set your API keys in the .env file")
        return

    embedding_model, client, db = initialize_components()
    if not all([embedding_model, client, db]):
        return

    retriever = db.as_retriever(search_type="similarity", search_kwargs={"k": 8})
    retriever_tool = create_retriever_tool(
        retriever,
        "retrieve_blog_posts",
        "Search and return information from any blog content provided, including topics like food, health, tech, and more."
    )

    url = st.text_input(
        ":link: Paste the blog link:",
        placeholder="e.g., https://lilianweng.github.io/posts/2023-06-23-agent/"
    )
    if st.button("Enter URL"):
        if url:
            with st.spinner("Processing documents..."):
                if add_documents_to_qdrant(url, db):
                    st.success("Documents added successfully!")
                else:
                    st.error("Failed to add documents")
        else:
            st.warning("Please enter a URL")

    graph = get_graph(retriever_tool)
    query = st.text_area(
        ":bulb: Enter your query about the blog post:",
        placeholder="e.g., What does Lilian Weng say about the types of agent memory?"
    )

    if st.button("Submit Query"):
        if not query:
            st.warning("Please enter a query")
            return

        inputs = {"messages": [HumanMessage(content=query)]}
        with st.spinner("Generating response..."):
            try:
                response = generate_message(graph, inputs)
                if response:
                    st.markdown("### Response:")
                    st.write(response.content)
                else:
                    st.warning("No response generated.")
            except Exception as e:
                st.error(f"Error generating response: {str(e)}")

    st.markdown("---")
    st.write("Where LangChain meets LangGraph — a project crafted with care & ❤️ by [Sirisha](https://www.linkedin.com/in/sirisha-nk/)")

if __name__ == "__main__":
    main()