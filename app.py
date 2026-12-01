import os, json, re, hashlib
from pathlib import Path
import streamlit as st
from openai import OpenAI
import chromadb
from pypdf import PdfReader
from docx import Document

APP_DIR = Path(__file__).parent
DB_DIR = APP_DIR / "data" / "chroma"
DB_DIR.mkdir(parents=True, exist_ok=True)
COLLECTION_NAME = "qa_requirements"
EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"

st.set_page_config(page_title="AI QA Testing Assistant", page_icon="🧪", layout="wide")
st.title("🧪 AI QA Testing Assistant")
st.caption("RAG-powered workspace for requirement analysis, test design, coverage, bug reports and Playwright code.")

with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input("OpenAI API key", type="password", value=os.getenv("OPENAI_API_KEY", ""), help="Used for embeddings and AI responses. Not saved by this app.")
    chat_model = st.text_input("Chat model", value=CHAT_MODEL)
    st.caption("Your API key is used only for requests made from this local app.")
    st.divider()
    st.header("Knowledge base")
    if st.button("Clear indexed documents", type="secondary"):
        try:
            client = chromadb.PersistentClient(path=str(DB_DIR))
            client.delete_collection(COLLECTION_NAME)
            st.success("Knowledge base cleared.")
        except Exception as e:
            st.info("No indexed collection to clear, or it was already cleared.")

if not api_key:
    st.info("Enter your OpenAI API key in the sidebar to index documents and use AI features. The interface is ready to explore.")

client = chromadb.PersistentClient(path=str(DB_DIR))
collection = client.get_or_create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

def openai_client():
    if not api_key:
        raise RuntimeError("Enter your OpenAI API key in the sidebar first.")
    return OpenAI(api_key=api_key)

def extract_text(file):
    name = file.name.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(file)
        return "\n".join(p.extract_text() or "" for p in reader.pages)
    if name.endswith(".docx"):
        doc = Document(file)
        return "\n".join(p.text for p in doc.paragraphs)
    if name.endswith(".txt") or name.endswith(".md"):
        return file.getvalue().decode("utf-8", errors="replace")
    raise ValueError("Unsupported file. Upload PDF, DOCX, TXT or MD.")

def chunk_text(text, chunk_size=1200, overlap=200):
    text = re.sub(r"\s+", " ", text).strip()
    if not text: return []
    chunks=[]; start=0
    while start < len(text):
        end=min(start+chunk_size, len(text))
        chunks.append(text[start:end])
        if end == len(text): break
        start=max(0, end-overlap)
    return chunks

def index_files(files):
    ai=openai_client()
    added=0
    for f in files:
        raw=extract_text(f)
        chunks=chunk_text(raw)
        if not chunks:
            st.warning(f"No extractable text found in {f.name}.")
            continue
        digest=hashlib.sha256((f.name+raw).encode()).hexdigest()
        ids=[f"{digest}_{i}" for i in range(len(chunks))]
        vectors=[]
        for i in range(0,len(chunks),100):
            batch=chunks[i:i+100]
            vectors.extend([x.embedding for x in ai.embeddings.create(model=EMBED_MODEL, input=batch).data])
        collection.upsert(ids=ids, documents=chunks, embeddings=vectors, metadatas=[{"filename":f.name,"chunk":i,"digest":digest} for i in range(len(chunks))])
        added+=len(chunks)
    return added

def retrieve(question, n=5):
    if collection.count()==0: return []
    ai=openai_client()
    vec=ai.embeddings.create(model=EMBED_MODEL,input=[question]).data[0].embedding
    result=collection.query(query_embeddings=[vec], n_results=min(n,collection.count()), include=["documents","metadatas","distances"])
    items=[]
    for doc,meta,distance in zip(result.get("documents", [[]])[0], result.get("metadatas", [[]])[0], result.get("distances", [[]])[0]):
        items.append({"text":doc,"metadata":meta,"distance":distance})
    return items

def answer(prompt, context, system=None):
    ai=openai_client()
    system=system or "You are a careful software QA assistant. Use the supplied context when relevant. Do not invent requirement details. Clearly label assumptions and gaps. If the context does not contain the answer, say so."
    messages=[{"role":"system","content":system},{"role":"user","content":f"CONTEXT:\n{context or '[No retrieved context]'}\n\nREQUEST:\n{prompt}"}]
    resp=ai.chat.completions.create(model=chat_model,messages=messages,temperature=0.2)
    return resp.choices[0].message.content

def context_text(items):
    return "\n\n".join(f"[Source: {x['metadata'].get('filename','unknown')} | chunk {x['metadata'].get('chunk')} ]\n{x['text']}" for x in items)

def context_for(prompt):
    items=retrieve(prompt)
    return context_text(items), items

# Dashboard
c1,c2,c3=st.columns(3)
c1.metric("Indexed chunks", collection.count())
c2.metric("Embedding model", EMBED_MODEL)
c3.metric("Chat model", chat_model)

upload_tab, chat_tab, tests_tab, coverage_tab, bug_tab, code_tab = st.tabs(["📄 Documents", "💬 QA Chat", "🧾 Test Cases", "🎯 Coverage", "🐞 Bug Report", "🎭 Playwright Code"])

with upload_tab:
    st.subheader("Upload requirements and QA documentation")
    files=st.file_uploader("Upload PDF, DOCX, TXT or Markdown", type=["pdf","docx","txt","md"], accept_multiple_files=True)
    if st.button("Index uploaded documents", disabled=not files):
        try:
            with st.spinner("Extracting, chunking and embedding documents..."):
                n=index_files(files)
            st.success(f"Indexed {n} chunks. You can now query the knowledge base.")
        except Exception as e:
            st.error(str(e))
    st.markdown("**Indexing flow:** text extraction → chunking → embeddings → ChromaDB")

with chat_tab:
    st.subheader("Ask questions about your requirements")
    q=st.text_area("Question", placeholder="What are the requirements for login validation?", key="chatq")
    if st.button("Ask QA Assistant", key="askbtn") and q:
        try:
            with st.spinner("Retrieving context and generating answer..."):
                ctx, items=context_for(q)
                result=answer(q,ctx)
            st.markdown(result)
            with st.expander("Retrieved sources"):
                if items:
                    for i,x in enumerate(items,1):
                        st.markdown(f"**{i}. {x['metadata'].get('filename')} — chunk {x['metadata'].get('chunk')}** (distance: {x['distance']:.3f})")
                        st.write(x['text'])
                else: st.write("No indexed context found.")
        except Exception as e: st.error(str(e))

with tests_tab:
    st.subheader("Generate test cases")
    requirement=st.text_area("Optional: focus or paste a requirement", placeholder="Leave blank to use the indexed documents. Or focus on a specific feature.", key="testreq")
    style=st.selectbox("Test case types", ["Functional, negative, boundary and edge cases","Functional only","Negative and boundary cases","Security-focused scenarios","Exploratory testing ideas"])
    count=st.slider("Number of test cases",5,40,15)
    if st.button("Generate test cases"):
        try:
            prompt=f"Generate {count} detailed test cases. Include {style}. {requirement}. Use a table with Test Case ID, Requirement/Scenario, Preconditions, Steps, Test Data, Expected Result, Priority and Type. Do not invent unsupported requirement facts; label assumptions."
            ctx,items=context_for(prompt)
            result=answer(prompt,ctx,system="You are a senior QA engineer designing precise, traceable test cases. Ground test cases in provided requirements, and clearly label assumptions.")
            st.markdown(result)
            st.download_button("Download test cases (Markdown)", result, file_name="generated_test_cases.md", mime="text/markdown")
        except Exception as e: st.error(str(e))

with coverage_tab:
    st.subheader("Requirement coverage analysis")
    testcase_text=st.text_area("Paste existing test cases (optional)", placeholder="Paste test cases to compare against indexed requirements...", key="covtests")
    if st.button("Analyze coverage"):
        try:
            prompt="Analyze requirements coverage. Identify requirement IDs or statements, mapped test cases, coverage status (Covered, Partially Covered, Not Covered), gaps, risks and suggested test cases. Avoid claiming complete coverage without evidence. Existing test cases: " + testcase_text
            ctx,items=context_for(prompt)
            result=answer(prompt,ctx,system="You are a QA coverage analyst. Produce a traceable requirements-to-test coverage analysis and identify gaps without fabricating requirement IDs.")
            st.markdown(result)
            st.download_button("Download coverage analysis", result, file_name="coverage_analysis.md", mime="text/markdown")
        except Exception as e: st.error(str(e))

with bug_tab:
    st.subheader("Bug report assistant")
    title=st.text_input("Bug title or short description")
    steps=st.text_area("Steps to reproduce")
    actual=st.text_area("Actual result")
    expected=st.text_area("Expected result")
    environment=st.text_input("Environment", placeholder="Browser, OS, build, device...")
    if st.button("Create bug report"):
        try:
            prompt=f"Create a concise structured bug report. Title: {title}. Steps: {steps}. Actual: {actual}. Expected: {expected}. Environment: {environment}. Include severity and priority recommendations, but explain assumptions."
            ctx,items=context_for(prompt)
            result=answer(prompt,ctx,system="You are an experienced QA engineer. Create clear, reproducible defect reports. Do not invent missing details; mark them as Not provided.")
            st.markdown(result)
            st.download_button("Download bug report", result, file_name="bug_report.md", mime="text/markdown")
        except Exception as e: st.error(str(e))

with code_tab:
    st.subheader("Generate Playwright Python automation")
    automation_req=st.text_area("Describe the flow to automate", placeholder="Example: Verify that invalid credentials display an error on the login page.")
    framework=st.selectbox("Code style", ["pytest + Playwright + Page Object Model","pytest + Playwright (simple script)"])
    if st.button("Generate automation script"):
        try:
            prompt=f"Generate a maintainable Python Playwright automation script for this scenario: {automation_req}. Framework style: {framework}. Include clear locators, assertions, and comments. Do not invent selectors; use placeholders or explain what must be inspected if selectors are unknown."
            ctx,items=context_for(prompt)
            result=answer(prompt,ctx,system="You are a senior Python Playwright automation engineer. Generate safe, maintainable code grounded in requirements. Use placeholders for unknown UI selectors.")
            st.code(result, language="python")
            st.download_button("Download automation script", result, file_name="playwright_test.py", mime="text/plain")
        except Exception as e: st.error(str(e))

st.divider()
st.caption("Prototype: review AI-generated test cases and code before using them in a real project. API usage may incur provider costs. This app stores indexed document text locally in ChromaDB.")
