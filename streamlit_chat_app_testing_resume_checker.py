# Import the necessary libraries
import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
import PyPDF2
import docx
import io
import re
from typing import List, Dict
import json

# --- Page Configuration ---
st.set_page_config(
    page_title="📄 RAG Resume Checker", 
    page_icon="📄", 
    layout="wide"
)

st.title("📄 RAG Resume Checker")
st.caption("AI-powered resume analysis with industry best practices knowledge base")

# --- Knowledge Base Content ---
RESUME_KNOWLEDGE_BASE = [
    {
        "topic": "Resume Structure",
        "content": """
        A well-structured resume should include:
        1. Header with contact information (name, phone, email, LinkedIn, location)
        2. Professional summary or objective (2-3 sentences)
        3. Work experience section (reverse chronological order)
        4. Education section
        5. Skills section (technical and soft skills)
        6. Optional sections: Projects, Certifications, Awards, Volunteer work
        
        Length guidelines:
        - Entry-level: 1 page
        - Mid-level (3-10 years): 1-2 pages
        - Senior-level (10+ years): 2-3 pages maximum
        """
    },
    {
        "topic": "Work Experience Best Practices",
        "content": """
        Work experience should follow this format:
        - Job Title | Company Name | Dates | Location
        - Use bullet points (3-5 per role)
        - Start each bullet with strong action verbs
        - Include quantifiable achievements and metrics
        - Focus on accomplishments, not just responsibilities
        - Use past tense for previous roles, present tense for current role
        
        Strong action verbs: Led, Managed, Developed, Implemented, Increased, Reduced, Achieved, Created, Optimized, Streamlined
        
        Quantify achievements: "Increased sales by 25%", "Managed team of 8 people", "Reduced processing time by 40%"
        """
    },
    {
        "topic": "Skills Section Guidelines",
        "content": """
        Skills should be organized into categories:
        1. Technical Skills: Programming languages, software, tools
        2. Soft Skills: Leadership, communication, problem-solving
        3. Industry-specific skills: Domain knowledge, certifications
        
        Best practices:
        - List skills relevant to target job
        - Use specific technology names and versions
        - Group related skills together
        - Avoid generic terms like "Microsoft Office"
        - Include proficiency levels if relevant (Expert, Proficient, Familiar)
        """
    },
    {
        "topic": "Professional Summary",
        "content": """
        Professional summary guidelines:
        - 2-4 sentences maximum
        - Include years of experience
        - Highlight key skills and specializations
        - Mention notable achievements
        - Tailor to target role
        - Use active voice
        - Avoid first person pronouns (I, me, my)
        
        Example: "Experienced software engineer with 5+ years developing scalable web applications. Expert in Python, React, and cloud technologies. Led development of e-commerce platform serving 100k+ users with 99.9% uptime."
        """
    },
    {
        "topic": "Education Section",
        "content": """
        Education section format:
        - Degree Type | Major/Field | University Name | Graduation Year | GPA (if 3.5+)
        - List most recent degree first
        - Include relevant coursework for entry-level candidates
        - Add honors, dean's list, scholarships if applicable
        - For experienced professionals (5+ years), education can be brief
        - Include certifications and professional development
        """
    },
    {
        "topic": "Common Resume Mistakes",
        "content": """
        Common mistakes to avoid:
        1. Typos and grammatical errors
        2. Inconsistent formatting and fonts
        3. Using outdated email addresses
        4. Including personal information (age, photo, marital status)
        5. Using passive voice
        6. Generic objective statements
        7. Listing references or "References available upon request"
        8. Including irrelevant work experience
        9. Using unprofessional email addresses
        10. Inconsistent date formats
        11. Too much white space or too cramped
        12. Using tables or graphics that don't parse well by ATS
        """
    },
    {
        "topic": "ATS Optimization",
        "content": """
        Applicant Tracking System (ATS) optimization:
        - Use standard section headings (Experience, Education, Skills)
        - Include keywords from job description
        - Use standard fonts (Arial, Times New Roman, Calibri)
        - Avoid graphics, images, or complex formatting
        - Use bullet points instead of tables
        - Save as PDF and Word formats
        - Include both acronyms and full terms (e.g., "Search Engine Optimization (SEO)")
        - Use simple, clean formatting
        - Avoid headers/footers
        - Test resume parsing on ATS checkers
        """
    },
    {
        "topic": "Industry-Specific Guidelines",
        "content": """
        Technology/Software Engineering:
        - Emphasize programming languages, frameworks, databases
        - Include GitHub profile and portfolio projects
        - Mention agile methodologies, DevOps tools
        - Show impact through performance metrics
        
        Marketing/Sales:
        - Highlight campaign results and ROI
        - Include tools used (HubSpot, Salesforce, Google Analytics)
        - Show growth metrics and conversion rates
        
        Finance:
        - Include relevant certifications (CPA, CFA, FRM)
        - Highlight financial analysis tools
        - Show cost savings or revenue generation
        
        Healthcare:
        - List licenses and certifications
        - Include patient care metrics where appropriate
        - Mention EMR systems and medical software
        """
    }
]

# --- Sidebar Configuration ---
with st.sidebar:
    st.subheader("🔧 Settings")
    
    # API Key
    google_api_key = st.text_input("Google AI API Key", type="password")
    
    if google_api_key:
        st.success("✅ API Key configured")
    else:
        st.warning("⚠️ Please add your API key")
    
    st.divider()
    
    # Analysis Options
    st.subheader("🎯 Analysis Focus")
    
    analysis_type = st.multiselect(
        "What to analyze:",
        ["Overall Structure", "Work Experience", "Skills Section", "Professional Summary", 
         "Education", "ATS Compatibility", "Industry-Specific", "Grammar & Style"],
        default=["Overall Structure", "Work Experience", "ATS Compatibility"]
    )
    
    # Target Industry
    target_industry = st.selectbox(
        "Target Industry:",
        ["Technology", "Finance", "Healthcare", "Marketing/Sales", "Education", 
         "Manufacturing", "Consulting", "Government", "Non-Profit", "General"]
    )
    
    # Experience Level
    experience_level = st.selectbox(
        "Experience Level:",
        ["Entry-level (0-2 years)", "Mid-level (3-7 years)", "Senior-level (8-15 years)", "Executive (15+ years)"]
    )
    
    st.divider()
    
    # Clear button
    if st.button("🗑️ Clear Analysis"):
        for key in ['resume_text', 'analysis_results', 'vectorstore']:
            if key in st.session_state:
                del st.session_state[key]
        st.rerun()

# --- Helper Functions ---
def extract_text_from_pdf(pdf_file):
    """Extract text from PDF file"""
    try:
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text() + "\n"
        return text
    except Exception as e:
        st.error(f"Error reading PDF: {e}")
        return None

def extract_text_from_docx(docx_file):
    """Extract text from DOCX file"""
    try:
        doc = docx.Document(docx_file)
        text = ""
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
        return text
    except Exception as e:
        st.error(f"Error reading DOCX: {e}")
        return None

def create_vector_store(api_key):
    """Create vector store from knowledge base"""
    if 'vectorstore' in st.session_state:
        return st.session_state.vectorstore
    
    try:
        # Create embeddings
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=api_key
        )
        
        # Create documents from knowledge base
        documents = []
        for item in RESUME_KNOWLEDGE_BASE:
            doc = Document(
                page_content=item["content"],
                metadata={"topic": item["topic"]}
            )
            documents.append(doc)
        
        # Split documents
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        splits = text_splitter.split_documents(documents)
        
        # Create vector store
        vectorstore = FAISS.from_documents(splits, embeddings)
        st.session_state.vectorstore = vectorstore
        
        return vectorstore
        
    except Exception as e:
        st.error(f"Error creating vector store: {e}")
        return None

def analyze_resume(resume_text, vectorstore, api_key, analysis_focus, industry, level):
    """Analyze resume using RAG"""
    try:
        # Initialize LLM
        llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            google_api_key=api_key,
            temperature=0.3
        )
        
        # Create custom prompt
        prompt_template = """
        You are an expert resume reviewer with years of experience in recruiting and HR. 
        
        Based on the following resume best practices knowledge:
        {context}
        
        Please analyze this resume for a {industry} industry position at {level} level:
        {resume_text}
        
        Focus your analysis on: {analysis_focus}
        
        Provide a comprehensive analysis including:
        1. **Overall Assessment** (Score out of 100)
        2. **Strengths** (What's done well)
        3. **Areas for Improvement** (Specific issues found)
        4. **Recommendations** (Actionable suggestions)
        5. **Industry-Specific Feedback** (Based on target industry)
        6. **ATS Compatibility** (How well it will perform with ATS)
        
        Format your response in clear sections with bullet points where appropriate.
        Be specific, constructive, and provide actionable feedback.
        """
        
        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "resume_text", "industry", "level", "analysis_focus"]
        )
        
        # Create retrieval QA chain
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=vectorstore.as_retriever(search_kwargs={"k": 5}),
            chain_type_kwargs={"prompt": prompt}
        )
        
        # Run analysis
        result = qa_chain.invoke({
            "query": f"Analyze this resume for {industry} industry at {level} level, focusing on {', '.join(analysis_focus)}",
            "resume_text": resume_text,
            "industry": industry,
            "level": level,
            "analysis_focus": ", ".join(analysis_focus)
        })
        
        return result["result"]
        
    except Exception as e:
        return f"Error during analysis: {e}"

# --- Main Application ---
if not google_api_key:
    st.info("🗝️ Please add your Google AI API key in the sidebar to start analyzing resumes.")
    st.markdown("""
    ### How to get your API key:
    1. Go to [Google AI Studio](https://makersuite.google.com/app/apikey)
    2. Create a new API key
    3. Copy and paste it in the sidebar
    """)
    st.stop()

# Create vector store
with st.spinner("🔍 Loading resume knowledge base..."):
    vectorstore = create_vector_store(google_api_key)

if not vectorstore:
    st.error("Failed to create knowledge base. Please check your API key.")
    st.stop()

# File upload section
st.subheader("📤 Upload Resume")

uploaded_file = st.file_uploader(
    "Choose your resume file",
    type=['pdf', 'docx', 'txt'],
    help="Supported formats: PDF, DOCX, TXT"
)

# Text input alternative
st.subheader("📝 Or Paste Resume Text")
resume_text_input = st.text_area(
    "Paste your resume text here:",
    height=200,
    placeholder="Copy and paste your resume text here..."
)

# Process uploaded file or text input
resume_text = ""

if uploaded_file is not None:
    with st.spinner("📖 Extracting text from file..."):
        if uploaded_file.type == "application/pdf":
            resume_text = extract_text_from_pdf(uploaded_file)
        elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
            resume_text = extract_text_from_docx(uploaded_file)
        elif uploaded_file.type == "text/plain":
            resume_text = str(uploaded_file.read(), "utf-8")
        
        if resume_text:
            st.success("✅ File processed successfully!")
            st.session_state.resume_text = resume_text
        else:
            st.error("❌ Failed to extract text from file.")

elif resume_text_input:
    resume_text = resume_text_input
    st.session_state.resume_text = resume_text

# Display preview of extracted text
if resume_text:
    with st.expander("👀 Preview Extracted Text"):
        st.text_area("Resume Text:", resume_text[:1000] + "..." if len(resume_text) > 1000 else resume_text, height=200)

# Analysis section
if resume_text and st.button("🔍 Analyze Resume", type="primary"):
    st.subheader("📊 Analysis Results")
    
    with st.spinner("🤖 Analyzing your resume..."):
        analysis = analyze_resume(
            resume_text,
            vectorstore,
            google_api_key,
            analysis_type,
            target_industry,
            experience_level
        )
        
        st.session_state.analysis_results = analysis

# Display results
if 'analysis_results' in st.session_state:
    st.subheader("📋 Resume Analysis Report")
    
    # Create tabs for different sections
    tab1, tab2, tab3 = st.tabs(["📊 Full Analysis", "💡 Quick Tips", "📄 Resume Preview"])
    
    with tab1:
        st.markdown(st.session_state.analysis_results)
        
        # Download analysis button
        st.download_button(
            label="💾 Download Analysis Report",
            data=st.session_state.analysis_results,
            file_name="resume_analysis_report.txt",
            mime="text/plain"
        )
    
    with tab2:
        st.markdown("""
        ### 🚀 Quick Resume Tips:
        
        **Essential Elements:**
        - ✅ Clear contact information at the top
        - ✅ Strong professional summary (2-3 sentences)
        - ✅ Quantified achievements with numbers/percentages
        - ✅ Relevant keywords from job descriptions
        - ✅ Consistent formatting and no typos
        
        **Red Flags to Avoid:**
        - ❌ Spelling and grammar mistakes
        - ❌ Generic objective statements
        - ❌ Gaps in employment without explanation
        - ❌ Irrelevant personal information
        - ❌ Inconsistent date formats
        
        **ATS Optimization:**
        - 🤖 Use standard section headers
        - 🤖 Include both acronyms and full terms
        - 🤖 Avoid graphics and complex formatting
        - 🤖 Use keywords from job postings
        """)
    
    with tab3:
        if 'resume_text' in st.session_state:
            st.text_area(
                "Your Resume Text:",
                st.session_state.resume_text,
                height=400,
                disabled=True
            )

# Knowledge base section
st.divider()
st.subheader("📚 Resume Best Practices Knowledge Base")

with st.expander("🔍 Explore Knowledge Base"):
    knowledge_topic = st.selectbox(
        "Select topic to explore:",
        [item["topic"] for item in RESUME_KNOWLEDGE_BASE]
    )
    
    selected_content = next(
        (item["content"] for item in RESUME_KNOWLEDGE_BASE if item["topic"] == knowledge_topic),
        "Topic not found"
    )
    
    st.markdown(f"### {knowledge_topic}")
    st.markdown(selected_content)

# Footer
st.divider()
st.markdown(
    """
    <div style='text-align: center; color: #666;'>
        📄 RAG Resume Checker - Powered by Google's Gemini AI<br>
        🚀 Get expert resume feedback based on industry best practices!
    </div>
    """, 
    unsafe_allow_html=True
)