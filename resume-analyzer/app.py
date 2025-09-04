import streamlit as st
from langchain.llms import OpenAI
from langchain.chains.summarize import load_summarize_chain
from langchain.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os
from dotenv import load_dotenv
import tempfile

load_dotenv()

def analyze_resume(resume_file, keywords):
    """
    Analyzes a resume by summarizing it and rating it based on a set of keywords.
    """
    # Get the file extension
    file_extension = os.path.splitext(resume_file.name)[1]

    if file_extension not in [".pdf", ".txt", ".docx"]:
        st.error("Unsupported file format. Please upload a .pdf, .txt, or .docx file.")
        return None, None

    # Save the uploaded file to a temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as temp_file:
        temp_file.write(resume_file.getbuffer())
        temp_file_path = temp_file.name

    try:
        # Load the resume content
        if file_extension == ".pdf":
            loader = PyPDFLoader(temp_file_path)
        elif file_extension == ".txt":
            loader = TextLoader(temp_file_path)
        elif file_extension == ".docx":
            loader = Docx2txtLoader(temp_file_path)

        documents = loader.load()
    finally:
        os.remove(temp_file_path)


    # Split the resume into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    texts = text_splitter.split_documents(documents)

    # Create the summarization chain
    llm = OpenAI(temperature=0, openai_api_key=os.environ["OPENAI_API_KEY"])
    chain = load_summarize_chain(llm, chain_type="map_reduce")

    # Summarize the resume
    summary = chain.run(texts)

    # Rate the resume based on the keywords
    rating = 0
    for keyword in keywords:
        if keyword.lower() in summary.lower():
            rating += 1

    return summary, rating

def main():
    """
    The main function of the Streamlit application.
    """
    st.title("AI Resume Analyzer")
    st.write("Upload your resume and enter a list of keywords to get a summary and a rating.")

    # Upload the resume
    resume_file = st.file_uploader("Upload your resume (.pdf, .txt, or .docx):", type=["pdf", "txt", "docx"])

    # Get the keywords from the user
    keywords_str = st.text_input("Enter a comma-separated list of keywords:")
    keywords = [keyword.strip() for keyword in keywords_str.split(",")]

    if st.button("Analyze"):
        if resume_file and keywords:
            # Analyze the resume
            summary, rating = analyze_resume(resume_file, keywords)

            if summary is not None:
                # Display the results
                st.subheader("Summary:")
                st.write(summary)

                st.subheader("Rating:")
                st.write(f"{rating} out of {len(keywords)} keywords found.")
        else:
            st.warning("Please upload a resume and enter at least one keyword.")

if __name__ == "__main__":
    main()