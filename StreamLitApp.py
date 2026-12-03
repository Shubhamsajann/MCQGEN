import os
import json
import pandas as pd
import streamlit as st

from dotenv import load_dotenv

# Project modules
from src.MCQGenerator.utils import read_file, get_table_data
from src.MCQGenerator.logger import logger
from src.MCQGenerator.MCQGenerator import generate_sequential_chain

# Load environment variables
load_dotenv()

# Load response JSON format
with open("Response.json", "r") as f:
    Response_json = json.load(f)

Response_json = json.dumps(Response_json, indent=4)

# Streamlit application
st.title("MCQ Creator Application with LangChain and Google Generative AI")

with st.form("user_inputs"):

    uploaded_file = st.file_uploader(
        "Upload a PDF or TXT file",
        type=["pdf", "txt"]
    )

    number = st.number_input(
        "Number of MCQs to generate",
        min_value=1,
        max_value=20,
        value=5
    )

    subject = st.text_input("Subject")

    tone = st.selectbox(
        "Tone",
        ["Formal", "Informal", "Friendly", "Professional"]
    )

    student_level = st.selectbox(
        "Student Level",
        ["Beginner", "Intermediate", "Advanced"]
    )

    student_performance = st.text_area(
        "Student Previous Performance",
        placeholder="Example: Previous quiz score: 7/10"
    )

    submit_button = st.form_submit_button("Generate MCQs")

if submit_button:

    if uploaded_file is not None and subject:

        try:
            with st.spinner("Generating your MCQs..."):

                # Read uploaded file
                text = read_file(uploaded_file)

                # Generate quiz and evaluate student ability
                response = generate_sequential_chain.invoke({
                    "number": number,
                    "text": text,
                    "subject": subject,
                    "tone": tone,
                    "response_json": Response_json,
                    "student_level": student_level,
                    "student_performance": student_performance
                })

                # Convert generated quiz into table
                quiz_table_data = get_table_data(response["quiz"])

                if quiz_table_data:
                    st.subheader("Generated MCQs")
                    st.table(pd.DataFrame(quiz_table_data))

                    # Display student ability evaluation
                    st.subheader("Student Ability Evaluation")
                    st.write(response["review"])

                else:
                    st.error("Unable to convert generated quiz into a table.")

        except Exception as e:
            logger.exception("Error generating MCQs")
            st.error(f"Error generating MCQs: {e}")

    else:
        st.warning("Please upload a PDF or TXT file and enter a subject.")