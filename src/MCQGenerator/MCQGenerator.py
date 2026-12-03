import os
import json
import traceback
import pandas as pd

from dotenv import load_dotenv
from PyPDF2 import PdfReader

# Project modules
from src.MCQGenerator.utils import read_file, get_table_data
from src.MCQGenerator.logger import logger

# LangChain imports
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.chains import LLMChain, SequentialChain


#load environment variables from .env file
load_dotenv()

 # Load the Google API key from environment variables
key=os.getenv("GOOGLE_API_KEY") 


# Initialize the Google Generative AI model
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=key,
    max_output_tokens=4096
)

template = """
You are an expert teacher who specializes in creating multiple-choice questions (MCQs).

Your task is to generate {number} multiple-choice questions
based ONLY on the following text:

{text}

Subject: {subject}
Tone: {tone}

Instructions:
1. Generate exactly {number} MCQs.
2. Each question must have exactly four options (a, b, c, d).
3. Each question must have only one correct answer.
4. Include three meaningful and plausible incorrect options.
5. Questions should test understanding, not just memorization.
6. Use clear and simple language appropriate for the student.
7. Do not include information outside the provided text.
8. Avoid repeating questions.
9. Ensure the correct answer matches one of the four options.
10. Return valid JSON only. Do not include Markdown or explanations.

Use the following JSON format:

{response_json}
"""

quiz_generation_prompt = PromptTemplate(
    input_variables=[
        "number",
        "text",
        "subject",
        "tone",
        "response_json"
    ],
    template=template
)


quiz_chain = LLMChain(
    llm=llm,
    prompt=quiz_generation_prompt,
    output_key="quiz",verbose=True
)

evaluate_template = """
You are an expert educational evaluator who specializes in assessing student learning abilities.

Your task is to evaluate whether the generated multiple-choice questions (MCQs)
are suitable for the student's current ability level.

Student Level:
{student_level}

Student Previous Performance:
{student_performance}

Generated Quiz:
{quiz}

Instructions:

1. Evaluate each question based on the student's ability level.
2. Identify questions that are too easy for the student.
3. Identify questions that are too difficult for the student.
4. Check whether the questions test conceptual understanding.
5. Check whether the language is appropriate for the student.
6. Identify ambiguous or confusing questions.
7. Check whether all four options are meaningful and relevant.
8. Suggest improvements for unsuitable questions.
9. Recommend the appropriate difficulty level for the next quiz.
10. Do not change the original quiz.
11. Do not assume student knowledge that is not supported by the provided performance data.

Return valid JSON only, using this structure:

{{
    "overall_assessment": "",
    "suitable_questions": [],
    "too_easy_questions": [],
    "too_difficult_questions": [],
    "ambiguous_questions": [],
    "improvements": [],
    "recommended_level": "",
    "reason": ""
}}
"""
evaluate_prompt = PromptTemplate(
    input_variables=[
        "student_level",
        "student_performance",
        "quiz"
    ],
    template=evaluate_template
)

review_chain = LLMChain(
    llm=llm,
    prompt=evaluate_prompt,
    output_key="review",
    verbose=True
)

generate_sequential_chain = SequentialChain(
    chains=[quiz_chain, review_chain],

    input_variables=[
        "number",
        "text",
        "subject",
        "tone",
        "response_json",
        "student_level",
        "student_performance"
    ],

    output_variables=[
        "quiz",
        "review"
    ],

    verbose=True
)
