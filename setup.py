from setuptools import setup, find_packages

setup(
    name="mcqgen",
    version="0.0.1",
    author="Shubham",
    description="MCQ Generator using Gemini and LangChain",
    packages=find_packages(),
    install_requires=[
        "langchain",
        "langchain-google-genai",
        "streamlit",
        "python-dotenv",
        "PyPDF2",
         "pandas",
    ],
    python_requires=">=3.10",
)
