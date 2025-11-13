# Critical Thinking Question Generator & Evaluator

A Python-based system that uses multiple Large Language Models (LLMs) to generate and evaluate critical thinking questions from PDF documents using Retrieval-Augmented Generation (RAG).

## 🎯 Overview

This system analyzes PDF documents and generates critical thinking questions based on specific topics. It then evaluates the quality of these questions using both a qualitative assessment from an LLM and a suite of objective metrics from Python libraries.

## 🏗️ Architecture

The system follows a multi-stage pipeline:

1.  **Document Processing**: Loads and chunks PDF documents.
2.  **Vector Storage**: Creates embeddings and stores them in FAISS.
3.  **Question Generation**: Multiple LLMs generate questions.
4.  **Question Evaluation**: A dedicated LLM provides a qualitative evaluation, which is augmented by objective metrics for readability, grammar, and similarity.
5.  **Output Processing**: Cleans and formats the results.

## 🔧 Features

-   **Hybrid Evaluation**: Combines qualitative LLM-based evaluation with quantitative, objective metrics.
-   **Objective Metrics**: Calculates readability (Flesch Reading Ease, Flesch-Kincaid Grade), grammar errors, and cosine similarity to the source text.
-   **Multi-Model Question Generation**: Uses multiple LLMs for diverse question perspectives.
-   **RAG Implementation**: Retrieves relevant context from PDF documents.
-   **External Configuration**: Easily configure models, chunking, and other parameters in a separate `config.py` file.
-   **Secure API Key Management**: Uses a `.env` file to keep your API keys secure.
-   **Command-Line Interface**: Specify the PDF file and topic directly from the command line.

## 📋 Requirements

### Dependencies

```
langchain
langchain-groq
FAISS-cpu
pypdf
langchain-community
langchain-core
ollama
langchain-ollama
python-dotenv
py-readability-metrics
language-tool-python
spacy
```

### Installation

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_md
```

### External Requirements

1.  **Ollama**: Install and run locally with the `nomic-embed-text:latest` model.
2.  **Groq API Key**: Obtain from the Groq platform.
3.  **PDF Document**: You will need a PDF file to analyze.

## ⚙️ Configuration

### 1. API Key Setup

1.  In the root directory, create a file named `.env`.
2.  Add your Groq API key to this file as follows:
    ```
    GROQ_API_KEY="your_groq_api_key_here"
    ```
    You can use the `.env.example` file as a template.

### 2. Model and System Configuration

All system configurations are located in the `config.py` file. You can easily customize:
-   `GENERATOR_MODELS`: The list of LLMs used to generate questions.
-   `EVALUATOR_MODEL`: The LLM used to evaluate the questions.
-   `EMBEDDING_MODEL`: The model used for document embeddings.
-   `CHUNK_SIZE` and `CHUNK_OVERLAP`: Parameters for document splitting.

## 🚀 Usage

Run the script from your terminal using the following command:

```bash
python ct_quest_eva.py "path/to/your/document.pdf" "Your Topic"
```

**Example:**

```bash
python ct_quest_eva.py "attention-is-all-you-need-Paper.pdf" "attention mechanisms in neural networks"
```

## 📊 Output Format

The script will output the generated questions, followed by a two-part evaluation for each set of questions:

### 1. Qualitative Evaluation (from LLM)
```
**Question Quality Analysis:**

**Question 1:** [Restate the question]
- **Quality Rating:** [Excellent/Good/Fair/Poor]
- **Reasoning:** [Brief explanation]

...

**CRITICAL THINKING EFFECTIVENESS SCORE: [X/10]**
```

### 2. Objective Metrics
```
--- Objective Metrics ---

Question: **Question 1:** [Your question here]
  - Readability (Flesch Reading Ease): [score]
  - Readability (Flesch-Kincaid Grade): [score]
  - Grammar Errors: [count]
  - Similarity to Context: [score]

...
```

## 📁 File Structure

```
project/
├── ct_quest_eva.py             # Main application script
├── config.py                   # System configurations
├── requirements.txt            # Project dependencies
├── .env.example                # Example environment file
└── README.md                   # This file
```
