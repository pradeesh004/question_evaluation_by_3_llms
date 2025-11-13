import re
import argparse
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from langchain.chains.retrieval import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from dotenv import load_dotenv
import os
import config
from readability import Readability
import language_tool_python
import spacy

# Load environment variables from .env file
load_dotenv()

def get_llm(model_name, api_key):
    """Initializes and returns a ChatGroq LLM instance."""
    return ChatGroq(model_name=model_name, temperature=0.4, api_key=api_key)

def create_retriever(pdf_path):
    """Creates and returns a retriever and the full text from a PDF document."""
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    full_text = " ".join(doc.page_content for doc in docs)
    splitter = RecursiveCharacterTextSplitter(chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP)
    split_docs = splitter.split_documents(docs)
    embeddings = OllamaEmbeddings(model=config.EMBEDDING_MODEL)
    vector_store = FAISS.from_documents(split_docs, embeddings)
    return vector_store.as_retriever(), full_text

def generate_questions(llm, retriever, topic):
    """Generates critical thinking questions using a specified LLM."""
    prompt_template = """
    You are a critical thinking question generator. Your task is to analyze the following content and generate exactly 3 questions that test critical thinking ability based STRICTLY on the given content and topic.

    **IMPORTANT CONSTRAINTS:**
    - Generate questions ONLY from the provided content
    - Do NOT introduce external information or examples
    - Stay strictly within the boundaries of the given topic and content
    - Questions must be answerable using the provided content
    - Focus on the specific topic given

    Use the **critical thinking dimensions** (Who, What, Where, When, Why, How) as guidance to create thought-provoking questions that challenge reasoning and analysis.

    ### CONTENT:
    {context}

    ### TOPIC:
    {topic}

    ### TASK:
    Generate exactly **3 critical thinking questions** based strictly on the above content and the topic given.

    ### FORMAT:
    **Question 1:** [Your question here]
    **Question 2:** [Your question here]
    **Question 3:** [Your question here]
    """
    prompt = ChatPromptTemplate.from_template(prompt_template)
    doc_chain = create_stuff_documents_chain(llm, prompt)
    retrieval_chain = create_retrieval_chain(retriever, doc_chain)
    response = retrieval_chain.invoke({"input": topic, "topic": topic})
    return extract_questions_only(response['answer'])

def evaluate_questions(llm, retriever, questions):
    """Evaluates the quality of critical thinking questions using a specified LLM."""
    prompt_template = """
    You are a question quality evaluator for critical thinking assessments. Your task is to evaluate how effectively the given questions test a user's critical thinking capability.

    You will be given:
    - {questions}: The questions to be evaluated
    - {context}: The reference content the questions are based on

    **EVALUATION CRITERIA:**
    1. **Critical Thinking Depth Assessment:**
       - Do the questions require higher-order thinking skills (Analysis, Evaluation, Synthesis)?
    2. **Bloom's Taxonomy Level Analysis:**
       - Identify which cognitive levels each question targets (Analyze, Evaluate, Create).
    3. **Content Alignment:**
       - Are questions strictly based on the provided content?

    **OUTPUT FORMAT:**
    **Question Quality Analysis:**
    **Question 1:** [Restate the question]
    - **Quality Rating:** [Excellent/Good/Fair/Poor]
    - **Reasoning:** [Brief explanation]

    **Question 2:** [Restate the question]
    - **Quality Rating:** [Excellent/Good/Fair/Poor]
    - **Reasoning:** [Brief explanation]

    **Question 3:** [Restate the question]
    - **Quality Rating:** [Excellent/Good/Fair/Poor]
    - **Reasoning:** [Brief explanation]

    **Overall Assessment:**
    - **Strengths:** [What makes these questions effective?]
    - **Weaknesses:** [What are their limitations?]
    - **Recommendations:** [How could they be improved?]

    **CRITICAL THINKING EFFECTIVENESS SCORE: [X/10]**
    """
    prompt = ChatPromptTemplate.from_template(prompt_template)
    doc_chain = create_stuff_documents_chain(llm, prompt)
    retrieval_chain = create_retrieval_chain(retriever, doc_chain)
    response = retrieval_chain.invoke({"input": f"Evaluate these questions: {questions}", "questions": questions})
    return clean_evaluation_response(response['answer'])

def extract_questions_only(answer):
    """Extracts exactly 3 questions from the model's response."""
    answer = re.sub(r'<think>.*?</think>', '', answer, flags=re.DOTALL)

    # Improved patterns to find questions
    patterns = [
        r'\*\*Question (\d+):\*\*\s*(.*?)(?=\n\s*\*\*Question \d+:|\Z)',
        r'Question (\d+):\s*(.*?)(?=\nQuestion \d+:|\Z)',
        r'(\d+)\.\s*(.*?)(?=\n\d+\.|\Z)'
    ]

    all_questions = []
    for pattern in patterns:
        matches = re.findall(pattern, answer, re.DOTALL)
        if len(matches) >= 3:
            all_questions = [match[1].strip() for match in matches[:3]]
            break

    if not all_questions:
        # Fallback to splitting by newline if patterns fail
        lines = [line.strip() for line in answer.split('\n') if line.strip()]
        question_lines = [re.sub(r'^\*\*Question \d+:\*\*\s*|^Question \d+:\s*|^\d+\.\s*', '', line) for line in lines if re.match(r'(?:\*\*|)?Question \d+:|^\d+\.', line)]
        if len(question_lines) >= 3:
            all_questions = question_lines[:3]

    # Ensure we have exactly 3 questions, padding if necessary
    while len(all_questions) < 3:
        all_questions.append("[Question not generated properly]")

    return '\n\n'.join([f"**Question {i+1}:** {q}" for i, q in enumerate(all_questions[:3])])

def get_objective_metrics(questions_str, context, lang_tool, nlp):
    """
    Calculates objective metrics for a string of questions.
    """
    questions = [q.strip() for q in questions_str.split('\n\n') if q.strip()]
    metrics = []

    for q in questions:
        # Readability
        r = Readability(q)
        flesch_ease = r.flesch_kincaid().ease
        flesch_grade = r.flesch_kincaid().grade_level

        # Grammar
        matches = lang_tool.check(q)
        grammar_errors = len(matches)

        # Similarity
        doc1 = nlp(q)
        doc2 = nlp(context)
        similarity = doc1.similarity(doc2)

        metrics.append({
            "question": q,
            "readability": {
                "flesch_reading_ease": flesch_ease,
                "flesch_kincaid_grade": flesch_grade,
            },
            "grammar_errors": grammar_errors,
            "similarity_to_context": similarity,
        })
    return metrics

def clean_evaluation_response(answer):
    """Cleans the evaluation response."""
    answer = re.sub(r'<think>.*?</think>', '', answer, flags=re.DOTALL)

    # Extract content starting from the main header
    match = re.search(r'\*\*Question Quality Analysis:\*\*', answer, re.IGNORECASE)
    if match:
        answer = answer[match.start():]

    return answer.strip()

def main():
    parser = argparse.ArgumentParser(description="Generate and evaluate critical thinking questions from a PDF.")
    parser.add_argument("pdf_path", help="The full path to the PDF file.")
    parser.add_argument("topic", help="The topic to generate questions about.")
    args = parser.parse_args()

    # Configuration
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY not found in .env file")

    # --- Workflow ---
    print(f"1. Creating retriever for PDF: {args.pdf_path}...")
    retriever, full_text = create_retriever(args.pdf_path)

    print("\n2. Initializing evaluation tools...")
    lang_tool = language_tool_python.LanguageTool('en-US')
    nlp = spacy.load('en_core_web_md')

    print("\n3. Generating questions from different models...")
    all_generated_questions = {}
    for model_name in config.GENERATOR_MODELS:
        print(f"   - Using model: {model_name}")
        llm = get_llm(model_name, GROQ_API_KEY)
        generated_questions = generate_questions(llm, retriever, args.topic)
        all_generated_questions[model_name] = generated_questions
        print(f"--- Questions from {model_name} ---")
        print(generated_questions)
        print("-" * 40)

    print("\n4. Evaluating generated questions...")
    evaluator_llm = get_llm(config.EVALUATOR_MODEL, GROQ_API_KEY)
    for model_name, questions in all_generated_questions.items():
        print(f"--- Evaluating questions from {model_name} (using {config.EVALUATOR_MODEL}) ---")

        # Qualitative evaluation
        evaluation = evaluate_questions(evaluator_llm, retriever, questions)
        print(evaluation)

        # Objective metrics
        print("\n--- Objective Metrics ---")
        metrics = get_objective_metrics(questions, full_text, lang_tool, nlp)
        for metric in metrics:
            print(f"\nQuestion: {metric['question']}")
            print(f"  - Readability (Flesch Reading Ease): {metric['readability']['flesch_reading_ease']:.2f}")
            print(f"  - Readability (Flesch-Kincaid Grade): {metric['readability']['flesch_kincaid_grade']:.2f}")
            print(f"  - Grammar Errors: {metric['grammar_errors']}")
            print(f"  - Similarity to Context: {metric['similarity_to_context']:.2f}")

        print("=" * 50)

if __name__ == "__main__":
    main()
