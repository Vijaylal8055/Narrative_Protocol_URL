import os
import requests
from flask import Flask, request, render_template, jsonify
from io import BytesIO
from PyPDF2 import PdfReader
import docx
import openai
import json
import re

app = Flask(__name__)
openai.api_key = os.getenv("OPENAI_API_KEY")

# -----------------------------
# Helper functions
# -----------------------------
def extract_text_from_pdf(url):
    response = requests.get(url)
    pdf_file = BytesIO(response.content)
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

def extract_text_from_docx(url):
    response = requests.get(url)
    doc_file = BytesIO(response.content)
    doc = docx.Document(doc_file)
    text = ""
    for para in doc.paragraphs:
        text += para.text + "\n"
    return text

def chunk_text(text, max_chunk_size=2000):
    """Split text into chunks of ~max_chunk_size characters for GPT"""
    chunks = []
    start = 0
    while start < len(text):
        end = start + max_chunk_size
        if end < len(text):
            newline = text.rfind('\n', start, end)
            period = text.rfind('.', start, end)
            split_at = max(newline, period)
            if split_at > start:
                end = split_at + 1
        chunks.append(text[start:end].strip())
        start = end
    return chunks

# -----------------------------
# Clean GPT output
# -----------------------------
def clean_gpt_output(text):
    """Extract valid JSON and remove all traces of question type labels"""
    # Try to extract valid JSON from GPT output
    try:
        data = json.loads(text)
    except:
        match = re.search(r'\{.*\}|\[.*\]', text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group())
            except:
                return None
        else:
            return None

    # Super-aggressive cleaning
    for item in data:
        if 'question' in item:
            q = item['question']

            # Normalize spaces
            q = re.sub(r'\s+', ' ', q).strip()

            # Remove all known type labels (anywhere)
            q = re.sub(
                r'(\bopen[-\s]?ended\b|\btrue/false\b|\bmultiple[-\s]?choice\b|\blist\b)',
                '',
                q,
                flags=re.IGNORECASE
            )

            # Remove any leftover punctuation or spaces at the end
            q = re.sub(r'\s*[\.\!\:\-–\s]*$', '', q).strip()

            item['question'] = q
    return data

# -----------------------------
# GPT Question Generation
# -----------------------------
def generate_questions_from_chunk(chunk, max_retries=3):
    """Generate questions for a single text chunk"""
    prompt = f"""
    You are a helpful assistant. 
    Read the following text and generate as many questions and answers as possible in JSON format.
    Each object must have:
      - question: the question text
      - answer: the correct answer text

    Important:
    - Do NOT append question types like "open-ended", "multiple-choice", or "true/false" anywhere.
    - Do NOT include any extra text outside JSON.
    - Generate all possible questions from the text.

    Text:
    {chunk}
    """
    for _ in range(max_retries):
        response = openai.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.5
        )
        gpt_output = response.choices[0].message.content
        data = clean_gpt_output(gpt_output)
        if data:
            return data
    return []

def generate_questions_and_answers(text):
    """Split text into chunks and generate questions from each chunk"""
    chunks = chunk_text(text, max_chunk_size=2000)
    all_questions = []
    for chunk in chunks:
        q_list = generate_questions_from_chunk(chunk)
        all_questions.extend(q_list)
    # Remove duplicate questions
    seen = set()
    unique_questions = []
    for q in all_questions:
        key = q['question'].strip().lower()
        if key not in seen:
            seen.add(key)
            unique_questions.append(q)
    return unique_questions or [{"question": "Unable to generate valid questions.", "answer": ""}]

# -----------------------------
# Routes
# -----------------------------
@app.route('/')
def index():
    return render_template("index.html")

@app.route('/generate', methods=['POST'])
def generate():
    url = request.form.get('doc_url')
    if not url:
        return jsonify({"error": "No URL provided"}), 400

    try:
        # Determine file type
        if url.lower().endswith('.pdf'):
            text = extract_text_from_pdf(url)
        elif url.lower().endswith('.docx'):
            text = extract_text_from_docx(url)
        else:
            return jsonify({"error": "Unsupported file type. Only PDF and DOCX are supported."}), 400

        data = generate_questions_and_answers(text)
        return jsonify({"questions": data})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)
