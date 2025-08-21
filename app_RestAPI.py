# File: app.py
from flask import Flask, request, jsonify, render_template
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from flasgger import Swagger
from flasgger.utils import swag_from

app = Flask(__name__)
swagger = Swagger(app)

# Load data
freelancers = pd.read_csv("freelancer_cleaned.csv")
projects = pd.read_csv("project_cleaned.csv")
freelancers['Skill'] = freelancers['Skill'].fillna('').astype(str).str.lower()
projects['Skill'] = projects['Skill'].fillna('').astype(str).str.lower()
projects['Detail'] = projects['Detail'].fillna('').astype(str).str.lower()

# Load ParsBERT model
MODEL_PATH = "./parsbert_project_classifier"
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

# Helper functions
def recommend_projects_by_skill(skill_input, top_n=5):
    projects['combined'] = projects['Skill'] + " " + projects['Detail']
    tfidf = TfidfVectorizer()
    tfidf_matrix = tfidf.fit_transform(projects['combined'])
    user_vector = tfidf.transform([skill_input])
    similarity = cosine_similarity(user_vector, tfidf_matrix).flatten()
    indices = similarity.argsort()[::-1][:top_n]
    return projects.iloc[indices][["ID", "Name", "Skill", "Wage"]]

def recommend_freelancers_for_project(project_detail, top_n=5):
    tfidf = TfidfVectorizer()
    tfidf_matrix = tfidf.fit_transform(freelancers['Skill'])
    project_vector = tfidf.transform([project_detail])
    similarity = cosine_similarity(project_vector, tfidf_matrix).flatten()
    indices = similarity.argsort()[::-1][:top_n]
    return freelancers.iloc[indices][["ID", "Name", "Skill", "Score"]]

def categorize_project(detail):
    inputs = tokenizer(detail, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
        pred = outputs.logits.argmax(dim=1).item()
    return pred

def success_response(message, data):
    return jsonify({"status": "success", "message": message, "data": data})

def error_response(message, code=400):
    return jsonify({"status": "error", "message": message}), code

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/freelancer', methods=['GET', 'POST'])
def freelancer():
    results = None
    if request.method == 'POST':
        skill_input = request.form.get('skills', '').lower()
        if skill_input:
            results = recommend_projects_by_skill(skill_input)
    return render_template('freelancer.html', results=results)

@app.route('/employer', methods=['GET', 'POST'])
def employer():
    results = None
    pred_category = None
    if request.method == 'POST':
        name = request.form.get('name')
        skill = request.form.get('skill')
        detail = request.form.get('detail')
        wage = request.form.get('wage')
        pred_category = categorize_project(detail)
        results = recommend_freelancers_for_project(skill + " " + detail)
    return render_template('employer.html', results=results, pred_category=pred_category)

# REST API Endpoints
@app.route('/api/recommend/projects', methods=['POST'])
@swag_from({
    'tags': ['Recommendations'],
    'parameters': [
        {
            'name': 'body',
            'in': 'body',
            'required': True,
            'schema': {
                'type': 'object',
                'properties': {
                    'skills': {
                        'type': 'string',
                        'example': 'python django طراحی سایت'
                    }
                }
            }
        }
    ],
    'responses': {
        200: {
            'description': 'List of recommended projects',
            'examples': {
                'application/json': {
                    "status": "success",
                    "message": "Projects recommended successfully",
                    "data": [
                        {"ID": 1, "Name": "طراحی وب", "Skill": "django", "Wage": 500000}
                    ]
                }
            }
        }
    }
})
def api_recommend_projects():
    data = request.get_json()
    skill_text = data.get("skills", "").strip().lower()
    if not skill_text:
        return error_response("Missing 'skills' field")
    results = recommend_projects_by_skill(skill_text)
    return success_response("Projects recommended successfully", results.to_dict(orient="records"))

@app.route('/api/recommend/freelancers', methods=['POST'])
@swag_from({
    'tags': ['Recommendations'],
    'parameters': [
        {
            'name': 'body',
            'in': 'body',
            'required': True,
            'schema': {
                'type': 'object',
                'properties': {
                    'skill': {'type': 'string', 'example': 'flutter'},
                    'detail': {'type': 'string', 'example': 'ساخت اپ موبایل'}
                }
            }
        }
    ],
    'responses': {
        200: {
            'description': 'List of recommended freelancers'
        }
    }
})
def api_recommend_freelancers():
    data = request.get_json()
    skill = data.get("skill", "")
    detail = data.get("detail", "")
    combined = f"{skill} {detail}".strip().lower()
    if not combined:
        return error_response("Missing 'skill' or 'detail'")
    results = recommend_freelancers_for_project(combined)
    return success_response("Freelancers recommended successfully", results.to_dict(orient="records"))

@app.route('/api/categorize', methods=['POST'])
@swag_from({
    'tags': ['Classification'],
    'parameters': [
        {
            'name': 'body',
            'in': 'body',
            'required': True,
            'schema': {
                'type': 'object',
                'properties': {
                    'detail': {
                        'type': 'string',
                        'example': 'طراحی سایت فروشگاهی با درگاه پرداخت'
                    }
                }
            }
        }
    ],
    'responses': {
        200: {
            'description': 'Project category number'
        }
    }
})
def api_categorize():
    data = request.get_json()
    detail = data.get("detail", "").strip()
    if not detail:
        return error_response("Missing 'detail' field")
    category = categorize_project(detail)
    return success_response("Category predicted successfully", {"category": category})

if __name__ == '__main__':
    app.run(debug=True)