# File: app.py
from flask import Flask, render_template, request
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Load data
freelancers = pd.read_csv("freelancer_cleaned.csv")
projects = pd.read_csv("project_cleaned.csv")
freelancers['Skill'] = freelancers['Skill'].fillna('').astype(str).str.lower()
projects['Skill'] = projects['Skill'].fillna('').astype(str).str.lower()
projects['Detail'] = projects['Detail'].fillna('').astype(str).str.lower()

# Load model
MODEL_PATH = "./parsbert_project_classifier"
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

# Content-based recommendation: freelancer to projects
def recommend_projects_for_freelancer(freelancer_id, top_n=5):
    user = freelancers[freelancers['ID'] == int(freelancer_id)].iloc[0]
    user_profile = user['Skill']
    projects['combined'] = projects['Skill'] + " " + projects['Detail']
    tfidf = TfidfVectorizer()
    tfidf_matrix = tfidf.fit_transform(projects['combined'])
    user_vector = tfidf.transform([user_profile])
    similarity = cosine_similarity(user_vector, tfidf_matrix).flatten()
    indices = similarity.argsort()[::-1][:top_n]
    return projects.iloc[indices][["ID", "Name", "Skill", "Wage"]]

# Content-based recommendation: project to freelancers
def recommend_freelancers_for_project(project_detail, top_n=5):
    tfidf = TfidfVectorizer()
    tfidf_matrix = tfidf.fit_transform(freelancers['Skill'])
    project_vector = tfidf.transform([project_detail])
    similarity = cosine_similarity(project_vector, tfidf_matrix).flatten()
    indices = similarity.argsort()[::-1][:top_n]
    return freelancers.iloc[indices][["ID", "Name", "Skill", "Score"]]

# ParsBERT classification
def categorize_project(detail):
    inputs = tokenizer(detail, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
        pred = outputs.logits.argmax(dim=1).item()
    return pred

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
            projects['combined'] = projects['Skill'] + " " + projects['Detail']
            tfidf = TfidfVectorizer()
            tfidf_matrix = tfidf.fit_transform(projects['combined'])
            user_vector = tfidf.transform([skill_input])
            similarity = cosine_similarity(user_vector, tfidf_matrix).flatten()
            indices = similarity.argsort()[::-1][:5]
            results = projects.iloc[indices][["ID", "Name", "Skill", "Wage"]]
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

if __name__ == '__main__':
    app.run(debug=True)
