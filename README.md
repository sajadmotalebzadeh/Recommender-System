# Influencer & Project Recommender System 

This project is a **Flask-based recommender system** that connects **employers** and **influencers/freelancers**.  
It provides **recommendations** in both directions:
- Freelancers can find the most relevant **projects**.
- Employers can find the most suitable **freelancers**.
- Projects can be **categorized** automatically using **ParsBERT**.

---

##  Features
-  **Project Recommendations**: Suggests projects to freelancers based on their skill set.
-  **Freelancer Recommendations**: Suggests freelancers to employers based on project details.
-  **Project Categorization**: Uses ParsBERT to predict project categories.
-  **Web Interface**: User-friendly pages for both freelancers and employers.
-  **REST API + Swagger Docs**: Interactive API documentation for easy testing.

---

##  Tech Stack
- **Backend**: Flask
- **ML/NLP**: Transformers (ParsBERT), PyTorch
- **Vectorization**: TF-IDF + Cosine Similarity
- **Data Handling**: Pandas
- **API Docs**: Flasgger (Swagger)
