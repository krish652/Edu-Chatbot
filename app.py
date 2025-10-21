import os
from flask import Flask, render_template, request, session, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
import PyPDF2
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from openai import OpenAI

# Config
OPENAI_API_KEY = 'API KEY'
client = OpenAI(api_key=OPENAI_API_KEY)

app = Flask(__name__)
app.secret_key = 'supersecretkey'  # Use a strong secret in production
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.login_view = 'login'
login_manager.init_app(app)

# User Model
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True)
    email = db.Column(db.String(150), unique=True)
    password_hash = db.Column(db.String(256))

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)
    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


document_chunks = []
document_embeddings = []

model = SentenceTransformer('all-MiniLM-L6-v2')
UPLOAD_FOLDER = 'data'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

def split_text(text, chunk_size=500):
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

def extract_text_from_pdf(pdf_path):
    text = ''
    with open(pdf_path, 'rb') as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            text += page.extract_text() or ''
    return text

def query_openai_llm(question):
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "You are a helpful assistant with expertise in robotics and machine learning."},
            {"role": "user", "content": question}
        ],
        max_tokens=512,
        temperature=0.2
    )
    return response.choices[0].message.content

# Routes:
@app.route('/')
def home():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    else:
        return redirect(url_for('login'))
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        if User.query.filter_by(email=email).first():
            flash('Email already registered!')
            return redirect(url_for('register'))
        new_user = User(username=username, email=email)
        new_user.set_password(password)
        db.session.add(new_user)
        db.session.commit()
        flash('Registration successful! Please log in.')
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        user = User.query.filter_by(email=email).first()
        if user and user.check_password(password):
            login_user(user)
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid credentials')
            return redirect(url_for('login'))
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('You have been logged out.')
    return redirect(url_for('home'))

@app.route('/dashboard')
@login_required
def dashboard():
    chat_history = session.get('chat_history', [])
    return render_template('dashboard.html', name=current_user.username, chat_history=chat_history)

@app.route('/upload', methods=['POST'])
@login_required
def upload_pdf():
    global document_chunks, document_embeddings
    if 'pdf_file' not in request.files:
        flash("No file part")
        return redirect(url_for('dashboard'))
    file = request.files['pdf_file']
    if file.filename == '':
        flash("No file selected")
        return redirect(url_for('dashboard'))
    if file and file.filename.endswith('.pdf'):
        save_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(save_path)
        extracted_text = extract_text_from_pdf(save_path)
        chunks = split_text(extracted_text)
        embeddings = model.encode(chunks)
        document_chunks = chunks
        document_embeddings = embeddings
        flash(f"Uploaded: {file.filename}")
        return redirect(url_for('dashboard'))
    else:
        flash("Only PDF files allowed")
        return redirect(url_for('dashboard'))

@app.route('/ask', methods=['POST'])
@login_required
def ask_question():
    global document_chunks, document_embeddings
    question = request.form['question']
    if 'chat_history' not in session:
        session['chat_history'] = []
    if document_embeddings is None or len(document_embeddings) == 0:
        answer = query_openai_llm(question)
    else:
        q_emb = model.encode([question])[0]
        sims = cosine_similarity([q_emb], document_embeddings)[0]
        best_idx = np.argmax(sims)
        answer = document_chunks[best_idx]
    session['chat_history'].append({'question': question, 'answer': answer})
    session.modified = True
    return redirect(url_for('dashboard'))

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True)
