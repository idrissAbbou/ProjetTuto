import os
import requests
from flask import Flask, render_template, redirect, url_for, request, flash
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime

app = Flask(__name__)
app.config['SECRET_KEY'] = 'super-secret-fraud-key'

# Database: set env var DB_URL to override, e.g.:
# export DB_URL='mysql+pymysql://user:pass@localhost/fraud_db'
import os
app.config['SQLALCHEMY_DATABASE_URI'] = os.environ.get('DB_URL', 'mysql+pymysql://xana:Zenon48221389+@localhost/fraud_db')

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'

# API Endpoint for the XGBoost model (running via web/api.py)
FRAUD_API_URL = "http://127.0.0.1:5050/predict/xgb"

# --- Models ---
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(256), nullable=False)
    is_admin = db.Column(db.Boolean, default=False)
    balance = db.Column(db.Float, default=100000.0) # Give users 100k to start

class Transaction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    sender_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    receiver_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    amount = db.Column(db.Float, nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Snapshot of balances for ML evaluation
    old_balance_org = db.Column(db.Float)
    new_balance_orig = db.Column(db.Float)
    old_balance_dest = db.Column(db.Float)
    new_balance_dest = db.Column(db.Float)
    
    # Transaction type
    txn_type = db.Column(db.String(50), default="TRANSFER")
    
    # ML Result
    fraud_probability = db.Column(db.Float, default=0.0)
    is_flagged = db.Column(db.Boolean, default=False)

    sender = db.relationship('User', foreign_keys=[sender_id])
    receiver = db.relationship('User', foreign_keys=[receiver_id])

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# --- Routes ---
@app.route('/')
def index():
    if current_user.is_authenticated:
        if current_user.is_admin:
            return redirect(url_for('admin'))
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        user = User.query.filter_by(email=email).first()
        if user and check_password_hash(user.password, password):
            login_user(user)
            if user.is_admin:
                return redirect(url_for('admin'))
            return redirect(url_for('dashboard'))
        flash('Invalid credentials.', 'error')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        hashed_pw = generate_password_hash(password, method='pbkdf2:sha256')
        
        # Make the first user an admin for convenience
        is_admin = False
        if User.query.count() == 0:
            is_admin = True
            
        new_user = User(username=username, email=email, password=hashed_pw, is_admin=is_admin)
        try:
            db.session.add(new_user)
            db.session.commit()
            login_user(new_user)
            if is_admin:
                return redirect(url_for('admin'))
            return redirect(url_for('dashboard'))
        except:
            db.session.rollback()
            flash('Email or username already exists.', 'error')
    return render_template('register.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

@app.route('/dashboard', methods=['GET', 'POST'])
@login_required
def dashboard():
    if current_user.is_admin:
        return redirect(url_for('admin'))
        
    users = User.query.filter(User.id != current_user.id).all()
    
    if request.method == 'POST':
        receiver_id = request.form.get('receiver_id')
        amount = float(request.form.get('amount', 0))
        txn_type = request.form.get('type', 'TRANSFER')
        receiver = User.query.get(receiver_id)
        
        if not receiver or amount <= 0:
            flash('Invalid transaction.', 'error')
            return redirect(url_for('dashboard'))

        if current_user.balance < amount:
            flash('Insufficient balance to complete the transaction.', 'error')
            return redirect(url_for('dashboard'))

        # Prepare state
        old_org = current_user.balance
        old_dest = receiver.balance
        
        # Execute transfer
        new_org = old_org - amount
        new_dest = old_dest + amount
        
        # Let's call the fraud detection API to evaluate this transaction!
        payload = {
            "type": txn_type,
            "amount": amount,
            "oldbalanceOrg": old_org,
            "newbalanceOrig": new_org,
            "oldbalanceDest": old_dest,
            "newbalanceDest": new_dest
        }
        
        fraud_prob = 0.0
        is_flagged = False
        try:
            r = requests.post(FRAUD_API_URL, json=payload, timeout=2)
            if r.status_code == 200:
                data = r.json()
                fraud_prob = data.get('probability', 0.0)
                is_flagged = data.get('fraud', False)
        except Exception as e:
            print("ML API not available:", e)
            
        # Create transaction record
        txn = Transaction(
            sender_id=current_user.id,
            receiver_id=receiver.id,
            amount=amount,
            old_balance_org=old_org,
            new_balance_orig=new_org,
            old_balance_dest=old_dest,
            new_balance_dest=new_dest,
            txn_type=txn_type,
            fraud_probability=fraud_prob,
            is_flagged=is_flagged
        )
        
        # Actually update balances if you want them to persist (we do)
        current_user.balance = new_org
        receiver.balance = new_dest
        
        db.session.add(txn)
        db.session.commit()
        flash('Transaction sent.', 'success')
        
    transactions = Transaction.query.filter_by(sender_id=current_user.id).order_by(Transaction.timestamp.desc()).all()
    return render_template('dashboard.html', users=users, transactions=transactions)

@app.route('/admin')
@login_required
def admin():
    if not current_user.is_admin:
        return redirect(url_for('dashboard'))
    transactions = Transaction.query.order_by(Transaction.timestamp.desc()).all()
    return render_template('admin.html', transactions=transactions)

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True, port=8000)
