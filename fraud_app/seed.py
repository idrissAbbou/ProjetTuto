"""Seed script: creates 3 users + transactions (2 legit, 1 fraud)"""
import sys
sys.path.insert(0, '/home/xana/ProjetTuto/fraud_app')

from app import app, db, User, Transaction
from werkzeug.security import generate_password_hash
from datetime import datetime
import requests

API = "http://127.0.0.1:5050/predict/xgb"

def call_api(payload):
    try:
        r = requests.post(API, json=payload, timeout=3)
        d = r.json()
        return d.get('probability', 0.0), d.get('fraud', False)
    except:
        return 0.0, False

with app.app_context():
    # --- Create users ---
    users_data = [
        ("alice", "alice@test.com", "Alice1234"),
        ("bob",   "bob@test.com",   "Bob12345"),
        ("carol", "carol@test.com", "Carol123"),
    ]
    created = {}
    for username, email, pw in users_data:
        u = User.query.filter_by(email=email).first()
        if not u:
            u = User(username=username, email=email,
                     password=generate_password_hash(pw, method='pbkdf2:sha256'),
                     is_admin=False, balance=200000.0)
            db.session.add(u)
            db.session.commit()
            print(f"Created user: {username}")
        else:
            print(f"User exists: {username}")
        created[username] = u

    alice = created["alice"]
    bob   = created["bob"]
    carol = created["carol"]

    # --- Legit transaction 1: Alice → Bob, $9,839.64 (PAYMENT pattern) ---
    old_org  = alice.balance
    amount1  = 9839.64
    new_org  = old_org - amount1
    old_dest = bob.balance
    new_dest = old_dest + amount1

    prob, flagged = call_api({
        "type": "PAYMENT", "amount": amount1,
        "oldbalanceOrg": old_org, "newbalanceOrig": new_org,
        "oldbalanceDest": old_dest, "newbalanceDest": new_dest
    })
    t1 = Transaction(sender_id=alice.id, receiver_id=bob.id, amount=amount1,
                     old_balance_org=old_org, new_balance_orig=new_org,
                     old_balance_dest=old_dest, new_balance_dest=new_dest,
                     fraud_probability=prob, is_flagged=flagged)
    alice.balance = new_org
    bob.balance   = new_dest
    db.session.add(t1)
    db.session.commit()
    print(f"Legit txn 1 (Alice→Bob ${amount1}): prob={prob:.4f}, flagged={flagged}")

    # --- Legit transaction 2: Bob → Carol, $5,000 (normal transfer) ---
    old_org  = bob.balance
    amount2  = 5000.0
    new_org  = old_org - amount2
    old_dest = carol.balance
    new_dest = old_dest + amount2

    prob2, flagged2 = call_api({
        "type": "TRANSFER", "amount": amount2,
        "oldbalanceOrg": old_org, "newbalanceOrig": new_org,
        "oldbalanceDest": old_dest, "newbalanceDest": new_dest
    })
    t2 = Transaction(sender_id=bob.id, receiver_id=carol.id, amount=amount2,
                     old_balance_org=old_org, new_balance_orig=new_org,
                     old_balance_dest=old_dest, new_balance_dest=new_dest,
                     fraud_probability=prob2, is_flagged=flagged2)
    bob.balance   = new_org
    carol.balance = new_dest
    db.session.add(t2)
    db.session.commit()
    print(f"Legit txn 2 (Bob→Carol ${amount2}): prob={prob2:.4f}, flagged={flagged2}")

    # --- Fraudulent transaction: Carol → Alice ---
    # Classic fraud pattern: account emptied entirely, dest balance stays 0
    old_org  = carol.balance
    amount3  = carol.balance   # drain entire balance
    new_org  = 0.0             # account wiped to 0
    old_dest = 0.0             # destination starts at 0
    new_dest = 0.0             # destination balance doesn't update (mule)

    prob3, flagged3 = call_api({
        "type": "CASH_OUT", "amount": amount3,
        "oldbalanceOrg": old_org, "newbalanceOrig": new_org,
        "oldbalanceDest": old_dest, "newbalanceDest": new_dest
    })
    t3 = Transaction(sender_id=carol.id, receiver_id=alice.id, amount=amount3,
                     old_balance_org=old_org, new_balance_orig=new_org,
                     old_balance_dest=old_dest, new_balance_dest=new_dest,
                     fraud_probability=prob3, is_flagged=flagged3)
    carol.balance = new_org
    db.session.add(t3)
    db.session.commit()
    print(f"FRAUD txn  (Carol→Alice ${amount3:.2f}): prob={prob3:.4f}, flagged={flagged3}")

    print("\nDone! Open http://127.0.0.1:8000/admin to see results.")
