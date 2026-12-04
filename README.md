# Cahier des charges — Système de détection de fraude Mobile Money

> **Projet** : Détection de fraude transactionnelle par IA (PaySim Dataset)
>
> **Type** : Classification supervisée & Analyse prédictive en temps réel

---

## 1. Contexte et objectifs

### 1.1 Problématique

Les transferts de fonds et services bancaires mobiles (Mobile Money) sont de plus en plus ciblés par des fraudes complexes (phishing, usurpation de compte, fraude amicale). Le défi majeur de ce projet est le déséquilibre extrême des classes :

* Les fraudes représentent seulement **0,129 %** de l'activité globale du réseau.
* L'évaluation ne peut reposer sur l'Accuracy. Nous devons maximiser le **Recall** (pour détecter un maximum de fraudes) tout en conservant une **Precision** élevée (pour éviter l'engorgement opérationnel dû aux fausses alertes).

### 1.2 Objectifs du projet

* Concevoir et valider un pipeline complet de prétraitement et de modélisation.
* Implémenter de l'ingénierie de caractéristiques métier (calcul d'erreurs de soldes).
* Entraîner et comparer deux stratégies algorithmiques :
  * **Random Forest** combiné avec un sous-échantillonnage de la classe majoritaire (*Random Under-Sampling*).
  * **XGBoost** entraîné sur le jeu complet en utilisant la pondération des classes (`scale_pos_weight`).
* Déployer une API REST temps réel sous Flask pour interroger les modèles sérialisés.
* Fournir des tableaux de bord web modernes pour la démo et le test unitaire des transactions.
* Implémenter une plateforme multi-utilisateurs complète (\texttt{fraud\_app}) avec un backend MySQL pour simuler des échanges financiers et une interface d'administration temps réel centralisant les alertes de fraude.
* Ajouter un **agent d'investigation automatisé** capable d'exécuter la prédiction, d'expliquer la décision avec SHAP et de générer un rapport structuré.
* Persister les résultats d'investigation dans une base SQL Server pour assurer une traçabilité décisionnelle.

---

## 2. Environnement technique

### 2.1 Stack logicielle

* **Langage** : Python 3.10+
* **Frameworks API** : Flask pour la plateforme web et FastAPI pour l'agent d'investigation
* **Interface Web** : HTML5, CSS3 (inspiré de Flowbite Theme), Vanilla Javascript

### 2.2 Dépendances Python

```bash
pip install pandas numpy scikit-learn xgboost joblib flask flask-sqlalchemy flask-login pymysql werkzeug requests
pip install fastapi uvicorn ollama shap pyodbc joblib
```

### 2.3 Composants de l'agent

* **FastAPI** : expose l'entrée HTTP `POST /analyze`.
* **Ollama** : exécute le modèle conversationnel local `qwen3:1.7b`.
* **Ollama Function Calling** : permet au modèle de sélectionner les outils `predict_fraud` et `explain_fraud`.
* **XGBoost** : fournit la prédiction et le score de modèle.
* **SHAP TreeExplainer** : calcule les contributions individuelles des 11 caractéristiques utilisées.
* **SQL Server** : stocke le rapport, la prédiction, le score brut, la base SHAP et les contributions JSON.

---

## 3. Données (PaySim Dataset)

### 3.1 Présentation des variables

Le dataset modélise 6 362 620 transactions contenant les colonnes suivantes :

* `step` : Pas de temps horaire (1 à 744).
* `type` : Type de transaction (`CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, `TRANSFER`).
* `amount` : Montant de l'opération.
* `oldbalanceOrg` / `newbalanceOrig` : Solde de l'émetteur avant / après transaction.
* `oldbalanceDest` / `newbalanceDest` : Solde du destinataire avant / après transaction.
* `isFraud` : Variable cible (0 = Légitime, 1 = Fraude).

### 3.2 Feature Engineering

Deux indicateurs comptables sont créés à la volée pour matérialiser les anomalies de solde :

$$
\text{errorBalanceOrig} = \text{newbalanceOrig} + \text{amount} - \text{oldbalanceOrg}
$$

$$
\text{errorBalanceDest} = \text{oldbalanceDest} + \text{amount} - \text{newbalanceDest}
$$

---

## 4. Pipeline d'Inférence & API

Les modèles entraînés sont sauvegardés sous forme de fichiers `.pkl` dans le dossier `models/`.

![Architecture du Pipeline](graph.png)

### Endpoints de l'API

* `POST /predict/rf` : Inférence via le modèle Random Forest.
* `POST /predict/xgb` : Inférence via le modèle XGBoost.
* `GET /metrics/<model_name>` : Récupération des métriques d'évaluation hors ligne (PR-AUC, F1, Recall, Precision).

---

## 5. Organisation des fichiers

```
ProjetTuto/
├── agent/                # Agent d'investigation IA
│   ├── api.py            # API FastAPI, endpoint POST /analyze
│   ├── runner.py         # Boucle Ollama, sélection des outils et orchestration
│   └── tools/
│       ├── prediction.py # Prétraitement et prédiction XGBoost
│       ├── explanation.py # Explication SHAP du diagnostic
│       ├── database.py   # Persistance SQL Server
│       └── test_*.py     # Scripts de validation des outils
├── fraud_app/            # Plateforme multi-utilisateurs Flask/MySQL
│   ├── app.py            # Serveur principal (Port 8000)
│   ├── requirements.txt  # Dépendances Python
│   ├── seed.py           # Script de création de données de test
│   └── templates/        # Vues HTML (Tailwind/Flowbite)
├── models/               # Modèles entraînés (.pkl)
├── web/                  # API ML et tableaux de bords de test
│   ├── api.py            # Serveur d'inférence ML (Port 5050)
│   ├── index_rf.html     # Test interactif Random Forest
│   └── index_xgb.html    # Test interactif XGBoost
├── doc.md                # Cahier des charges (présent document)
├── rapport_final.tex     # Rapport académique complet
├── export_models.py      # Entraînement et sérialisation automatique
├── AIML_MODELS.ipynb     # Évaluation et de modélisation
└── EDA_AIML_Dataset.ipynb # Analyse exploratoire

---
```

## 6. Guide d'utilisation

### 6.1 Démarrer le moteur d'inférence (API ML)

Avant de lancer toute interface, le service d'Intelligence Artificielle doit être actif. Il écoute sur le port **5050**.

```bash
cd /home/xana/ProjetTuto
python web/api.py
```

### 6.2 Tester les modèles individuellement (Frontend basique)

Une fois l'API démarrée, vous pouvez tester manuellement les algorithmes en ouvrant les fichiers HTML statiques dans un navigateur :

* `web/index_xgb.html` pour tester XGBoost.
* `web/index_rf.html` pour tester Random Forest.
  *(Ouvrez directement ces fichiers dans Chrome/Firefox via l'explorateur de fichiers).*

### 6.3 Démarrer la plateforme multi-utilisateurs (Dashboard)

Cette application complète simule une banque en ligne. Elle tourne sur le port **8000** et nécessite l'API (port 5050) pour évaluer les transactions en arrière-plan.

**Prérequis** : Une base de données MySQL doit exister (ex: `fraud_db`). Configurer l'URL de la base dans la variable d'environnement `DB_URL` ou adapter `app.py`.

```bash
cd /home/xana/ProjetTuto/fraud_app
pip install -r requirements.txt
python app.py
```

* **Accès utilisateur / admin** : Ouvrez `http://127.0.0.1:8000`
* **Données de test (Optionnel)** : Pour générer 3 utilisateurs de démonstration et des transactions (2 légitimes, 1 frauduleuse), lancez :
  ```bash
  python seed.py
  ```
* **Comptes générés** :
  * L'administrateur (Accès au tableau de bord complet avec scores XGBoost) : L'identifiant est le **premier utilisateur inscrit** (ex: `admin@test.com`, mot de passe : `Admin1234`).
  * Comptes de test du script de seed : `alice@test.com` (Alice1234), `bob@test.com` (Bob12345), `carol@test.com` (Carol123).

### 6.4 Fonctionnalités du Dashboard

* **Moniteur Administrateur** : Affiche toutes les transactions en temps réel avec le score de fraude (probabilité XGBoost) de 0 à 100%.
* **Portail Utilisateur** : Permet à chaque utilisateur de faire des virements vers d'autres membres (types supportés : PAYMENT, TRANSFER, CASH_OUT, etc.) en bloquant automatiquement les montants supérieurs à leur solde disponible.

---

## 7. Agent d'investigation fraudueuse

### 7.1 Flux d'investigation

L'agent transforme une transaction déjà identifiée en dossier d'investigation explicable :

1. FastAPI reçoit `transaction_id` et les six champs de transaction.
2. Le runner demande au modèle local Ollama de suivre le workflow défini dans le prompt système.
3. L'outil `predict_fraud` valide les données, calcule les deux erreurs de solde, encode le type de transaction et appelle le modèle XGBoost.
4. L'outil `explain_fraud` utilise `SHAP.TreeExplainer` avec la sortie brute du modèle.
5. Le modèle Ollama rédige un rapport de 100 à 150 mots en s'appuyant sur les résultats.
6. `save_fraud_report` insère le diagnostic dans la table SQL Server `dbo.FraudReports`.

### 7.2 Signification des sorties SHAP

* Une valeur SHAP positive pousse la sortie brute du modèle vers la fraude.
* Une valeur SHAP négative pousse la sortie vers une classification légitime.
* Les valeurs SHAP représentent des contributions du modèle, pas des causalités ni des probabilités.
* `fraud_score` est un score XGBoost non calibré ; il ne doit pas être présenté comme une probabilité réelle sans calibration.
* La vérification d'additivité compare `baseline + somme(SHAP)` à la sortie brute XGBoost.

### 7.3 Démarrer l'agent

Installer et démarrer Ollama, puis charger le modèle utilisé par le projet :

```bash
ollama pull qwen3:1.7b
ollama serve
```

Depuis la racine du projet, démarrer l'API agent :

```bash
uvicorn agent.api:app --reload --port 8001
```

La documentation interactive est disponible sur `http://127.0.0.1:8001/docs`.

### 7.4 Exemple d'appel

```bash
curl -X POST "http://127.0.0.1:8001/analyze" ^
  -H "Content-Type: application/json" ^
  -d "{\"transaction_id\":16,\"type\":\"TRANSFER\",\"amount\":1000,\"oldbalanceOrg\":4560,\"newbalanceOrig\":3560,\"oldbalanceDest\":0,\"newbalanceDest\":1000}"
```

La réponse contient notamment `report` et `save_result`. Elle exige qu'Ollama soit accessible sur `http://localhost:11434`, que les pilotes ODBC 17 SQL Server soient installés et que `FraudMonitoringDB.dbo.FraudReports` soit disponible.

### 7.5 Schéma minimal de persistance

La table `dbo.FraudReports` doit contenir les colonnes suivantes :

* `TransactionId`
* `Prediction`
* `FraudScore`
* `RawModelOutput`
* `Baseline`
* `ExplanationMethod`
* `ShapExplanationJson`
* `AIReport`
