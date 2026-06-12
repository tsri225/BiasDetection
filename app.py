import os
import io
from datetime import datetime, timezone
from functools import wraps

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from flask import (
    Flask, render_template, request, jsonify,
    session, redirect, url_for, send_file, abort
)
from flask_cors import CORS
from werkzeug.security import generate_password_hash, check_password_hash
from pymongo import MongoClient
from bson.objectid import ObjectId

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from dotenv import load_dotenv
import pickle
from bson.binary import Binary

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table,
        TableStyle, Image as RLImage, KeepTogether
    )
    REPORTLAB_AVAILABLE = True
except Exception:
    REPORTLAB_AVAILABLE = False

from datetime import timedelta

# IST offset: UTC+5:30 — works on all Python versions, no extra packages needed
IST = timezone(timedelta(hours=5, minutes=30))

try:
    from zoneinfo import ZoneInfo
except Exception:
    ZoneInfo = None

load_dotenv()

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static")
)
app.secret_key = os.getenv("SECRET_KEY", "change-this-secret-key")
CORS(app)

MONGO_URI = os.getenv("MONGO_URI", "mongodb://127.0.0.1:27017/")
MONGO_DB = os.getenv("MONGO_DB", "bias_detection_app")

client = MongoClient(MONGO_URI)
db = client[MONGO_DB]
users_collection = db.users
reports_collection = db.reports
def get_user_state(user_id):
    user = users_collection.find_one({"_id": ObjectId(user_id)})
    return user.get("progress", {})

def update_user_state(user_id, update_dict):
    users_collection.update_one(
        {"_id": ObjectId(user_id)},
        {"$set": {f"progress.{k}": v for k, v in update_dict.items()}}
    )

app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

MODEL_LABELS = {
    "random_forest": "Random Forest",
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "svm": "Support Vector Machine (SVM)",
    "knn": "K-Nearest Neighbors (KNN)"
}

current_data = {
    "dataset": None,
    "dataset_stats": None,
    "model": None,
    "X_train": None,
    "X_test": None,
    "y_train": None,
    "y_test": None,
    "demographics": None,
    "feature_names": None,
    "target_column": None,
    "demographic_columns": [],
    "analysis_results": None,
    "model_type": None,
    "train_metrics": None,
    "test_metrics": None,
    "last_report_id": None
}


def get_ist_now():
    if ZoneInfo:
        return datetime.now(ZoneInfo("Asia/Kolkata"))
    return datetime.now(IST)  # ✅ always returns correct IST time


def format_dt_ist(dt):
    if not dt:
        return "-"
    if isinstance(dt, str):
        try:
            dt = datetime.fromisoformat(dt)
        except Exception:
            return dt
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    if ZoneInfo:
        dt = dt.astimezone(ZoneInfo("Asia/Kolkata"))
    else:
        dt = dt.astimezone(IST)  # ✅ convert to IST manually
    return dt.strftime("%d %b %Y, %I:%M %p IST")


def login_required_page(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("signin_page"))
        return f(*args, **kwargs)
    return decorated


def api_login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session:
            return jsonify({"error": "Unauthorized"}), 401
        return f(*args, **kwargs)
    return decorated


def get_current_user():
    if "user_id" not in session:
        return None
    user = users_collection.find_one({"_id": ObjectId(session["user_id"])})
    if user:
        user["_id"] = str(user["_id"])
    return user


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() == "csv"


def to_numpy_1d(x):
    return np.asarray(x).ravel() if x is not None else None


def get_score_label(score):
    if score >= 80:
        return "Excellent - Low Bias"
    if score >= 60:
        return "Good - Acceptable Fairness"
    if score >= 40:
        return "Fair - Moderate Concerns"
    return "Poor - Significant Bias Detected"


def reset_runtime_state():
    current_data["dataset"] = None
    current_data["dataset_stats"] = None
    current_data["model"] = None
    current_data["X_train"] = None
    current_data["X_test"] = None
    current_data["y_train"] = None
    current_data["y_test"] = None
    current_data["demographics"] = None
    current_data["feature_names"] = None
    current_data["target_column"] = None
    current_data["demographic_columns"] = []
    current_data["analysis_results"] = None
    current_data["model_type"] = None
    current_data["train_metrics"] = None
    current_data["test_metrics"] = None
    current_data["last_report_id"] = None


def serialize_report(report):
    report["_id"] = str(report["_id"])
    report["created_at_display"] = format_dt_ist(report.get("created_at"))
    return report


@app.route("/")
def home():
    return render_template("home.html", user=get_current_user())


@app.route("/signin")
def signin_page():
    return render_template("signin.html", user=get_current_user())


@app.route("/signup")
def signup_page():
    return render_template("signup.html", user=get_current_user())


@app.route("/logout")
def logout():
    session.clear()
    reset_runtime_state()
    return redirect(url_for("home"))


@app.route("/step1")
@login_required_page
def step1_page():
    return render_template("step1_upload.html", user=get_current_user(), stats=current_data["dataset_stats"])


@app.route("/step2")
@login_required_page
def step2_page():
    state = get_user_state(session["user_id"])
    if not state.get("dataset_stats"):
        return redirect(url_for("step1_page"))
        
    return render_template(
        "step2_configure.html",
        user=get_current_user(),
        columns=state["dataset_stats"]["columns"]
    )


@app.route("/step3")
@login_required_page
def step3_page():
    if current_data["dataset"] is None:
        return redirect(url_for("step1_page"))
    if not current_data["target_column"] or not current_data["demographic_columns"]:
        return redirect(url_for("step2_page"))
    return render_template(
        "step3_train.html",
        user=get_current_user(),
        target_column=current_data["target_column"],
        demographic_columns=current_data["demographic_columns"],
        train_metrics=current_data["train_metrics"],
        test_metrics=current_data["test_metrics"],
        model_type=current_data["model_type"],
        model_labels=MODEL_LABELS
    )


@app.route("/step4")
@login_required_page
def step4_page():
    if current_data["model"] is None:
        return redirect(url_for("step3_page"))
    return render_template(
        "step4_analyze.html",
        user=get_current_user(),
        analysis=current_data["analysis_results"],
        last_report_id=current_data["last_report_id"]
    )


@app.route("/reports")
@login_required_page
def reports_page():
    reports = list(reports_collection.find({"user_id": session["user_id"]}).sort("created_at", -1))
    reports = [serialize_report(r) for r in reports]
    return render_template("reports.html", user=get_current_user(), reports=reports, model_labels=MODEL_LABELS)



@app.route("/report/<report_id>")
def view_report(report_id):
    report = db.reports.find_one({"_id": ObjectId(report_id)})
    if not report:
        abort(404, description="Report not found")
    if report and 'created_at' in report:
        utc_time = report['created_at']
        if utc_time.tzinfo is None:
            utc_time = utc_time.replace(tzinfo=timezone.utc)
        tz = ZoneInfo("Asia/Kolkata") if ZoneInfo else IST
        ist_time = utc_time.astimezone(tz)  # ✅ safe fallback
        report['created_at_display'] = ist_time.strftime("%d %b %Y, %I:%M %p")
    else:
        report['created_at_display'] = "Date not available"
    
    model_labels = {
        "random_forest": "Random Forest Classifier",
        "logistic_regression": "Logistic Regression",
        "svm": "Support Vector Machine",
        "xgboost": "XGBoost"
    }

    return render_template('veiw_report.html', report=report, model_labels=model_labels)


@app.route("/api/auth/signup", methods=["POST"])
def signup_api():
    data = request.get_json()
    name = data.get("name", "").strip()
    email = data.get("email", "").strip().lower()
    password = data.get("password", "").strip()

    if not name or not email or not password:
        return jsonify({"error": "Name, email and password are required"}), 400

    existing = users_collection.find_one({"email": email})
    if existing:
        return jsonify({"error": "Account already exists. Please sign in."}), 409

    user_id = users_collection.insert_one({
        "name": name,
        "email": email,
        "password": generate_password_hash(password),
        "created_at": datetime.now(timezone.utc)
    }).inserted_id

    session["user_id"] = str(user_id)
    session["user_name"] = name
    reset_runtime_state()
    return jsonify({"success": True, "redirect": url_for("step1_page")})


@app.route("/api/auth/signin", methods=["POST"])
def signin_api():
    data = request.get_json()
    email = data.get("email", "").strip().lower()
    password = data.get("password", "").strip()
    user = users_collection.find_one({"email": email})
    if not user or not check_password_hash(user["password"], password):
        return jsonify({"error": "Invalid credentials"}), 401
    session.clear() 
    session["user_id"] = str(user["_id"])
    session["user_name"] = user["name"]
    return jsonify({"success": True, "redirect": url_for("step1_page")})

@app.route("/api/upload", methods=["POST"])
@api_login_required
def upload_file():
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file provided"}), 400

        file = request.files["file"]
        if file.filename == "":
            return jsonify({"error": "No file selected"}), 400
        if not allowed_file(file.filename):
            return jsonify({"error": "Only CSV files are allowed"}), 400

        df = pd.read_csv(file)
        if df.empty:
            return jsonify({"error": "CSV file is empty"}), 400

        # CRITICAL FIX: Store the dataset in the runtime state
        current_data["dataset"] = df

        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

        stats = {
            "total_rows": int(len(df)),
            "total_columns": int(len(df.columns)),
            "numeric_columns": int(len(numeric_cols)),
            "categorical_columns": int(len(categorical_cols)),
            "columns": df.columns.tolist(),
            "sample_data": df.head(10).fillna("").to_dict(orient="records")
        }

        update_user_state(session["user_id"], {
            "dataset_stats": stats,
            "step": 1,
            "target_column": None,
            "demographic_columns": [],
            "analysis_results": None
        })

        return jsonify({"success": True, "stats": stats, "redirect": url_for("step2_page")})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/configure", methods=["POST"])
@api_login_required
def configure_analysis():
    try:
        if current_data["dataset"] is None:
            return jsonify({"error": "No dataset uploaded"}), 400

        data = request.get_json()
        target_column = data.get("target_column")
        demographic_columns = data.get("demographic_columns", [])

        if not target_column:
            return jsonify({"error": "Target column is required"}), 400
        if target_column not in current_data["dataset"].columns:
            return jsonify({"error": "Target column not found"}), 400
        if not demographic_columns:
            return jsonify({"error": "At least one demographic column is required"}), 400

        for col in demographic_columns:
            if col not in current_data["dataset"].columns:
                return jsonify({"error": f"{col} not found in dataset"}), 400

        current_data["target_column"] = target_column
        current_data["demographic_columns"] = demographic_columns
        current_data["model"] = None
        current_data["analysis_results"] = None
        current_data["last_report_id"] = None

        return jsonify({"success": True, "redirect": url_for("step3_page")})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/train", methods=["POST"])
@api_login_required
def train_model():
    try:
        if current_data["dataset"] is None:
            return jsonify({"error": "No dataset uploaded"}), 400

        data = request.get_json() or {}
        model_type = data.get("model_type", "logistic_regression")
        test_size = float(data.get("test_size", 0.2))

        df = current_data["dataset"].copy()
        target_col = current_data["target_column"]
        demo_cols = current_data["demographic_columns"]

        if target_col not in df.columns:
            return jsonify({"error": "Invalid target column"}), 400

        leak_terms = [
            "target", "label", "prediction", "predicted", "output",
            "decision", "result", "approved", "admitted", "selected"
        ]

        drop_cols = [target_col]
        for c in df.columns:
            cl = c.lower()
            if cl in ["id", "index", "row_id", "record_id", "user_id", "customer_id"]:
                drop_cols.append(c)
            elif cl.endswith("_id") and df[c].nunique() == len(df):
                drop_cols.append(c)
            elif any(term in cl for term in leak_terms) and c != target_col:
                drop_cols.append(c)

        feature_cols = [c for c in df.columns if c not in drop_cols]
        X = df[feature_cols].copy()
        y = df[target_col].copy()
        demographics_df = df[demo_cols].copy()

        feature_encoders = {}
        for col in X.columns:
            if str(X[col].dtype) in ["object", "category", "bool"]:
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))
                feature_encoders[col] = le

        target_encoder = None
        if str(y.dtype) in ["object", "category", "bool"]:
            target_encoder = LabelEncoder()
            y = target_encoder.fit_transform(y.astype(str))

        y = np.asarray(y).ravel()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=42,
            stratify=y
        )

        scaler = None
        X_train_model = X_train.copy()
        X_test_model = X_test.copy()

        if model_type in ["logistic_regression", "svm", "knn"]:
            scaler = StandardScaler()
            X_train_model = scaler.fit_transform(X_train)
            X_test_model = scaler.transform(X_test)

        if model_type == "random_forest":
            model = RandomForestClassifier(
                n_estimators=100,
                max_depth=4,
                min_samples_split=15,
                min_samples_leaf=8,
                max_features="sqrt",
                random_state=42
            )
        elif model_type == "logistic_regression":
            model = LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                C=0.4,
                random_state=42
            )
        elif model_type == "decision_tree":
            model = DecisionTreeClassifier(
                max_depth=4,
                min_samples_split=15,
                min_samples_leaf=8,
                random_state=42
            )
        elif model_type == "svm":
            model = SVC(
                kernel="rbf",
                probability=True,
                class_weight="balanced",
                C=0.8,
                random_state=42
            )
        elif model_type == "knn":
            model = KNeighborsClassifier(n_neighbors=11)
        else:
            model = LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                C=0.4,
                random_state=42
            )

        model.fit(X_train_model, y_train)

        y_pred_train = model.predict(X_train_model)
        y_pred_test = model.predict(X_test_model)

        def get_metrics(true, pred):
            return {
                "accuracy": float(accuracy_score(true, pred)),
                "precision": float(precision_score(true, pred, average="weighted", zero_division=0)),
                "recall": float(recall_score(true, pred, average="weighted", zero_division=0)),
                "f1_score": float(f1_score(true, pred, average="weighted", zero_division=0))
            }

        current_data.update({
            "model": model,
            "model_type": model_type,
            "X_train": X_train_model,
            "X_test": X_test_model,
            "y_train": np.asarray(y_train),
            "y_test": np.asarray(y_test),
            "demographics": demographics_df.loc[X_test.index].reset_index(drop=True),
            "feature_names": feature_cols,
            "train_metrics": get_metrics(y_train, y_pred_train),
            "test_metrics": get_metrics(y_test, y_pred_test),
            "feature_encoders": feature_encoders,
            "target_encoder": target_encoder,
            "scaler": scaler
        })

        return jsonify({
            "success": True,
            "train_metrics": current_data["train_metrics"],
            "test_metrics": current_data["test_metrics"],
            "feature_columns_used": feature_cols,
            "redirect": url_for("step4_page")
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


def calculate_fairness_metrics(bias_analysis):
    metrics = {}
    y_pred = np.asarray(current_data["model"].predict(current_data["X_test"])).ravel()
    y_true = np.asarray(current_data["y_test"]).ravel()
    metrics["overall_accuracy"] = float(accuracy_score(y_true, y_pred))

    scores = []

    for demo_col, groups in bias_analysis.items():
        valid_groups = [g for g in groups.values() if g.get("count", 0) >= 8]
        if len(valid_groups) < 2:
            continue

        positive_rates = [g["positive_rate"] for g in valid_groups]
        tprs = [g["true_positive_rate"] for g in valid_groups]
        fprs = [g["false_positive_rate"] for g in valid_groups]

        dp_diff = float(max(positive_rates) - min(positive_rates))
        eo_diff = float(max(tprs) - min(tprs))
        fpr_diff = float(max(fprs) - min(fprs))
        di_ratio = float(min(positive_rates) / max(positive_rates)) if max(positive_rates) > 0 else 0.0

        fairness_score = max(0.0, 100.0 * (1.0 - ((dp_diff + eo_diff + fpr_diff) / 3.0)))

        metrics[demo_col] = {
            "demographic_parity_diff": dp_diff,
            "equal_opportunity_diff": eo_diff,
            "false_positive_rate_diff": fpr_diff,
            "disparate_impact_ratio": di_ratio,
            "fairness_score": fairness_score
        }
        scores.append(fairness_score)

    metrics["overall_fairness_score"] = float(np.mean(scores)) if scores else 0.0
    metrics["overall_score_label"] = get_score_label(metrics["overall_fairness_score"])
    return metrics


def generate_recommendations(bias_analysis, fairness_metrics):
    recommendations = []
    overall_score = fairness_metrics.get("overall_fairness_score", 0.0)

    if overall_score < 60:
        recommendations.append({
            "severity": "high",
            "message": f"Critical fairness issues detected with fairness score {overall_score:.2f}.",
            "actions": [
                "Review imbalanced subgroup representation",
                "Audit proxy variables tied to demographics",
                "Apply fairness-aware mitigation"
            ]
        })
    elif overall_score < 75:
        recommendations.append({
            "severity": "medium",
            "message": f"Moderate fairness concerns detected with fairness score {overall_score:.2f}.",
            "actions": [
                "Inspect threshold effects across groups",
                "Revisit feature engineering",
                "Increase subgroup monitoring"
            ]
        })
    else:
        recommendations.append({
            "severity": "low",
            "message": f"Fairness appears comparatively strong with score {overall_score:.2f}.",
            "actions": [
                "Continue regular audits",
                "Test fairness drift on new data",
                "Monitor production subgroup outcomes"
            ]
        })

    for demo_col, groups in bias_analysis.items():
        rates = [g["positive_rate"] for g in groups.values()]
        if rates and (max(rates) - min(rates)) > 0.15:
            recommendations.append({
                "severity": "high",
                "message": f"Large prediction gap detected across {demo_col} groups.",
                "actions": [
                    f"Rebalance {demo_col} coverage in the dataset",
                    f"Review feature leakage tied to {demo_col}",
                    f"Add fairness thresholds for {demo_col}"
                ]
            })

    return recommendations


def generate_chart_data_for_js(bias_analysis):
    chart_data = {}
    for demo_col, groups in bias_analysis.items():
        labels = list(groups.keys())
        chart_data[demo_col] = {
            "labels": labels,
            "predicted_positive_rate": [round(groups[g]["positive_rate"] * 100, 2) for g in labels],
            "actual_positive_rate": [round(groups[g]["actual_positive_rate"] * 100, 2) for g in labels],
            "accuracy": [round(groups[g]["accuracy"] * 100, 2) for g in labels],
            "true_positive_rate": [round(groups[g]["true_positive_rate"] * 100, 2) for g in labels],
            "false_positive_rate": [round(groups[g]["false_positive_rate"] * 100, 2) for g in labels]
        }
    return chart_data


@app.route("/api/analyze", methods=["POST"])
@api_login_required
def analyze_bias():
    try:
        if current_data["model"] is None:
            return jsonify({"error": "No trained model available"}), 400

        y_pred = np.asarray(current_data["model"].predict(current_data["X_test"])).ravel()
        y_true = np.asarray(current_data["y_test"]).ravel()
        demographics = current_data["demographics"].copy()

        def make_groups(series, col_name):
            if pd.api.types.is_numeric_dtype(series):
                if "age" in col_name.lower():
                    return pd.cut(
                        series,
                        bins=[-np.inf, 25, 35, 50, np.inf],
                        labels=["<=25", "26-35", "36-50", "50+"]
                    ).astype(str)
                return pd.qcut(series, q=min(4, series.nunique()), duplicates="drop").astype(str)
            return series.astype(str)

        bias_analysis = {}

        for demo_col in current_data["demographic_columns"]:
            grouped = make_groups(demographics[demo_col], demo_col)
            analysis = {}

            for group in pd.Series(grouped).dropna().unique():
                mask = (pd.Series(grouped).to_numpy() == group)
                group_y_true = y_true[mask]
                group_y_pred = y_pred[mask]

                if len(group_y_true) < 8:
                    continue

                tp = int(np.sum((group_y_pred == 1) & (group_y_true == 1)))
                fp = int(np.sum((group_y_pred == 1) & (group_y_true == 0)))
                fn = int(np.sum((group_y_pred == 0) & (group_y_true == 1)))
                tn = int(np.sum((group_y_pred == 0) & (group_y_true == 0)))

                analysis[str(group)] = {
                    "count": int(len(group_y_true)),
                    "positive_rate": float(np.mean(group_y_pred == 1)),
                    "actual_positive_rate": float(np.mean(group_y_true == 1)),
                    "accuracy": float(accuracy_score(group_y_true, group_y_pred)),
                    "true_positive_rate": float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
                    "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "tn": tn
                }

            bias_analysis[demo_col] = analysis

        fairness_metrics = calculate_fairness_metrics(bias_analysis)
        recommendations = generate_recommendations(bias_analysis, fairness_metrics)
        chart_data = generate_chart_data_for_js(bias_analysis)

        current_data["analysis_results"] = {
            "bias_analysis": bias_analysis,
            "fairness_metrics": fairness_metrics,
            "recommendations": recommendations,
            "chart_data": chart_data
        }

        return jsonify({"success": True, "redirect": url_for("step4_page")})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/generate-report")
@api_login_required
def generate_report():
    try:
        if current_data["analysis_results"] is None:
            return jsonify({"error": "Please run bias analysis first"}), 400

        report = {
            "user_id": session["user_id"],
            "created_at": get_ist_now().astimezone(timezone.utc) if ZoneInfo else datetime.now(timezone.utc),
            "model_type": current_data["model_type"],
            "target_column": current_data["target_column"],
            "demographic_columns": current_data["demographic_columns"],
            "train_metrics": current_data["train_metrics"],
            "test_metrics": current_data["test_metrics"],
            "fairness_metrics": current_data["analysis_results"]["fairness_metrics"],
            "bias_analysis": current_data["analysis_results"]["bias_analysis"],
            "recommendations": current_data["analysis_results"]["recommendations"],
            "chart_data": current_data["analysis_results"]["chart_data"]
        }

        inserted = reports_collection.insert_one(report)
        current_data["last_report_id"] = str(inserted.inserted_id)

        saved_report = reports_collection.find_one({"_id": inserted.inserted_id})
        saved_report = serialize_report(saved_report)

        return jsonify({
            "success": True,
            "report": saved_report,
            "report_id": current_data["last_report_id"]
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/reports/<report_id>", methods=["DELETE"])
@api_login_required
def delete_report(report_id):
    try:
        result = reports_collection.delete_one({
            "_id": ObjectId(report_id),
            "user_id": session["user_id"]
        })
        if result.deleted_count == 0:
            return jsonify({"error": "Report not found"}), 404
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


def build_group_chart_image(title, labels, values_a, values_b, label_a, label_b, color_a, color_b):
    # 1. Increased figure width slightly for more breathing room
    # dynamic width adjustment
    dynamic_width = max(10, len(labels) * 0.4) 
    fig, ax = plt.subplots(figsize=(dynamic_width, 5))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#fbfdff")

    x = np.arange(len(labels))
    width = 0.35

    bars1 = ax.bar(x - width / 2, values_a, width, label=label_a, color=color_a, edgecolor="white", linewidth=0.8)
    bars2 = ax.bar(x + width / 2, values_b, width, label=label_b, color=color_b, edgecolor="white", linewidth=0.8)

    ax.set_title(title, fontsize=14, fontweight="bold", pad=20)
    ax.set_ylabel("Rate (%)")
    
    # 2. Optimized x-axis labels to prevent overlap
    ax.set_xticks(x)
    # Use a smaller font and 45-degree rotation if there are many labels
    rotation_angle = 45 if len(labels) > 10 else 25
    ax.set_xticklabels(labels, rotation=rotation_angle, ha="right", fontsize=9)
    
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2)
    ax.grid(axis="y", linestyle="--", alpha=0.2, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 3. Improved text placement logic to prevent vertical overlap
    def autolabel(bars):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.1f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 5),  # 5 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom',
                        fontsize=7,      # Smaller font size for bar labels
                        fontweight='bold',
                        color="#475569")

    autolabel(bars1)
    autolabel(bars2)

    # 4. Use tight_layout with extra bottom padding for the legend
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import HRFlowable
from reportlab.lib.units import inch

def build_pdf_report(report):
    """Build a rich PDF report using ReportLab with dynamic chart widths."""
    buf = io.BytesIO()

    if not REPORTLAB_AVAILABLE:
        # Fallback plain text if reportlab not installed
        text = f"ML Bias Detection Report\n\nTarget: {report.get('target_column')}\n"
        text += f"Model: {report.get('model_type')}\n"
        fm = report.get("fairness_metrics", {})
        text += f"Fairness Score: {fm.get('overall_fairness_score', 0):.2f}\n"
        buf.write(text.encode())
        buf.seek(0)
        return buf

    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        rightMargin=1.5*cm,
        leftMargin=1.5*cm,
        topMargin=1.5*cm,
        bottomMargin=1.5*cm
    )

    styles = getSampleStyleSheet()
    PRIMARY = colors.HexColor("#01696f")
    ACCENT = colors.HexColor("#d19900")
    DANGER = colors.HexColor("#a12c7b")
    LIGHT_BG = colors.HexColor("#f0ede7")
    DARK = colors.HexColor("#28251d")

    # Custom Styles
    title_style = ParagraphStyle("Title", parent=styles["Title"],
        textColor=PRIMARY, fontSize=24, spaceAfter=6, alignment=TA_CENTER)
    subtitle_style = ParagraphStyle("Subtitle", parent=styles["Normal"],
        textColor=colors.HexColor("#72706b"), fontSize=10, spaceAfter=16, alignment=TA_CENTER)
    h2_style = ParagraphStyle("H2", parent=styles["Heading2"],
        textColor=PRIMARY, fontSize=14, spaceBefore=18, spaceAfter=8)
    h3_style = ParagraphStyle("H3", parent=styles["Heading3"],
        textColor=DARK, fontSize=11, spaceBefore=12, spaceAfter=6)
    body_style = ParagraphStyle("Body", parent=styles["Normal"],
        fontSize=9, textColor=DARK, leading=14)
    bullet_style = ParagraphStyle("Bullet", parent=styles["Normal"],
        fontSize=9, textColor=DARK, leftIndent=18, spaceBefore=3)

    story = []

    # ── Cover ──
    story.append(Spacer(1, 0.2*inch))
    story.append(Paragraph("ML Bias Detection Report", title_style))
    
    # Use your IST formatting helper
    date_str = format_dt_ist(report.get("created_at"))
    story.append(Paragraph(f"Generated on {date_str}", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=PRIMARY, spaceAfter=16))

    # ── Summary Table ──
    story.append(Paragraph("Executive Summary", h2_style))
    fm = report.get("fairness_metrics", {})
    overall_score = fm.get("overall_fairness_score", 0)
    score_label = fm.get("overall_score_label", "-")
    score_color = PRIMARY if overall_score >= 60 else DANGER

    summary_data = [
        [Paragraph("<b>Field</b>", body_style), Paragraph("<b>Value</b>", body_style)],
        ["Target Column", str(report.get("target_column", "-"))],
        ["Demographic Columns", ", ".join(report.get("demographic_columns", []))],
        ["Model Type", str(report.get("model_type", "-")).replace("_", " ").title()],
        ["Overall Fairness Score", f"{overall_score:.2f} / 100"],
        ["Fairness Assessment", score_label],
        ["Overall Model Accuracy", f"{fm.get('overall_accuracy', 0)*100:.1f}%"],
    ]
    tbl = Table(summary_data, colWidths=[5.5*cm, 12.5*cm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d8d4cd")),
        ("TEXTCOLOR", (1, 4), (1, 5), score_color),
        ("FONTNAME", (1, 4), (1, 5), "Helvetica-Bold"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("PADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(tbl)

    # ── Model Metrics ──
    story.append(Paragraph("Model Performance Metrics", h2_style))
    train_m = report.get("train_metrics") or {}
    test_m = report.get("test_metrics") or {}

    metrics_data = [
        ["Metric", "Training Set", "Test Set"],
        ["Accuracy", f"{train_m.get('accuracy', 0)*100:.2f}%", f"{test_m.get('accuracy', 0)*100:.2f}%"],
        ["Precision", f"{train_m.get('precision', 0)*100:.2f}%", f"{test_m.get('precision', 0)*100:.2f}%"],
        ["Recall", f"{train_m.get('recall', 0)*100:.2f}%", f"{test_m.get('recall', 0)*100:.2f}%"],
        ["F1 Score", f"{train_m.get('f1_score', 0)*100:.2f}%", f"{test_m.get('f1_score', 0)*100:.2f}%"],
    ]
    mtbl = Table(metrics_data, colWidths=[6*cm, 6*cm, 6*cm])
    mtbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0c4e54")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d8d4cd")),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("PADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(mtbl)
    # ── Bias Charts ── (Refactored for Vertical Neatness)
    story.append(Paragraph("Bias Analysis Visualizations", h2_style))
    bias_analysis = report.get("bias_analysis", {})

    for demo_col, groups in bias_analysis.items():
        if not groups: continue
        story.append(Paragraph(f"{demo_col.title()} — Detailed Analysis", h3_style))

        labels = list(groups.keys())
        pred = [groups[g]["positive_rate"] * 100 for g in labels]
        actual = [groups[g]["actual_positive_rate"] * 100 for g in labels]
        acc = [groups[g].get("accuracy", 0) * 100 for g in labels]
        tpr = [groups[g].get("true_positive_rate", 0) * 100 for g in labels]
        fpr_vals = [groups[g].get("false_positive_rate", 0) * 100 for g in labels]

        # Helper to convert current plot to a ReportLab-ready image
        def get_plot_as_image(width_cm, height_cm):
            plt.tight_layout()
            b = io.BytesIO()
            plt.savefig(b, format="png", dpi=150, bbox_inches="tight")
            plt.close()
            b.seek(0)
            return RLImage(b, width=width_cm*cm, height=height_cm*cm)

        x = np.arange(len(labels))
        w = 0.35

        # 1. Positive Rate Comparison (Full Row)
        fig, ax = plt.subplots(figsize=(21, 8))
        ax.bar(x - w/2, pred, w, label="Predicted", color="#01696f", alpha=0.85)
        ax.bar(x + w/2, actual, w, label="Actual", color="#d19900", alpha=0.85)
        ax.set_title("Positive Rate Comparison", fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.set_ylabel("%")
        ax.legend()
        story.append(get_plot_as_image(20, 8))
        story.append(Spacer(1, 0.2*inch))

        # 2. Accuracy per Group (Full Row)
        fig, ax = plt.subplots(figsize=(21, 8))
        bars = ax.bar(labels, acc, color="#a12c7b", alpha=0.8)
        ax.set_title("Accuracy per Group", fontweight="bold")
        ax.set_ylabel("%")
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., h + 1, f'{h:.1f}%', ha='center', fontsize=9)
        story.append(get_plot_as_image(21, 8))
        story.append(Spacer(1, 0.2*inch))

        # 3. TPR vs FPR (Full Row - Fixed Visibility)
        fig, ax = plt.subplots(figsize=(21, 8))
        ax.bar(x - w/2, tpr, w, label="TPR", color="#01696f", alpha=0.75)
        ax.bar(x + w/2, fpr_vals, w, label="FPR", color="#3b82f6", alpha=0.75)
        ax.set_title("Fairness Metric: TPR vs FPR", fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.set_ylabel("%")
        ax.legend()
        for i, v in enumerate(fpr_vals):
            ax.text(i + w/2, v + 0.5, f"{v:.1f}%", ha="center", fontsize=8, color="#1e40af")
        
        story.append(get_plot_as_image(21, 8))
        story.append(Spacer(1, 0.4*inch))

        # Stats Table
        group_table_data = [["Group", "Count", "Pred%", "Act%", "Acc%", "TPR%", "FPR%"]]
        for g in labels:
            d = groups[g]
            group_table_data.append([
                str(g), str(d.get("count", "-")),
                f"{d.get('positive_rate', 0)*100:.1f}%",
                f"{d.get('actual_positive_rate', 0)*100:.1f}%",
                f"{d.get('accuracy', 0)*100:.1f}%",
                f"{d.get('true_positive_rate', 0)*100:.1f}%",
                f"{d.get('false_positive_rate', 0)*100:.1f}%",
            ])
        gt = Table(group_table_data, colWidths=[2.8*cm, 1.8*cm, 2.6*cm, 2.6*cm, 2.6*cm, 2.6*cm, 2.6*cm])
        gt.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d8d4cd")),
            ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ]))
        story.append(gt)
        story.append(Spacer(1, 0.2*inch))

    # ── Fairness Metrics Table ──
    story.append(Paragraph("Fairness Metrics by Demographic", h2_style))
    fair_data = [["Column", "Dem. Parity", "Eq. Opp.", "FPR Diff", "Disp. Impact", "Score"]]
    for col, vals in fm.items():
        if isinstance(vals, dict):
            fair_data.append([
                col,
                f"{vals.get('demographic_parity_diff', 0):.3f}",
                f"{vals.get('equal_opportunity_diff', 0):.3f}",
                f"{vals.get('false_positive_rate_diff', 0):.3f}",
                f"{vals.get('disparate_impact_ratio', 0):.3f}",
                f"{vals.get('fairness_score', 0):.1f}"
            ])
    if len(fair_data) > 1:
        ft = Table(fair_data, colWidths=[3.5*cm, 3*cm, 3*cm, 3*cm, 3*cm, 2.5*cm])
        ft.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0c4e54")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d8d4cd")),
            ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ]))
        story.append(ft)

    # ── Recommendations ──
    story.append(Paragraph("Recommendations", h2_style))
    for rec in report.get("recommendations", []):
        sev = rec.get("severity", "low")
        sev_color = DANGER if sev == "high" else ACCENT if sev == "medium" else PRIMARY
        story.append(Paragraph(
            f'<b><font color="#{sev_color.hexval()[2:]}">[{sev.upper()}]</font></b> {rec.get("message", "")}',
            body_style
        ))
        for action in rec.get("actions", []):
            story.append(Paragraph(f"• {action}", bullet_style))
        story.append(Spacer(1, 0.1*inch))

    # ── Footer ──
    story.append(Spacer(1, 0.3*inch))
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#d8d4cd"), spaceAfter=8))
    story.append(Paragraph(
        "Generated by Bias Detection Framework · Confidential Report",
        ParagraphStyle("Footer", parent=styles["Normal"], fontSize=7,
                       textColor=colors.HexColor("#72706b"), alignment=TA_CENTER)
    ))

    doc.build(story)
    buf.seek(0)
    return buf

@app.route("/api/reports/<report_id>/download-pdf")
@login_required_page
def download_report_pdf(report_id):
    try:
        report = reports_collection.find_one({
            "_id": ObjectId(report_id),
            "user_id": session["user_id"]
        })
        if not report:
            return jsonify({"error": "Report not found"}), 404

        pdf_buf = build_pdf_report(report)
        filename = f"bias_report_{report_id[:8]}.pdf"
        return send_file(pdf_buf, mimetype="application/pdf", as_attachment=True, download_name=filename)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/current/download-pdf")
@login_required_page
def download_current_pdf():
    try:
        if current_data["analysis_results"] is None:
            return jsonify({"error": "No analysis available"}), 400

        report = {
            "created_at": get_ist_now().astimezone(timezone.utc) if ZoneInfo else datetime.now(timezone.utc),
            "model_type": current_data["model_type"],
            "target_column": current_data["target_column"],
            "demographic_columns": current_data["demographic_columns"],
            "train_metrics": current_data["train_metrics"],
            "test_metrics": current_data["test_metrics"],
            "fairness_metrics": current_data["analysis_results"]["fairness_metrics"],
            "bias_analysis": current_data["analysis_results"]["bias_analysis"],
            "recommendations": current_data["analysis_results"]["recommendations"]
        }

        pdf_buf = build_pdf_report(report)
        filename = f"bias_report_live_{get_ist_now().strftime('%Y%m%d_%H%M%S')}.pdf"
        return send_file(pdf_buf, mimetype="application/pdf", as_attachment=True, download_name=filename)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/reset", methods=["POST"])
@api_login_required
def reset_api():
    reset_runtime_state()
    return jsonify({"success": True, "redirect": url_for("step1_page")})


if __name__ == "__main__":
    app.run(debug=True, port=5000)