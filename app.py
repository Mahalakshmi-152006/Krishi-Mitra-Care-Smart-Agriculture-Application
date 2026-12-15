from flask import (
    Flask, render_template, request,
    redirect, url_for, session, flash, jsonify
)
import sqlite3
import json
from pathlib import Path
from functools import wraps
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import tensorflow as tf
import numpy as np
import os

app = Flask(__name__)

# Use an environment variable for the secret key on Render
app.secret_key = os.environ.get(
    "SECRET_KEY",
    "krishi_mitra_care_change_this_secret"
)

BASE_DIR = Path(__file__).resolve().parent
DATABASE = BASE_DIR / "farmers.db"

MODEL_PATH = BASE_DIR / "ginger_disease_model.keras"
CLASS_PATH = BASE_DIR / "ginger_classes.json"

UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}


# ---------------- LOAD GINGER MODEL ----------------

ginger_model = None
ginger_classes = None


def load_ginger_model():
    global ginger_model, ginger_classes

    if ginger_model is None:
        if not MODEL_PATH.exists() or not CLASS_PATH.exists():
            raise FileNotFoundError(
                "Ginger model or class names file is missing."
            )

        ginger_model = tf.keras.models.load_model(MODEL_PATH)

        with open(CLASS_PATH, "r") as file:
            ginger_classes = json.load(file)

    return ginger_model, ginger_classes


# ---------------- DATABASE ----------------

def get_db():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS farmers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()
init_db()

# IMPORTANT:
# Create the database table when the application starts.
# This also runs when Render starts the app using Gunicorn.
init_db()


# ---------------- LOGIN PROTECTION ----------------

def login_required(function):
    @wraps(function)
    def wrapper(*args, **kwargs):
        if "farmer_id" not in session:
            flash("Please login to access Krishi Mitra Care.")
            return redirect(url_for("login"))

        return function(*args, **kwargs)

    return wrapper


# ---------------- AGRICULTURE CHATBOT ----------------

def agriculture_chatbot(question):
    question = question.lower().strip()

    if any(word in question for word in ["hello", "hi", "hey"]):
        return "Welcome to Krishi Mitra Care! How can I help you with farming today?"

    elif any(word in question for word in ["crop", "crops", "grow"]):
        return "Choose crops according to soil type, rainfall, climate and season."

    elif any(word in question for word in ["soil", "fertility"]):
        return "Maintain soil fertility using compost, organic manure and crop rotation."

    elif any(word in question for word in ["fertilizer", "manure"]):
        return "Use fertilizers according to soil test results."

    elif any(word in question for word in ["water", "irrigation"]):
        return "Avoid overwatering and provide water according to crop requirements."

    elif any(word in question for word in ["pest", "insect"]):
        return "Monitor crops regularly and use suitable integrated pest management methods."

    elif any(word in question for word in ["disease", "leaf"]):
        return "Check affected leaves and consult an agricultural expert for accurate diagnosis."

    elif any(word in question for word in ["weather", "rain"]):
        return "Check your local weather forecast before irrigation or harvesting."

    elif any(word in question for word in ["organic", "sustainable"]):
        return "Practice crop rotation, composting and water conservation."

    else:
        return "I can help you with crops, soil, fertilizers, irrigation, pests and plant diseases."


# ---------------- HOME / DASHBOARD ----------------

@app.route("/")
@login_required
def home():
    return render_template(
        "index.html",
        farmer_name=session.get("farmer_name")
    )


# ---------------- CHATBOT PAGE ----------------

@app.route("/chatbot", methods=["GET", "POST"])
@login_required
def chatbot():
    question = ""
    response = ""

    if request.method == "POST":
        question = request.form.get("question", "").strip()

        if question:
            response = agriculture_chatbot(question)

    return render_template(
        "chatbot.html",
        question=question,
        response=response
    )


# ---------------- GINGER DISEASE DETECTION ----------------

@app.route("/ginger-detection", methods=["GET", "POST"])
@login_required
def ginger_detection():

    prediction = None
    confidence = None
    image_file = None
    error = None

    if request.method == "POST":

        if "image" not in request.files:
            error = "Please select a ginger leaf image."

        else:
            file = request.files["image"]

            if file.filename == "":
                error = "Please select an image."

            else:
                extension = file.filename.rsplit(".", 1)[-1].lower()

                if extension not in ALLOWED_EXTENSIONS:
                    error = "Please upload JPG, JPEG or PNG images."

                else:
                    try:
                        model, class_names = load_ginger_model()

                        filename = secure_filename(file.filename)
                        image_path = UPLOAD_FOLDER / filename

                        file.save(image_path)

                        image = tf.keras.utils.load_img(
                            image_path,
                            target_size=(224, 224)
                        )

                        image_array = tf.keras.utils.img_to_array(image)
                        image_array = np.expand_dims(image_array, axis=0)

                        result = model.predict(image_array, verbose=0)

                        predicted_index = int(np.argmax(result[0]))

                        prediction = class_names[predicted_index]

                        confidence = round(
                            float(result[0][predicted_index]) * 100, 2
                        )

                        image_file = "uploads/" + filename

                    except Exception as e:
                        error = "Unable to process the image: " + str(e)

    return render_template(
        "ginger_detection.html",
        prediction=prediction,
        confidence=confidence,
        image_file=image_file,
        error=error
    )


# ---------------- REGISTER ----------------

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not name or not email or not password:
            flash("Please fill in all required fields.")
            return redirect(url_for("register"))

        if len(password) < 8:
            flash("Password must contain at least 8 characters.")
            return redirect(url_for("register"))

        if password != confirm_password:
            flash("Passwords do not match.")
            return redirect(url_for("register"))

        hashed_password = generate_password_hash(password)
        conn = get_db()

        try:
            conn.execute("""
                INSERT INTO farmers (name, email, password)
                VALUES (?, ?, ?)
            """, (name, email, hashed_password))

            conn.commit()
            flash("Registration successful! Please login.")
            return redirect(url_for("login"))

        except sqlite3.IntegrityError:
            flash("This email is already registered.")
            return redirect(url_for("register"))

        finally:
            conn.close()

    return render_template("register.html")


# ---------------- LOGIN ----------------

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        conn = get_db()

        try:
            farmer = conn.execute("""
                SELECT * FROM farmers WHERE email = ?
            """, (email,)).fetchone()
        finally:
            conn.close()

        if farmer and check_password_hash(farmer["password"], password):

            session.clear()
            session["farmer_id"] = farmer["id"]
            session["farmer_name"] = farmer["name"]

            flash("Welcome to Krishi Mitra Care!")
            return redirect(url_for("home"))

        flash("Invalid email or password.")
        return redirect(url_for("login"))

    return render_template("login.html")


# ---------------- LOGOUT ----------------

@app.route("/logout")
@login_required
def logout():
    session.clear()
    flash("You have successfully logged out.")
    return redirect(url_for("login"))


# ---------------- CHATBOT API ----------------

@app.route("/chat", methods=["POST"])
@login_required
def chat():

    data = request.get_json(silent=True) or {}
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    answer = agriculture_chatbot(question)

    return jsonify({"answer": answer})


# ---------------- RUN APPLICATION ----------------

if __name__ == "__main__":
    app.run(debug=True, port=5000)