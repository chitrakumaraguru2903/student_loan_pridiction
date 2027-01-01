
from flask import Flask, render_template, request
import sqlite3
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained ML model
model = joblib.load("loan_model.pkl")


def get_db_connection():
    conn = sqlite3.connect("database.db")
    conn.row_factory = sqlite3.Row
    return conn


def create_database():
    conn = get_db_connection()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS applications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_name TEXT,
            course TEXT,
            college TEXT,
            loan_amount REAL,
            prediction TEXT,
            application_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    new_columns = {
        "dob": "TEXT",
        "gender": "TEXT",
        "email": "TEXT",
        "mobile": "TEXT",
        "address": "TEXT",
        "course_type": "TEXT",
        "admission_status": "TEXT",
        "admission_year": "INTEGER",
        "duration": "INTEGER",
        "academic_percentage": "REAL",
        "yearly_fees": "REAL",
        "hostel_fees": "REAL",
        "exam_fees": "REAL",
        "other_fees": "REAL",
        "total_fees": "REAL",
        "parent_name": "TEXT",
        "occupation": "TEXT",
        "family_income": "REAL",
        "existing_loan": "TEXT"
    }

    existing = {
        row["name"]
        for row in conn.execute(
            "PRAGMA table_info(applications)"
        ).fetchall()
    }

    for column, data_type in new_columns.items():
        if column not in existing:
            conn.execute(
                f"ALTER TABLE applications ADD COLUMN {column} {data_type}"
            )

    conn.commit()
    conn.close()


@app.route("/")
def dashboard():
    conn = get_db_connection()

    total = conn.execute(
        "SELECT COUNT(*) FROM applications"
    ).fetchone()[0]

    conn.close()

    return render_template("dashboard.html", total=total)


@app.route("/apply", methods=["GET", "POST"])
def apply():

    if request.method == "POST":

        try:
            data = request.form

            student_name = data["student_name"].strip()
            course = data["course"].strip()
            college = data["college"].strip()

            yearly = float(data["yearly_fees"])
            hostel = float(data["hostel_fees"])
            exam = float(data["exam_fees"])
            other = float(data["other_fees"])

            duration = int(data["duration"])
            loan_amount = float(data["loan_amount"])
            family_income = float(data["family_income"])
            academic = float(data["academic_percentage"])

            existing_loan = data["existing_loan"]

            if min(yearly, hostel, exam, other,
                   loan_amount, family_income) < 0:
                raise ValueError("Amounts cannot be negative")

            if duration < 1 or not 0 <= academic <= 100:
                raise ValueError("Invalid academic details")

            if loan_amount <= 0:
                raise ValueError("Enter a valid loan amount")

            if existing_loan not in ["Yes", "No"]:
                raise ValueError("Invalid existing loan value")

            total_fees = (
                yearly + hostel + exam + other
            ) * duration

            # Convert existing loan into numerical value
            existing_loan_value = (
                1 if existing_loan == "Yes" else 0
            )

            # Prepare ML input
            input_data = pd.DataFrame([{
                "family_income": family_income,
                "academic_percentage": academic,
                "total_fees": total_fees,
                "loan_amount": loan_amount,
                "existing_loan": existing_loan_value
            }])

            # Generate ML prediction
            prediction = model.predict(input_data)[0]

            prediction = str(prediction)

            conn = get_db_connection()

            conn.execute("""
                INSERT INTO applications (
                    student_name, course, college, loan_amount,
                    prediction, dob, gender, email, mobile, address,
                    course_type, admission_status, admission_year,
                    duration, academic_percentage, yearly_fees,
                    hostel_fees, exam_fees, other_fees, total_fees,
                    parent_name, occupation, family_income, existing_loan
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                student_name,
                course,
                college,
                loan_amount,
                prediction,
                data["dob"],
                data["gender"],
                data["email"],
                data["mobile"],
                data["address"],
                data["course_type"],
                data["admission_status"],
                int(data["admission_year"]),
                duration,
                academic,
                yearly,
                hostel,
                exam,
                other,
                total_fees,
                data["parent_name"],
                data["occupation"],
                family_income,
                existing_loan
            ))

            conn.commit()
            conn.close()

            return render_template(
                "result.html",
                student_name=student_name,
                course=course,
                college=college,
                loan_amount=loan_amount,
                family_income=family_income,
                academic_percentage=academic,
                total_fees=total_fees,
                prediction=prediction
            )

        except (ValueError, KeyError) as error:
            return f"Invalid application details: {error}", 400

    return render_template("apply.html")


@app.route("/history")
def history():

    conn = get_db_connection()

    records = conn.execute(
        "SELECT * FROM applications ORDER BY id DESC"
    ).fetchall()

    conn.close()

    return render_template(
        "history.html",
        records=records
    )


@app.route("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    create_database()
    app.run(debug=True)
