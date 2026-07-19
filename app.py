from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model
model = pickle.load(open("model.pkl", "rb"))

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():

    attendance = float(request.form['attendance'])
    assignment = float(request.form['assignment'])
    quiz = float(request.form['quiz'])
    midexam = float(request.form['midexam'])

    import pandas as pd

    data = pd.DataFrame({
        'Attendance': [attendance],
        'Assignment': [assignment],
        'Quiz': [quiz],
        'MidExam': [midexam]
    })

    prediction = model.predict(data)

    result = prediction[0]

    return render_template("index.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)