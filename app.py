from flask import Flask, request, render_template
import joblib

app = Flask(__name__)
model = joblib.load("spam_filter_model.pkl")   # make sure this file exists

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = ""
    if request.method == "POST":
        message = request.form["email_text"]
        result = model.predict([message])[0]
        prediction = "SPAM" if result == 1 else "NOT SPAM"
    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
