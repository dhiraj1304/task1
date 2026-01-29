import joblib

# Load saved model and vectorizer
model = joblib.load("model/genre_model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

# Take input
text = input("Enter movie plot: ")

# Transform text
vec = vectorizer.transform([text])

# Predict
prediction = model.predict(vec)

print("🎬 Predicted Genre:", prediction[0])
