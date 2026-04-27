import joblib
import sys
import ast

model = joblib.load("artifacts/model.pkl")

input_data = ast.literal_eval(sys.argv[2])
prediction = model.predict([input_data])

print("prediction:", prediction)