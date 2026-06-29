from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

# Load Model and Encoders
model = pickle.load(open('model.pkl', 'rb'))
batting_encoder = pickle.load(open('batting_encoder.pkl', 'rb'))
bowling_encoder = pickle.load(open('bowling_encoder.pkl', 'rb'))

teams = [
    'MI',
    'CSK',
    'RCB',
    'KKR',
    'SRH',
    'RR',
    'GT',
    'LSG'
]


@app.route('/')
def home():
    return render_template('index.html', teams=teams)


@app.route('/predict', methods=['POST'])
def predict():

    try:
        batting_team = request.form['batting_team']
        bowling_team = request.form['bowling_team']

        target_runs = int(request.form['target_runs'])
        current_runs = int(request.form['current_runs'])
        wickets_left = int(request.form['wickets_left'])
        overs_completed = float(request.form['overs_completed'])

        batting_encoded = batting_encoder.transform([batting_team])[0]
        bowling_encoded = bowling_encoder.transform([bowling_team])[0]

        input_df = pd.DataFrame([[
            batting_encoded,
            bowling_encoded,
            target_runs,
            current_runs,
            wickets_left,
            overs_completed
        ]], columns=[
            'batting_team',
            'bowling_team',
            'target_runs',
            'current_runs',
            'wickets_left',
            'overs_completed'
        ])

        prediction = model.predict_proba(input_df)

        win = round(prediction[0][1] * 100)
        lose = round(prediction[0][0] * 100)

        return render_template(
            'index.html',
            teams=teams,
            win=win,
            lose=lose,
            batting_team=batting_team
        )

    except Exception as e:
        return f"Error: {e}"


if __name__ == '__main__':
    app.run(debug=True)