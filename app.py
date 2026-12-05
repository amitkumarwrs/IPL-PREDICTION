import streamlit as st
import pickle
import pandas as pd

st.set_page_config(page_title="IPL Predictor", page_icon="🏏")

pipe = pickle.load(open('pipe.pkl', 'rb'))

teams = ['Sunrisers Hyderabad', 'Mumbai Indians', 'Royal Challengers Bangalore',
         'Kolkata Knight Riders', 'Delhi Capitals', 'Kings XI Punjab',
         'Chennai Super Kings', 'Rajasthan Royals']

cities = ['Hyderabad', 'Bangalore', 'Mumbai', 'Indore', 'Kolkata', 'Delhi',
          'Chandigarh', 'Jaipur', 'Chennai', 'Cape Town', 'Port Elizabeth',
          'Durban', 'Centurion', 'East London', 'Johannesburg', 'Kimberley',
          'Bloemfontein', 'Ahmedabad', 'Cuttack', 'Nagpur', 'Dharamsala',
          'Visakhapatnam', 'Pune', 'Raipur', 'Ranchi', 'Abu Dhabi', 'Sharjah',
          'Mohali', 'Bengaluru']

st.title('🏏 IPL Win Predictor')
st.write('Predict IPL outcomes using Machine Learning')

batting_team = st.selectbox('Batting Team', sorted(teams))
bowling_team = st.selectbox('Bowling Team', sorted(teams))
city = st.selectbox('City', sorted(cities))
target = st.number_input('Target', min_value=1)
score = st.number_input('Current Score', min_value=0)
overs = st.number_input('Overs Completed', min_value=0.0, max_value=20.0)
wickets = st.number_input('Wickets Out', min_value=0, max_value=10)

if st.button('Predict Probability'):
    runs_left = target - score
    balls_left = 120 - int(overs * 6)
    wickets_left = 10 - wickets
    crr = score / overs if overs > 0 else 0
    rrr = (runs_left * 6) / balls_left if balls_left > 0 else 0

    input_df = pd.DataFrame({
        'batting_team': [batting_team],
        'bowling_team': [bowling_team],
        'city': [city],
        'runs_left': [runs_left],
        'balls_left': [balls_left],
        'wickets': [wickets_left],
        'total_runs_x': [target],
        'crr': [crr],
        'rrr': [rrr]
    })

    result = pipe.predict_proba(input_df)
    st.success(f"{batting_team} jeetne ka chance: {round(result[0][1] * 100)}%")
    st.info(f"{bowling_team} jeetne ka chance: {round(result[0][0] * 100)}%")