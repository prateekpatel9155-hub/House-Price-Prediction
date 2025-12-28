import streamlit as st
import pickle
from sklearn.preprocessing import StandardScaler
import pandas as pd
import time
from sklearn.datasets import fetch_california_housing
st.title('🏠House Price prediction using ML')

st.image('https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcRvQdqIasHkDTf5733FK14z5mPQ18VPhg_R_Q&s')

df = pd.read_csv('house_data.csv')
x = df.iloc[:,:-3]
y = df.iloc[:,-1]

final_x = x 
scaler = StandardScaler()
scaled_x = scaler.fit_transform(final_x)


st.sidebar.title('Select House Features : ')
st.sidebar.image('https://i.pinimg.com/originals/93/c7/44/93c744bcde1780c94bb1d3f03991f8a7.gif')
all_value =[]
for i in final_x:
  result = st.sidebar.slider(f'Select {i} value')
  all_value.append(result)

st.write(all_value)
  
