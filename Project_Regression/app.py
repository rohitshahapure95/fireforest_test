import pickle
from flask import Flask,request,jsonify,render_template
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

ridge_model = pickle.load(open('Project_Regression/ridge.pkl','rb'))
scaler = pickle.load(open('Project_Regression/scaler.pkl','rb'))

app = Flask(__name__)
@app.route('/')
def Welcome():
    return 'Welcome Everyone'

@app.route('/predictData', methods=['GET','POST'])
def predicting_data():
    if request.method == "POST":
        Temperature = float(request.form.get('Temperature'))
        RH = float(request.form.get('RH'))
        Ws = float(request.form.get('Ws'))
        Rain = float(request.form.get('Rain'))
        FFMC = float(request.form.get('FFMC'))
        DMC = float(request.form.get('DMC'))
        ISI = float(request.form.get('ISI'))
        Region = float(request.form.get('Region'))
        Classes = float(request.form.get('Classes'))
        scaled_data = scaler.transform([[Temperature,RH,Ws,Rain,FFMC,DMC,ISI,Classes,Region]])
        result = ridge_model.predict(scaled_data)
        return render_template('index.html',results=result[0])
    else:
        return render_template('index.html')

if __name__=="__main__":
    app.run()

