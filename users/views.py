import os
from django.shortcuts import render
import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from hotel_booking_managment import settings
from .models import UserRegistrationModel
from django.contrib import messages
import joblib
# Machine Learning Training Function
def training(request):
    try:
        # Load dataset
        dataset_path = os.path.join(settings.MEDIA_ROOT, 'filtered_hotel_bookings.csv')
        df = pd.read_csv(dataset_path)

        # Separate features (X) and target (y)
        x = df[['is_canceled', 'lead_time', 'country', 'distribution_channel', 
                'assigned_room_type', 'booking_changes', 'deposit_type', 
                'required_car_parking_spaces', 'total_of_special_requests']]
        y = df['reservation_status']

        # Handle missing values
        x = x.fillna(x.mean())

        label_encoders = {}
        for column in ['country', 'distribution_channel', 'assigned_room_type', 'deposit_type']:
            le = LabelEncoder()
            x[column] = le.fit_transform(x[column])
            label_encoders[column] = le  # Save the encoder

        # Save the label encoders to a file
        label_encoder_path = os.path.join(settings.MEDIA_ROOT, 'label_encoder.pkl')
        joblib.dump(label_encoders, label_encoder_path)
                
        # Split the data
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
        
        # Train RandomForest
        rf = RandomForestClassifier()
        rf.fit(x_train, y_train)
        
        # Predictions and accuracy
        y_pred = rf.predict(x_test)
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred)
        model_path = os.path.join(settings.MEDIA_ROOT, 'random_forest_model.pkl')
        joblib.dump(rf, model_path)
        print(report)


     

        # Prepare context
        context = {
            'train_acc': accuracy,
            'test_acc': accuracy,
            'report': report
        }

    except FileNotFoundError:
        context = {'error_message': 'Data file not found. Please upload the required CSV file.'}
    except Exception as e:
        context = {'error_message': f'An unexpected error occurred: {e}'}
    
    return render(request, 'users/accuracy.html', context)

# View Dataset Function
def ViewDataset(request):
    dataset = os.path.join(settings.MEDIA_ROOT, 'filtered_hotel_bookings.csv')
    try:
        df = pd.read_csv(dataset, nrows=100)
        df_html = df.to_html(index=None)
    except FileNotFoundError:na
        return render(request, 'users/viewData.html', {'error': 'File not found'})
    
    return render(request, 'users/viewData.html', {'data': df_html})

# User Registration Function with Email Uniqueness Check
def UserRegisterActions(request):
    if request.method == 'POST':
        email = request.POST.get('email')
        
        # Check for duplicate email
        if UserRegistrationModel.objects.filter(email=email).exists():
            messages.error(request, "Email already registered. Use a different email.")
            return render(request, 'UserRegistrations.html')
        
        user = UserRegistrationModel(
            name=request.POST.get('name', ''),
            loginid=request.POST.get('loginid', ''),
            password=request.POST.get('password', ''),
            mobile=request.POST.get('mobile', ''),
            email=email,
            locality=request.POST.get('locality', ''),
            address=request.POST.get('address', ''),
            city=request.POST.get('city', ''),
            state=request.POST.get('state', ''),
            status='waiting'
        )
        user.save()
        messages.success(request, "Registration successful!")
    return render(request, 'UserRegistrations.html')

# User Login Function
def UserLoginCheck(request):
    if request.method == "POST":
        loginid = request.POST.get('loginid')
        pswd = request.POST.get('pswd')
        print("Login ID =", loginid, 'Password =', pswd)
        
        try:
            user = UserRegistrationModel.objects.get(loginid=loginid, password=pswd)
            if user.status == "activated":
                request.session['id'] = user.id
                request.session['loggeduser'] = user.name
                request.session['loginid'] = loginid
                request.session['email'] = user.email
                return render(request, 'users/UserHomePage.html')
            else:
                messages.error(request, 'Your account is not activated')
                return render(request, 'UserLogin.html')
        except UserRegistrationModel.DoesNotExist:
            messages.error(request, 'Invalid login credentials')
    return render(request, 'UserLogin.html')

# User Home and Index Views
def UserHome(request):
    return render(request, 'users/UserHomePage.html')

def index(request):
    return render(request, "index.html")


import os
import pandas as pd
import joblib  # Used for loading the trained model
from django.shortcuts import render
from django.conf import settings
from sklearn.preprocessing import LabelEncoder

# # Load the label encoder for categorical features
label_encoder_path = os.path.join(settings.MEDIA_ROOT, 'label_encoder.pkl')
label_encoders = joblib.load(label_encoder_path)

def predict(request):
    if request.method == 'POST':
        try:
            # Get user input from the form
            is_canceled = int(request.POST.get('is_canceled', 0))
            lead_time = int(request.POST.get('lead_time', 0))
            country = request.POST.get('country', '')
            distribution_channel = request.POST.get('distribution_channel', '')
            assigned_room_type = request.POST.get('assigned_room_type', '')
            booking_changes = int(request.POST.get('booking_changes', 0))
            deposit_type = request.POST.get('deposit_type', '')
            required_car_parking_spaces = int(request.POST.get('required_car_parking_spaces', 0))
            total_of_special_requests = int(request.POST.get('total_of_special_requests', 0))

            print("Input Data:", request.POST)

            # Create a DataFrame for the input
            input_data = pd.DataFrame({
                'is_canceled': [is_canceled],
                'lead_time': [lead_time],
                'country': [country],
                'distribution_channel': [distribution_channel],
                'assigned_room_type': [assigned_room_type],
                'booking_changes': [booking_changes],
                'deposit_type': [deposit_type],
                'required_car_parking_spaces': [required_car_parking_spaces],
                'total_of_special_requests': [total_of_special_requests]
            })

            # Encode categorical variables
            for column, le in label_encoders.items():
                if column in input_data:
                    input_data[column] = le.fit_transform(input_data[column])

            # Load the trained model
            model_path = os.path.join(settings.MEDIA_ROOT, 'random_forest_model.pkl')
            rf_model = joblib.load(model_path)

            # Make prediction
            prediction = rf_model.predict(input_data)

            print("Prediction:", prediction[0])

            # Prepare the response context
            context = {
                'prediction': prediction[0],  # Assuming binary classification
            }

        except Exception as e:
            context = {'error_message': f'An error occurred: {e}'}

        return render(request, 'users/prediction.html', context)

    return render(request, 'users/prediction.html')
