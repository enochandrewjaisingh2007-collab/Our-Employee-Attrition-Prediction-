
import streamlit as st
import pandas as pd
import pickle
with open("attrition_model.pkl", "rb") as file:
    saved_data = pickle.load(file)
model = saved_data["model"]
model_columns = saved_data["columns"]
st.set_page_config(
    page_title="Employee Attrition Prediction",
    page_icon="👨‍💼",
    layout="wide"
)
st.title("Our Employee Attrition Prediction")
st.write("Enter employee information to predict whether the employee is likely to stay or leave.")
st.header("Employee Information")
with st.form("employee_form"):
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Personal Details")
        age = st.number_input("Age", 18, 60, 30)
        gender = st.selectbox("Gender", ["Male", "Female"])
        marital = st.selectbox(
            "Marital Status", ["Single", "Married", "Divorced"]
        )
        education = st.selectbox("Education", [1, 2, 3, 4, 5])
        education_field = st.selectbox(
            "Education Field",
            ["Life Sciences", "Medical", "Marketing",
             "Technical Degree", "Other", "Human Resources"]
        )
        distance = st.number_input("Distance From Home", 1, 29, 5)
    with col2:
        st.subheader("Job Details")
        department = st.selectbox(
            "Department",
            ["Sales", "Research & Development", "Human Resources"]
        )
        job_role = st.selectbox(
            "Job Role",
            ["Sales Executive", "Research Scientist",
             "Laboratory Technician", "Manufacturing Director",
             "Healthcare Representative", "Manager",
             "Sales Representative", "Research Director",
             "Human Resources"]
        )
        business_travel = st.selectbox(
            "Business Travel",
            ["Travel_Rarely", "Travel_Frequently", "Non-Travel"]
        )
        job_level = st.selectbox("Job Level", [1, 2, 3, 4, 5])
        overtime = st.selectbox("OverTime", ["Yes", "No"])
        daily_rate = st.number_input("Daily Rate", 100, 1500, 800)
    st.subheader("Work and Salary Details")
    col3, col4 = st.columns(2)
    with col3:
        monthly_income = st.number_input(
            "Monthly Income", 1000, 20000, 5000
        )
        monthly_rate = st.number_input(
            "Monthly Rate", 2000, 27000, 14000
        )
        hourly_rate = st.number_input("Hourly Rate", 30, 100, 65)
        salary_hike = st.number_input(
            "Percent Salary Hike", 11, 25, 15
        )
        stock_option = st.selectbox("Stock Option Level", [0, 1, 2, 3])
        companies = st.number_input(
            "Number of Companies Worked", 0, 9, 2
        )
    with col4:
        total_years = st.number_input(
            "Total Working Years", 0, 40, 5
        )
        years_company = st.number_input(
            "Years at Company", 0, 40, 3
        )
        current_role = st.number_input(
            "Years in Current Role", 0, 18, 2
        )
        promotion = st.number_input(
            "Years Since Last Promotion", 0, 15, 1
        )
        manager = st.number_input(
            "Years With Current Manager", 0, 17, 2
        )
        training = st.number_input(
            "Training Times Last Year", 0, 6, 3
        )
    st.subheader("Satisfaction and Performance")
    col5, col6 = st.columns(2)
    with col5:
        environment = st.selectbox(
            "Environment Satisfaction", [1, 2, 3, 4]
        )
        involvement = st.selectbox("Job Involvement", [1, 2, 3, 4])
        satisfaction = st.selectbox("Job Satisfaction", [1, 2, 3, 4])
        relationship = st.selectbox(
            "Relationship Satisfaction", [1, 2, 3, 4]
        )
    with col6:
        performance = st.selectbox("Performance Rating", [3, 4])
        work_life = st.selectbox("Work Life Balance", [1, 2, 3, 4])
    submitted = st.form_submit_button("Predict Attrition")
if submitted:
    employee = pd.DataFrame([{
        "Age": age,
        "BusinessTravel": business_travel,
        "DailyRate": daily_rate,
        "Department": department,
        "DistanceFromHome": distance,
        "Education": education,
        "EducationField": education_field,
        "EnvironmentSatisfaction": environment,
        "Gender": gender,
        "HourlyRate": hourly_rate,
        "JobInvolvement": involvement,
        "JobLevel": job_level,
        "JobRole": job_role,
        "JobSatisfaction": satisfaction,
        "MaritalStatus": marital,
        "MonthlyIncome": monthly_income,
        "MonthlyRate": monthly_rate,
        "NumCompaniesWorked": companies,
        "OverTime": overtime,
        "PercentSalaryHike": salary_hike,
        "PerformanceRating": performance,
        "RelationshipSatisfaction": relationship,
        "StockOptionLevel": stock_option,
        "TotalWorkingYears": total_years,
        "TrainingTimesLastYear": training,
        "WorkLifeBalance": work_life,
        "YearsAtCompany": years_company,
        "YearsInCurrentRole": current_role,
        "YearsSinceLastPromotion": promotion,
        "YearsWithCurrManager": manager
    }])
    employee = pd.get_dummies(employee)
    employee = employee.reindex(
        columns=model_columns,
        fill_value=0
    )
    prediction = model.predict(employee)[0]
    st.header("Prediction Result")
    if prediction == 1:
        st.error("Employee is likely to LEAVE.")
    else:
        st.success("Employee is likely to STAY.")

    probabilities = model.predict_proba(employee)[0]
    st.write(
        "Probability of staying:",
        f"{probabilities[0] * 100:.2f}%"
    )
    st.write(
        "Probability of leaving:",
        f"{probabilities[1] * 100:.2f}%"
    )
with open("attrition_model.pkl", "rb") as file:
    saved_data = pickle.load(file)
model = saved_data["model"]
model_columns = saved_data["columns"]