\# 🛡️ StudentShield



StudentShield is an AI-powered message safety analyzer designed to identify potentially suspicious messages such as spam and smishing.



\## Features



\- Machine learning based message classification

\- Spam and smishing detection

\- Rule-based risk analysis

\- Low, Medium, and High risk assessment

\- Warning sign detection

\- Safety recommendations

\- URL, email, and phone number detection

\- Simple Streamlit web interface



\## How It Works



StudentShield combines two analysis layers:



1\. \*\*Machine Learning Model\*\*

&#x20;  - Classifies a message as legitimate-like, spam, or smishing.

&#x20;  - Uses the trained StudentShield V4 model.



2\. \*\*Rule-Based Risk Analyzer\*\*

&#x20;  - Detects additional warning signs such as:

&#x20;    - OTP requests

&#x20;    - Payment requests

&#x20;    - Bank/account threats

&#x20;    - Urgent language

&#x20;    - Suspicious links

&#x20;    - Personal information requests

&#x20;    - Internship and scholarship-related risks



The final risk level combines the results of these two layers.



\## Project Structure



```text

StudentShield/

│

├── app.py

├── risk\_analyzer.py

├── studentshield\_model\_v4.joblib

├── requirements.txt

├── README.md

├── .gitignore

│

└── data/

&#x20;   ├── Dataset\_5971.csv

&#x20;   └── SMSSpamCollection

