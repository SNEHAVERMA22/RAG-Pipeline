# test.py

import requests

url = "http://127.0.0.1:5000/query"
data = {"question": "What is this document about?"}

response = requests.post(url, json=data)
print("Status Code:", response.status_code)
print("Response:", response.json())

