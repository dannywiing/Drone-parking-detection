import requests

url = "http://127.0.0.1:5000/predict"

with open("src/server/test1.jpg", "rb") as img:
    response = requests.post(
        url,
        files={"image": img}
    )


print(response.json())
