import requests

url = "http://localhost:5000/api/v1/detect/video"
files = {'file': open('demo.mp4', 'rb')}
data = {
    'format': 'json',
    'skip_frames': '5'
}

response = requests.post(url, files=files, data=data)
print(response.json())