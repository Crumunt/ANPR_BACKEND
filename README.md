<H1 align="center">Automatic Number Plate Detection and Recognition using YOLOv8</H1>


## Steps to run Code

- Clone the repository
```
git clone https://github.com/MuhammadMoinFaisal/Automatic_Number_Plate_Detection_Recognition_YOLOv8.git
```
- Goto the cloned folder.
```
cd Automatic_Number_Plate_Detection_Recognition_YOLOv8
```

- Create and activate a virtual environment
```
python -m venv .venv
```

**Windows:**
```
.venv\Scripts\activate
```

**Linux/macOS:**
```
source .venv/bin/activate
```

- Install the dependencies
```
pip install -r requirements.txt
```

- Downloading Weights from Google Drive
```
gdown "https://drive.google.com/uc?id=1dIyJooVaowaNUj0R1Q-HUnu-utiGsEj8&confirm=t"
```

- Downloading a Sample Video from Google Drive
```
gdown "https://drive.google.com/uc?id=1P-oVR0J35Dw40lzw47sE19oADSW-tyb1&confirm=t"
```

- Run the code with the command below (For Licence Plate Detection and Recognition)

**Using a video file:**
```
py run_prediction.py --model best.pt --source demo.mp4
```

**Using a webcam (source 0, 1, etc.):**
```
py run_prediction.py --model best.pt --source 1
```

**Using an image:**
```
py run_prediction.py --model best.pt --source image.jpg
```

### RESULTS

#### Licence Plate  Detection and Recognition  
![](./ultralytics/figure1.png)

#### Licence Plate  Detection and Recognition

![](./ultralytics/figure3.png)

### Watch the Complete Step by Step Explanation

- Video Tutorial Link  [`YouTube Link`](https://www.youtube.com/watch?v=lkAJBSmIL50&t=5s)


[![Watch the Complete Tutorial for the Step by Step Explanation](https://img.youtube.com/vi/lkAJBSmIL50/0.jpg)]([https://www.youtube.com/watch?v=StTqXEQ2l-Y](https://www.youtube.com/watch?v=lkAJBSmIL50))

