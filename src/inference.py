from ultralytics import YOLO

MODEL_PATH = 'runs/detect/Roundabout_Project/Medium_Yolo11_no_aug/weights/best.pt'

TEST_DATA_PATH = 'data_path' 
model = YOLO(MODEL_PATH)

results = model.predict(
    source=TEST_DATA_PATH,
    conf=0.25,        
    save=True,       
    save_txt=True,   
    project='runs/results/inference',
    name='Test_results',
    exist_ok=True
)
