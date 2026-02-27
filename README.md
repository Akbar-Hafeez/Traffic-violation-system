# Traffic Violation Detection (YOLOv8)

Detects vehicles in traffic footage, estimates speed, and logs violations for over-speeding and lane changes. Outputs an annotated video and a CSV report.

## Features
- Vehicle detection + tracking with YOLOv8 + ByteTrack
- Speed estimation (km/h) from pixel displacement
- Lane change detection based on predefined lane boundaries
- Violation logging to `violations.csv`
- Annotated video output

## Project Structure
- `main.py` - main detection and logging pipeline
- `data/traffic.mp4` - input video (required)
- `yolov8n.pt` - model weights (required)
- `violations.csv` - generated report
- `output_traffic.mp4` - generated annotated video

## Requirements
- Python 3.8+ recommended
- See `requirements.txt` for Python dependencies

## Setup
1. Create and activate a virtual environment (optional but recommended).
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Run
```bash
python main.py
```

## Output
- `output_traffic.mp4` - annotated video
- `violations.csv` - timestamped violation log

## Configuration
Edit these in `main.py`:
- `VIDEO_PATH` - input video path
- `SPEED_LIMIT` - speed threshold in km/h
- `METER_PER_PIXEL` - scale factor for speed estimation
- `LANE_X` - lane boundary x-coordinates

## Notes
- If `data/traffic.mp4` or `yolov8n.pt` is missing, the script will fail to run.
- Large files like `.pt` and `.mp4` are ignored by `.gitignore` by default.
