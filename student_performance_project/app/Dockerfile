# Dockerfile for Student Performance Prediction App
# Build context should be the project root (student_performance_project/)
#   docker build -t student-performance-app -f app/Dockerfile .
FROM python:3.10-slim

# Set working directory
WORKDIR /project

# Copy requirements and install dependencies
COPY app/requirements.txt /project/app/requirements.txt
RUN pip install --no-cache-dir -r /project/app/requirements.txt

# Copy full project structure
COPY data/ /project/data/
COPY model/ /project/model/
COPY app/train.py /project/app/train.py
COPY app/app.py /project/app/app.py

# Expose ports: 7860 for Gradio, 8000 for Prometheus metrics
EXPOSE 7860
EXPOSE 8000

# Run the Gradio app
CMD ["python", "app/app.py"]
