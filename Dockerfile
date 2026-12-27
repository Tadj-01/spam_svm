FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Train inside the image, so the models match the installed library versions
RUN MPLBACKEND=Agg python train.py
USER nobody
EXPOSE 8000
CMD gunicorn --no-control-socket --bind 0.0.0.0:${PORT:-8000} app:app
