# Recipe for the stationwatch app image (optional; see README "Running the app")
FROM python:3.12-slim

# Defaults for the settings; change them at start with docker run -e, no rebuild
ENV PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=7860 \
    MODEL_ROOT=/app/registry \
    MODEL_VERSION=v0002

WORKDIR /app

# Libraries first: they change rarely, so Docker can reuse this slow layer
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Then the code, the given data module (for the feature names) and the models
COPY pyproject.toml .
COPY src src
RUN pip install --no-cache-dir --no-deps .
COPY bike_data.py .
COPY registry registry

# Do not run the app as the administrator inside the container
RUN useradd --create-home app
USER app

EXPOSE 7860
CMD ["python", "-m", "stationwatch.serve"]
