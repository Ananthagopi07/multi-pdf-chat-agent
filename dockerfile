# ── Stage 1: Base Python Setup ──────────────────────────────────────────────
FROM python:3.11-slim

# Prevent Python from writing .pyc files and enable unbuffered logging
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set the working directory inside the container
WORKDIR /app

# Install system dependencies needed for compiling certain python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    software-properties-common \
    && rm -rf /var/lib/apt/lists/*

# ── Stage 2: Dependencies & App Installation ─────────────────────────────────
# Copy only requirements first to leverage Docker's caching mechanism
COPY requirements.txt .

# Install dependencies without using cache directory to save image space
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of your app's source code into the container
COPY . .

# ── Stage 3: Execution Settings ─────────────────────────────────────────────
# Streamlit uses port 8501 by default
EXPOSE 8501

# Health check to make sure the container is up and responsive
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health

# Run the app with production configurations
ENTRYPOINT ["streamlit", "run", "chatapp.py", "--server.port=8501", "--server.address=0.0.0.0"]