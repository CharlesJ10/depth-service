FROM python:3.13-alpine

WORKDIR /app

# Install system dependencies
RUN apk add --no-cache build-base

# Copy files
COPY . .

# Install Python dependencies
RUN pip install --upgrade pip && pip install -r requirements.txt

# Clean up build tools (optional)
RUN apk del build-base

# Create non-root user and switch
RUN adduser -D -u 1000 depthuser
USER depthuser

# Set environment variables
ENV PORT=8080
ENV PYTHONUNBUFFERED=1

# Run the app with Gunicorn
CMD exec gunicorn --bind :$PORT --workers 1 --threads 8 --timeout 0 main:app
