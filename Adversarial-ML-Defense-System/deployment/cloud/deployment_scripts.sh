#!/bin/bash
# Deployment script for AML Defense System
echo "Building Docker image..."
docker build -t aml-defense .
echo "Running tests..."
python -m pytest tests/
echo "Deploying..."
docker-compose up -d
echo "Deployment complete!"
