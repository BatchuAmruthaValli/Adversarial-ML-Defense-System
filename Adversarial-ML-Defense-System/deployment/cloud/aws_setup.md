# AWS Deployment Setup

## Prerequisites
- AWS CLI configured
- ECR repository created
- ECS cluster or Lambda function set up

## Steps
1. Build Docker image: `docker build -t aml-defense .`
2. Tag image: `docker tag aml-defense:latest <account>.dkr.ecr.<region>.amazonaws.com/aml-defense:latest`
3. Push: `docker push <account>.dkr.ecr.<region>.amazonaws.com/aml-defense:latest`
4. Deploy to ECS or Lambda
