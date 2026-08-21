# 📰 News Sentiment Analysis: DistilBERT vs VADER

A lightweight serverless application that compares rule-based VADER sentiment with a fine-tuned DistilBERT model on live news headlines.

## Results

- DistilBERT accuracy: **0.8083**
- DistilBERT macro-F1: **0.8087**
- Test set: **360 balanced headlines** (120 negative, 120 neutral, 120 positive)
- VADER and DistilBERT both receive the same headline text for comparison.

## Architecture

```text
Static frontend (index.html)
        |
        v
Amazon API Gateway HTTP API
        |
        v
AWS Lambda (Python)
   |               |
   |               +--> Hugging Face Inference Providers
   |                    amohan78/distilbert_sentiment_model
   |
   +--> TheNewsAPI
        |
        +--> VADER runs inside Lambda
```

The repository is now **AWS-account portable**. No AWS account ID, Lambda ARN, or API Gateway URL is committed into the backend code. The frontend reads its deployed endpoint from `config.js`.

## AWS deployment

### 1. Prerequisites

Install and configure:

- AWS CLI
- AWS SAM CLI
- Python 3.13-compatible local tooling
- An AWS profile authenticated to the account where you want the Lambda deployed

You also need:

- a TheNewsAPI token
- a Hugging Face access token with permission to call hosted inference

### 2. Verify the AWS account before deploying

This is the most important migration check. Replace `my-profile` with the AWS CLI profile you intend to use:

```bash
aws sts get-caller-identity --profile my-profile
```

Confirm the returned `Account` is **your AWS account**. SAM deploys to the account represented by the credentials/profile you supply; this project does not hardcode an account ID.

### 3. Build the Lambda package

```bash
sam build
```

SAM installs the runtime dependencies from `requirements.txt` into the deployment artifact.

### 4. Deploy into your account

```bash
sam deploy --guided --profile my-profile
```

Recommended guided values:

```text
Stack Name: distilbert-vs-vader
AWS Region: us-east-1
Parameter NewsApiToken: <your TheNewsAPI token>
Parameter HuggingFaceToken: <your Hugging Face token>
Parameter HuggingFaceModelId: amohan78/distilbert_sentiment_model
Confirm changes before deploy: Y
Allow SAM CLI IAM role creation: Y
Disable rollback: N
Save arguments to configuration file: N
```

`NewsApiToken` and `HuggingFaceToken` are CloudFormation `NoEcho` parameters and are passed to Lambda as environment variables. Do not commit your tokens or a local SAM configuration containing secrets.

### 5. Get the endpoint created in your account

At the end of deployment SAM prints an output named `ApiUrl` similar to:

```text
https://abc123.execute-api.us-east-1.amazonaws.com/sentiment
```

You can also retrieve it with:

```bash
aws cloudformation describe-stacks \
  --stack-name distilbert-vs-vader \
  --profile my-profile \
  --query "Stacks[0].Outputs[?OutputKey=='ApiUrl'].OutputValue" \
  --output text
```

### 6. Point the frontend at your new API

Open `config.js` and set:

```javascript
window.APP_CONFIG = {
  API_URL: "https://YOUR_API_ID.execute-api.us-east-1.amazonaws.com/sentiment"
};
```

Once this is changed, `index.html` will call the API Gateway/Lambda in **your account**, not the previous account.

### 7. Test the deployed Lambda

Browser or curl:

```bash
curl "https://YOUR_API_ID.execute-api.us-east-1.amazonaws.com/sentiment"
```

Force a fresh news fetch instead of the Lambda `/tmp` cache:

```bash
curl "https://YOUR_API_ID.execute-api.us-east-1.amazonaws.com/sentiment?flush=1"
```

Search mode:

```bash
curl "https://YOUR_API_ID.execute-api.us-east-1.amazonaws.com/sentiment?search=artificial%20intelligence"
```

## Lambda configuration

Runtime configuration comes from environment variables:

| Variable | Required | Default | Purpose |
|---|---:|---|---|
| `NEWS_API_TOKEN` | Yes | — | TheNewsAPI credential |
| `HF_TOKEN` | Yes for DistilBERT | — | Hugging Face inference credential |
| `HF_MODEL_ID` | No | `amohan78/distilbert_sentiment_model` | Fine-tuned model ID |

If Hugging Face inference fails, the Lambda still returns a VADER-derived fallback so the UI remains usable. Fallback predictions are explicitly marked with:

```json
{
  "fallback": "vader"
}
```

This prevents a fallback result from being mistaken for an actual DistilBERT prediction.

## Backend flow

1. Fetch headlines from TheNewsAPI.
2. Cache news results in Lambda `/tmp` using AM/PM UTC buckets.
3. Run VADER sentiment locally in Lambda.
4. Call Hugging Face Inference Providers for the fine-tuned DistilBERT model.
5. Normalize DistilBERT probabilities into `NEGATIVE`, `NEUTRAL`, or `POSITIVE` plus a comparison-friendly compound score.
6. Return both model outputs through API Gateway.

Example response:

```json
{
  "articles": [
    {
      "title": "Example headline",
      "source": "domain.com",
      "url": "https://example.com/article",
      "publishedAt": "2025-09-24T12:05:00Z",
      "vader": {
        "compound": -0.681
      },
      "distilbert": {
        "label": "NEGATIVE",
        "score": 0.671,
        "compound": -0.44
      }
    }
  ]
}
```

## Model training

- Base model: `distilbert-base-uncased`
- Task: three-class sequence classification
- Labels: `NEGATIVE`, `NEUTRAL`, `POSITIVE`
- Learning rate: `2e-5`
- Epochs: `3`
- Train batch size: `16`
- Evaluation batch size: `32`
- Weight decay: `0.01`
- Maximum sequence length: `256`
- Seed: `42`

The training script is `train_distilbert.py`; stored evaluation results are in `test_metrics.json`.

## Repository files

```text
index.html              Static UI
config.js               Frontend API endpoint configuration
lambda_function.py      AWS Lambda handler
requirements.txt        Lambda Python dependencies
template.yaml            AWS SAM infrastructure definition
train_distilbert.py     DistilBERT training script
test_metrics.json       Held-out evaluation metrics
```

## Migration notes

The previous version embedded an API Gateway URL directly in `index.html`, which tied the frontend to a Lambda/API deployed in another AWS account. This version removes that coupling and deploys the complete Lambda + HTTP API stack using the AWS credentials/profile you explicitly select.
