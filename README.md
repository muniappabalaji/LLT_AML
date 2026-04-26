# Email Spam Classifier

## Project Overview

This project trains and serves an email spam classifier using Python, scikit-learn, TF-IDF features, and Multinomial Naive Bayes. It includes a FastAPI backend, a simple browser UI, Docker support, and deployment notes for AWS EC2.

## Features

- Text preprocessing with lowercase normalization, punctuation removal, and NLTK stopword removal
- Label conversion from `ham` and `spam` to numeric classes
- TF-IDF vectorization
- Multinomial Naive Bayes model training
- Saved model and vectorizer artifacts in `models/`
- JSON prediction API at `/predict`
- Browser UI at `/`
- Dockerfile for containerized deployment
- AWS EC2 deployment instructions

## Project Structure

```text
.
├── app/
│   ├── templates/
│   │   └── index.html
│   ├── __init__.py
│   └── main.py
├── data/
│   └── spam.csv
├── models/
│   ├── model.pkl
│   └── vectorizer.pkl
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── model_training.py
│   └── predict.py
├── .dockerignore
├── Dockerfile
├── README.md
└── requirements.txt
```

## Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset

Place `spam.csv` inside the `data/` directory before training.

Supported column names include:

- `label` and `message`
- `v1` and `v2`
- `category` and `text`

Labels must contain `ham` for non-spam messages and `spam` for spam messages.

## How To Run Locally

Train the model:

```bash
python src/model_training.py
```

Start the FastAPI app:

```bash
uvicorn app.main:app --reload
```

Open the web UI:

```text
http://127.0.0.1:8000
```

Open the API docs:

```text
http://127.0.0.1:8000/docs
```

## API Prediction

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "Congratulations! You won a free prize. Claim now."}'
```

Example response:

```json
{
  "prediction": "Spam",
  "confidence": 0.9821
}
```

## Docker Steps

Build the image:

```bash
docker build -t spam-classifier .
```

Run the container:

```bash
docker run -p 8000:8000 spam-classifier
```

Open the app:

```text
http://127.0.0.1:8000
```

## AWS Deployment Steps

1. Launch an EC2 instance using Ubuntu.
2. In the EC2 security group, allow inbound ports `22` for SSH and `8000` for the FastAPI app.
3. SSH into the instance and install Docker:

```bash
sudo apt update
sudo apt install -y docker.io
sudo systemctl enable docker
sudo systemctl start docker
sudo usermod -aG docker ubuntu
```

4. Log out and SSH back in so the Docker group change applies.
5. Clone the repository:

```bash
git clone <your-repository-url>
cd <your-repository-folder>
```

6. Build and run the container:

```bash
docker build -t spam-classifier .
docker run -d -p 8000:8000 --name spam-classifier-app spam-classifier
```

7. Access the app:

```text
http://<EC2-IP>:8000
```

## Notes

- Run training before starting the app if `models/model.pkl` or `models/vectorizer.pkl` is missing.
- The Docker image copies the saved model artifacts from `models/`, so train locally before building the image when artifacts are not already present.
- The Docker build downloads the NLTK stopwords corpus so predictions do not depend on runtime network access.
