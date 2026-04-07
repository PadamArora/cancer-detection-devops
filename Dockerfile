FROM python:3.10

WORKDIR /app

COPY . .

RUN pip install pandas numpy scikit-learn fastapi uvicorn joblib

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "80"]
