FROM python:3.10
WORKDIR /app
COPY . /app
RUN pip install mlflow scikit-learn pandas
EXPOSE 5000
CMD ["mlflow", "models", "serve", "-m", "./model", "-p", "5000"]
