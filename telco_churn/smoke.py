import mlflow

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("telco-churn-tp03")
with mlflow.start_run(run_name="smoke-test") as run:
    mlflow.log_param("test", 1)
    print("Run ID:", run.info.run_id)