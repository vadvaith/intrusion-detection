from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.utils.dates import days_ago
from datetime import timedelta

default_args = {
    'owner': 'mlops',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

with DAG(
    'retrain_ids_model',
    default_args=default_args,
    description='Automated retraining DAG for IDS model',
    schedule_interval=timedelta(days=1),
    start_date=days_ago(1),
    catchup=False,
    tags=['mlops', 'retrain'],
) as dag:

    # In a real environment, we would first run drift detection
    # and conditionally branch to retraining. 
    # For now, we simulate the pipeline steps:
    
    download_data = BashOperator(
        task_id='download_latest_data',
        bash_command='python /opt/airflow/src/download_data.py',
    )
    
    preprocess_and_train = BashOperator(
        task_id='preprocess_and_train',
        bash_command='python /opt/airflow/src/train.py',
    )
    
    # Ideally, monitoring would be run here to compare new vs old
    # before deployment. We keep it simple per instructions.
    
    download_data >> preprocess_and_train
