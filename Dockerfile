{
  "nbformat": 4,
  "nbformat_minor": 5,
  "metadata": {
    "kernelspec": {
      "display_name": "Python 3",
      "language": "python",
      "name": "python3"
    },
    "language_info": {
      "name": "python",
      "version": "3.9.0"
    }
  },
  "cells": [
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "# \ud83d\ude80 MLOps Pipeline \u2013 Streamlit + MLFlow + DVC + AWS\n",
        "End-to-end production ML deployment workflow.\n"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "metadata": {},
      "outputs": [],
      "source": [
        "!pip install streamlit mlflow dvc scikit-learn pandas numpy -q"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "metadata": {},
      "outputs": [],
      "source": [
        "import sys; sys.path.append('..')\n",
        "from src.data_ingestion import ingest_data\n",
        "df = ingest_data()\n",
        "print(df.head())"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "metadata": {},
      "outputs": [],
      "source": [
        "from src.data_preprocessing import preprocess\n",
        "preprocess()"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "metadata": {},
      "outputs": [],
      "source": [
        "from src.model_training import train\n",
        "train()"
      ]
    },
    {
      "cell_type": "code",
      "execution_count": null,
      "metadata": {},
      "outputs": [],
      "source": [
        "from src.model_evaluation import evaluate\n",
        "evaluate()"
      ]
    },
    {
      "cell_type": "markdown",
      "metadata": {},
      "source": [
        "## \ud83d\udcca View in MLFlow\n",
        "```bash\n",
        "mlflow ui  # \u2192 http://localhost:5000\n",
        "```\n\n",
        "## \ud83c\udf10 Run Streamlit App\n",
        "```bash\n",
        "streamlit run app/app.py\n",
        "```\n\n",
        "## \ud83d\ude80 Deploy to AWS\n",
        "```bash\n",
        "bash aws/deploy.sh\n",
        "```"
      ]
    }
  ]
}