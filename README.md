# Yelp-GraphRAG

**Short Description:**  
Graph-based Retrieval-Augmented Generation for Yelp Restaurant Reviews.


## Environment Setup

This project uses **Poetry** for dependency management. To install packages with correct versions use ```poetry shell```. The data utilized/produced is stored in our **Hugging Face** organization NLP-yelp in datasets.  


## Data
### Raw
Raw data is sourced from this [Hugging Face Dataset](https://huggingface.co/datasets/NLP-yelp/yelp-full) and should be streamed in to avoid computational issues.

### Processed
Processed data is sourced from this [Hugging Face Dataset](https://huggingface.co/datasets/NLP-yelp/yelp-processed). This data is processed using the ```preprocessing_pipeline.py``` script.

### Embeddings
INCOMPLETE


## Notebooks
Used primarily for code generation or debugging. Have been ordered for train of thought clairity. 

## Scripts
#### ```preprocessing_pipeline.py```
Filters data based on project needs and prepares it for knowledge graph and RAG applications.
- Requires Hugging Face access token ```HF_TOKEN``` to be stored in local environment.
- Saves two **.parquet** files to the ```data/processed``` folder
- This data has since been uploaded to Hugging Face and can be pulled from there

## Quickstart

```bash
# Clone the repo
git clone <repo-url>
cd yelp-graphrag

# Install dependencies with Poetry
poetry install

# Activate the environment
poetry shell
