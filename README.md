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
```

## Neo4j Setup
Neo4j DB is used for storing graphical data. This project uses Neo4j installed and running in a Docker container with volume mounts with the local file storage.
To install and run Neo4j, you will need the following:
- Install Docker
    - Windows: https://docs.docker.com/desktop/setup/install/windows-install/
    - Linux: https://docs.docker.com/desktop/setup/install/linux/
    - MacOS: https://docs.docker.com/desktop/setup/install/mac-install/
- Download Data Files, Plugins and Import Files for Neo4j from our Google Drive (neo4j-yelp.zip)
- Run following command to start the Docker container running Neo4j 
```bash
# Navigate to yelp-graphrag's top level folder (if not already there)
cd yelp-graphrag

# Pull Image and create container
sudo docker compose up -d

# Then navigate to http://localhost:7474/ on your browser
# Enter "neo4j" as user and "graphrag" as password
# Enter following Cypher Query in the browser shell:
MATCH (n) RETURN n;

# You should be able to see 4 nodes representing all of us as teammates
```

- Run following command to stop the Docker container running Neo4j (IMPORTANT before saving data files into a zip file for export)
```bash
# Navigate to yelp-graphrag's top level folder (if not already there)
cd yelp-graphrag

# Stop and Delete the container
sudo docker compose down
```

Sample Cypher query for testing data sharing
```
CREATE (a:Person {name:'Suryansh'})
CREATE (b:Person {name:'Aires'})
CREATE (c:Person {name:'Karish'})
CREATE (d:Person {name:'Jeffrey'})
CREATE (a)-[:IS_TEAMMATE]->(b)
CREATE (a)-[:IS_TEAMMATE]->(c)
CREATE (a)-[:IS_TEAMMATE]->(d);
```

