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
docker compose up -d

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
docker compose down
```

## Using Neo4j MCP Server (VSCode)

Using the existing `mcp.json` file located under `.vscode` folder of this repository, you can connect the server to VS Code Chat and test it out.

Here are the steps:
1. Run `docker compose up -d` to start up the docker container with two services. They might take a minute or two to spin up in a healthy state.

2. Go to `mcp.json` and click on start button on top of the configured neo4j server.

3. Pull up the VSCode Chat and select the agent mode. Type the following (or any Neo4j database related) question:
```
Give me all the nodes in the Current Neo4j Database.
```
4. It should give you some (or all) nodes in the DB. Verify it by checking the Neo4j Browser.


## Using Neo4j MCP Server (Claude Desktop)

If you want to use Claude Desktop, follow these steps:

1. Run `docker compose up -d` to start up the docker container with two services. They might take a minute or two to spin up in a healthy state.

2. Simply add the following server configuration in `claude_desktop_config.json`:

```json
{
    "mcpServers": {
        "neo4j-cypher-mcp-local": {
            "url": "http://localhost:8000/api/mcp",
            "type": "http"
        }
    }
}
```

3. Pull up the Claude Desktop and type the following (or any Neo4j database related) question:
```
Give me all the nodes in the Current Neo4j Database.
```
4. It should give you some (or all) nodes in the DB. Verify it by checking the Neo4j Browser.







