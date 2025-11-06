#!/bin/bash
# Stop the container to flush all transactions
docker compose down

# Create dump from the data folder
# Spin up a short-lived auxiliary neo4j container to save the data into the dump file
docker run --rm \
  -u neo4j \
  -v $(pwd)/neo4j-yelp/data:/data \
  -v $(pwd)/neo4j-yelp/import:/import \
  neo4j:2025.10.1 \
  bin/neo4j-admin database dump neo4j --to-path=/import --overwrite-destination=true

echo "✅ Database dump saved to neo4j-yelp/import/neo4j.dump"