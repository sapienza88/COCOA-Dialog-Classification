# @Author: Selim Soufargi
from collections import Counter
import os
# cluster visualization related imports
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.lines import Line2D

from sklearn.manifold import TSNE

import numpy as np
from ast import literal_eval
import faiss
import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from langchain.schema import Document  # To structure docs with extra details
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_experimental.text_splitter import SemanticChunker
from langchain_text_splitters import CharacterTextSplitter

file_path =  "./pre_processed_data/dialog_sum_train.csv"

# dimensionality reduction
# Create a t-SNE model and transform the data
# perplexity should be lower than k

embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en")  # Load a pre-trained AI model suitable for similarity search
# plotting useful values

# semantic sentences chunked embeddings
text_splitter = SemanticChunker(HuggingFaceEmbeddings())
# regroup documents with the same ids
faiss_index_path = "faiss_topic_index"  # Replace with your saved filename
embeddings_with_metadata = []
force_reindexing = True # must be used always for the similarity search clustering (must be set to False for the LLM use case if faiss index is created with the right dataset)
if not os.path.exists(faiss_index_path) or force_reindexing:
    #dialog_data = pd.read_csv(file_path)  # Load the data file into the program
    dialog_data = pd.read_json(path_or_buf=file_path, lines=True)[["dialogue", "topic"]]
    text_data = dialog_data["dialogue"].tolist()  # Get the list of all docs
    metadata = [{"id": idx, "topic": row["topic"]} for idx, row in
                dialog_data.iterrows()]  # Add details like sentiment

    # create_documents
    docs = text_splitter.create_documents(text_data, metadata)
    new_not_duplicate_docs = []
    element_ids = Counter([doc.metadata.get("id") for doc in docs])
    duplicates_doc_ids = [item for item, count in element_ids.items() if count > 1]
    for doc_id in duplicates_doc_ids:
        # create a document with text content as the concat of the text of these ids
        old_docs = [doc for doc in docs if doc.metadata.get("id") == doc_id]
        new_doc = Document(
            page_content=' '.join([doc.page_content for doc in old_docs]),
            metadata=old_docs[0].metadata  # get first old docs metadata as ref
        )
        new_not_duplicate_docs.append(new_doc)
    # remove the duplicate ids docs
    docs = [doc for doc in docs if doc.metadata.get("id") not in duplicates_doc_ids]
    docs = docs + new_not_duplicate_docs

    # semantically split the sentences (required)
    docs = text_splitter.split_documents(docs)
    # remove docs where page_content is of few chars
    docs = [doc for doc in docs if len(doc.page_content) > 30]


    # assign whenever two documents have same ids
    # reassign another ids to documents
    def reassign_doc_ids(doc):
        doc.metadata.update(id=str(uuid4()))
        return doc


    from uuid import uuid4

    element_ids = Counter([doc.metadata.get("id") for doc in docs])
    duplicates_doc_ids = [item for item, count in element_ids.items() if count > 1]
    for doc_id in duplicates_doc_ids:
        duplicate_ids_docs = list(
            map(lambda x: reassign_doc_ids(x), [doc for doc in docs if doc.metadata.get("id") == doc_id]))

    # update the docs list
    # remove the duplicate ids docs
    docs = [doc for doc in docs if doc.metadata.get("id") not in duplicates_doc_ids]
    docs = docs + duplicate_ids_docs

    semantically_grouped_text_content = [(_doc.page_content, _doc.metadata) for _doc in docs[:]]

    # get the text (first element of thuple in semantically_grouped_text_content) and send it as the param below
    embeddings = embedding_model.embed_documents(
        # Generate AI summaries (embeddings) for each review
        list(map(lambda x: x[0], semantically_grouped_text_content))
    )
    # zip (to create a tuple) of embeddings and their label
    embeddings_with_metadata = list(zip(embeddings, list(map(lambda x: x[1], semantically_grouped_text_content))))
    # Convert the embeddings list to a NumPy array
    embeddings_array = np.array(embeddings)  # Convert embeddings to a NumPy array

    # reshape into 2D for the similarity search function
    # Get the size (number of dimensions) of each AI summary
    dimension = embeddings_array.shape[1]

    # Create a FAISS index to store these summaries, using Euclidean distance
    search_index = faiss.IndexFlatL2(dimension)
    # search_index = faiss.IndexFlatIP(dimension)

    search_index.add(embeddings_array)

    # embeddings should align with docstore (documents should be the embeddings and their metadata label) and index_to_docstore_id (docs should be documents)
    documents = [
        Document(page_content=doc.page_content, metadata=doc.metadata) for _, doc in enumerate(docs)
    ]  # Create documents combining docs and their details
    docstore = InMemoryDocstore({str(i): doc for i, doc in enumerate(documents)})  # Store documents temporarily
    index_to_docstore_id = {i: str(i) for i in
                            range(len(documents))}  # docs should be documents # Keep track of each review's ID

    vector_store = FAISS(
        embedding_function=embedding_model,
        index=search_index,
        docstore=docstore,
        index_to_docstore_id=index_to_docstore_id,
    )
    # Save the FAISS index locally
    vector_store.save_local("faiss_topic_index")

# Load the FAISS index later
vector_store = FAISS.load_local("faiss_topic_index", embedding_model, allow_dangerous_deserialization=True)

faiss_retriever = vector_store.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={'score_threshold': 0.65, "k": 4}
)

print("Searchable database on topics is ready!")
