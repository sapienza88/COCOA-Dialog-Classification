# @Author: Selim Soufargi
from collections import Counter
import os
# cluster visualization related imports
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.lines import Line2D

# dimensionality reduction related imports
from sklearn.manifold import TSNE

import numpy as np
from ast import literal_eval
# vector store related import
import faiss
# Import necessary libraries
import pandas as pd  # To work with data files
# from transformers import pipeline  # To use AI models for understanding text
# from langchain.vectorstores import FAISS  # To create a searchable database #could be chromaDB or other
from langchain_community.vectorstores import FAISS  # To create a searchable database #could be chromaDB or other
# from langchain.embeddings.huggingface import HuggingFaceEmbeddings  # To generate review summaries could be langchain Embedding or other
from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_ollama import OllamaEmbeddings


from langchain.schema import Document  # To structure docs with extra details
# from langchain.docstore.in_memory import InMemoryDocstore  # To store docs temporarily
from langchain_community.docstore.in_memory import InMemoryDocstore
# from langchain.chains import RetrievalQA  # not used in this version
# from langchain_huggingface import HuggingFacePipeline  # llm text generation instead of openAI's (which is not free)
from langchain_experimental.text_splitter import SemanticChunker
from langchain_text_splitters import CharacterTextSplitter

# pre-process the data to have two columns emotion (categoritcal as joy or happy) and dialog containing one sentence in a row
# Step 1: Load emotion vs dialog content from a file
#file_path = "./pre_processed_data/pre_processed_train_dialog_sample.csv"  # Replace with your file path
# file_path = "./pre_processed_data/pre_processed_train_dialog.csv"  # Replace with your file path
file_path = "./pre_processed_data/pre_processed_train_dialog_balanced.csv"  # Replace with your file path
dialog_data = pd.read_csv(file_path)  # Load the data file into the program
text_data = dialog_data["dialog"].tolist()  # Get the list of all docs
metadata = [{"id": idx, "emotion": row["emotion"]} for idx, row in dialog_data.iterrows()]  # Add details like sentiment

# semantic sentences chunked embeddings
text_splitter = SemanticChunker(HuggingFaceEmbeddings())
# create_documents
docs = text_splitter.create_documents(text_data, metadata)
# dimensionality reduction
# Create a t-SNE model and transform the data
# perplexity should be lower than k
tsne = TSNE(n_components=2, perplexity=15, random_state=42, init='random', learning_rate=200)

# plotting useful values
emotions_all = ["happiness", "sadness", "anger", "surprise", "none", "disgust", "fear"]
colors = ["red", "darkorange", "gold", "turquoise", "darkgreen", "purple", "silver"]
plot_markers = ["*", "p", "2", "v", "+", "d", "s"]
# regroup documents with the same ids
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

# semantically split the sentences (required )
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

# Step 2: Summarize docs using AI
# model_kwargs = {"trust_remote_code": True}
embedding_model = HuggingFaceEmbeddings(
    # model_kwargs=model_kwargs,
    # BAAI/bge-base-en
    # Alibaba-NLP/gte-large-en-v1.5
     #model_name="all-MiniLM-L6-v2")  # Load a pre-trained AI model suitable for similarity search
    # model_name="sentence-transformers/all-mpnet-base-v2")  # Load a pre-trained AI model suitable for similarity search
    #model_name="intfloat/e5-large-v2")  # Load a pre-trained AI model suitable for similarity search
    # model_name="Alibaba-NLP/gte-large-en-v1.5")  # Load a pre-trained AI model suitable for similarity search
    model_name="BAAI/bge-base-en")  # Load a pre-trained AI model suitable for similarity search
# embedding_model = HuggingFaceEmbeddings( model_name="sentence-transformers/all-mpnet-base-v2")  # Load a pre-trained AI model

# Generate AI summaries (embeddings) for each review
# get the text (first element of thuple in semantically_grouped_text_content) and send it as the param below
embeddings = embedding_model.embed_documents(
    # Generate AI summaries (embeddings) for each review
    list(map(lambda x: x[0], semantically_grouped_text_content))
)
# zip (to create a tuple) of embeddings and their label
embeddings_with_metadata = list(zip(embeddings, list(map(lambda x: x[1], semantically_grouped_text_content))))
# Step 3: Set up a searchable database
import faiss  # A tool to search for similar items
import numpy as np  # To handle numerical data and arrays

# Convert the embeddings list to a NumPy array
embeddings_array = np.array(embeddings)  # Convert embeddings to a NumPy array

# reshape into 2D for the similarity search function
# Get the size (number of dimensions) of each AI summary
dimension = embeddings_array.shape[1]

# Create a FAISS index to store these summaries, using Euclidean distance
search_index = faiss.IndexFlatL2(dimension)
# search_index = faiss.IndexFlatIP(dimension)

# Add the AI summaries (embeddings) into the index for similarity searches
search_index.add(embeddings_array)

# Step 4: Connect docs and their details
# embeddings should align with docstore (documents should be the embeddings and their metadata label) and index_to_docstore_id (docs should be documents)
documents = [
    Document(page_content=doc.page_content, metadata=doc.metadata) for _, doc in enumerate(docs)
]  # Create documents combining docs and their details
docstore = InMemoryDocstore({str(i): doc for i, doc in enumerate(documents)})  # Store documents temporarily
index_to_docstore_id = {i: str(i) for i in
                        range(len(documents))}  # docs should be documents # Keep track of each review's ID

# Step 5: Combine everything into a simple tool
vector_store = FAISS(
    embedding_function=embedding_model,  # Use the AI model to summarize new queries
    index=search_index,  # Use the database to find similar docs
    docstore=docstore,  # Include the original docs and their details
    index_to_docstore_id=index_to_docstore_id,  # Match docs to their IDs
)
faiss_retriever = vector_store.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={'score_threshold': 0.75, "k": 20}
)

print("Searchable database is ready!")

# Step 1: read dialog text as a query

all_dialogs = []
for folder in os.listdir("./video_transcriptions/text/"):
    nao_user_dialog_data_text = ''
    for dialog_file in os.listdir("./video_transcriptions/text/" + folder):
        dialog = pd.read_fwf("./video_transcriptions/text/" + folder + "/" + dialog_file, header=None)
        nao_user_dialog_data_text += ' '.join(list(map(str, dialog.iloc[0,].tolist())))
    all_dialogs.append(nao_user_dialog_data_text)

text_splitter_sentences = CharacterTextSplitter(
    separator=" ",
    chunk_size=50,
    chunk_overlap=0,
    length_function=len,
    is_separator_regex=False,
)
# semantic chunking per sentence (not per word)
for nao_user_dialog_data_text in all_dialogs:
    print("next dialog processing...")
    sentence_chunked_text = text_splitter_sentences.split_text(nao_user_dialog_data_text)
    nao_user_dialog_data_text_splitted_docs = text_splitter_sentences.create_documents(sentence_chunked_text)

    # semantic sentences chunked (for query)
    query_docs = text_splitter.split_documents(nao_user_dialog_data_text_splitted_docs)
    semantically_grouped_text_content = [(_doc.page_content, _doc.metadata) for _doc in query_docs[:]]
    text_content_semantically_grouped = list(map(lambda x: x[0], semantically_grouped_text_content))
    # semantically_grouped_text_content = [(_doc.page_content, _doc.metadata) for _doc in resulting_docs[:]]
    query_embeddings = embedding_model.embed_documents(text_content_semantically_grouped)
    #  query_embeddings with metadata so that for each id draw the embedding to cluster
    query_embeddings_with_metadata = list(
        zip(query_embeddings, list(map(lambda x: x[1], semantically_grouped_text_content))))

    results = []
    for text_unit_semantic in text_content_semantically_grouped:
        resulting_docs = faiss_retriever.invoke(
            text_unit_semantic)  # returns the docs similar to the passed text to assign to results var
        results.append(resulting_docs)
    #print(resulting_docs)
    #results = []
    #for query_embedding in query_embeddings:
        # add {"score_threshold":0.01}
     #   results.append(vector_store.similarity_search_with_score_by_vector(query_embedding, 15,
       #                                                                    score_threshold=95))  # , similarity_score_threshold=1.2))
        # results.append(vector_store.similarity_search_with_relevance_scores(query_embedding,5, score_threshold=0.9))

    #  get the highest number of one emotion and classify the query having such emotion
    similiar_docs_embeddings_total = []

    for list_res_doc in results:
        similiar_docs_embeddings_parts = []
        for doc_res in list_res_doc:
            # print(f"* {doc_res[0].page_content} [{doc_res[0].metadata}] {doc_res[1]}")
            similiar_docs_embeddings_parts.append(
               # [doc for doc in embeddings_with_metadata if doc[1].get("id") == doc_res[0].metadata.get("id")][0])
                [doc for doc in embeddings_with_metadata if doc[1].get("id") == doc_res.metadata.get("id")][0])
        similiar_docs_embeddings_total.append(similiar_docs_embeddings_parts)

    xs_query = []
    ys_query = []
    embeddings_query_all = np.zeros(np.array(query_embeddings[0]).shape[0])
    for idx_part_query, similiar_doc_embeddings_total in enumerate(similiar_docs_embeddings_total):
        if len(similiar_doc_embeddings_total)==0:
            continue
        print("plotting similar docs... " + str(idx_part_query) + " out of " + str(len(similiar_docs_embeddings_total)))
        #embeddings_query_unit_interaction = np.array(query_embeddings[idx_part_query])
        #combining query embeddings
        embeddings_query_all = np.add(np.array(query_embeddings[idx_part_query]),embeddings_query_all)
        embeddings_doc_cluster = np.array(list(map(lambda x: literal_eval(str(x[0])), similiar_doc_embeddings_total)))
        number_of_points_cluster = embeddings_doc_cluster.shape[0]
        # vis_dims corresponds to 5 similar points (2D) to one unit of dialog interaction
        # this loop will therefore plot 5 * 22 points similar docs to the interaction query
        vis_dims = tsne.fit_transform(embeddings_doc_cluster.reshape(-1, 1))#embeddings_doc_cluster
        #query_dims = tsne.fit_transform(embeddings_query_unit_interaction.reshape(-1, 1))
        # plot
        x = [x for x, y in vis_dims]
        y = [y for x, y in vis_dims]
        # TODO try plot merged two FAISS vectorstores instead of plotting mean of points
        # x_query = [x for x, y in query_dims]
        # xs_query.append(x_query)
        # y_query = [y for x, y in query_dims]
        # ys_query.append(y_query)
        emotions = [emotion[1]["emotion"] for emotion in similiar_doc_embeddings_total]
        for i in range(0, number_of_points_cluster):
            plt.scatter(x[i], y[i], marker=plot_markers[emotions_all.index(emotions[i])],
                        color=colors[emotions_all.index(emotions[i])], alpha=0.3)
    #combine  query embeddings and reduce dim and plot
    query_dims = tsne.fit_transform(embeddings_query_all.reshape(-1, 1))
    x_query = [x for x, y in query_dims]
    y_query = [y for x, y in query_dims]
    x_coord_query = np.mean(np.array(np.mean(np.array(x_query))))
    y_coord_query = np.mean(np.array(np.mean(np.array(y_query))))
    plt.scatter(x_coord_query, y_coord_query, marker='x', color="black", alpha=0.3)
# add legend with class names
custom = [Line2D([], [], marker='*', color='red', linestyle='None'),
          Line2D([], [], marker='p', color='darkorange', linestyle='None'),
          Line2D([], [], marker='2', color='gold', linestyle='None'),
          Line2D([], [], marker='v', color='turquoise', linestyle='None'),
          Line2D([], [], marker='+', color='darkgreen', linestyle='None'),
          Line2D([], [], marker='d', color='purple', linestyle='None'),
          Line2D([], [], marker='s', color='silver', linestyle='None'),
          Line2D([], [], marker='x', color='black', linestyle='None')]

plt.legend(handles=custom, labels=emotions_all + ["query"], bbox_to_anchor=(1, 1), loc='upper right')
# plot the query point
plt.title("NAO-User Dialog Transcriptions Vs. Emotions")
plt.show()
