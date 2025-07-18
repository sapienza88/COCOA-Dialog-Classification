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
from summarization import summarize_dialog
#file_path = "./pre_processed_data/pre_processed_train_dialog_sample.csv"  # Replace with your file path
# file_path = "./pre_processed_data/pre_processed_train_dialog.csv"  # Replace with your file path
file_path = "./pre_processed_data/pre_processed_train_dialog_balanced.csv"  # Replace with your file path

# dimensionality reduction
# Create a t-SNE model and transform the data
# perplexity should be lower than k
tsne = TSNE(n_components=2, perplexity=0.01, random_state=42, init='random', learning_rate=200,
            max_iter=1000)
embedding_model = HuggingFaceEmbeddings(
    # model_kwargs=model_kwargs,
    # BAAI/bge-base-en
    # Alibaba-NLP/gte-large-en-v1.5
    # model_name="all-MiniLM-L6-v2")  # Load a pre-trained AI model suitable for similarity search
    # model_name="sentence-transformers/all-mpnet-base-v2")  # Load a pre-trained AI model suitable for similarity search
    # model_name="intfloat/e5-large-v2")  # Load a pre-trained AI model suitable for similarity search
    # model_name="Alibaba-NLP/gte-large-en-v1.5")  # Load a pre-trained AI model suitable for similarity search
    model_name="BAAI/bge-base-en")  # Load a pre-trained AI model suitable for similarity search
# plotting useful values
emotions_all = ["happiness", "sadness", "anger", "surprise", "none", "disgust", "fear"]
colors = ["red", "darkorange", "gold", "turquoise", "darkgreen", "purple", "silver"]
plot_markers = ["*", "p", "2", "v", "+", "d", "s"]
# semantic sentences chunked embeddings
text_splitter = SemanticChunker(HuggingFaceEmbeddings())
# regroup documents with the same ids
faiss_index_path = "faiss_index"  # Replace with your saved filename
embeddings_with_metadata = []
force_reindexing = True # must be used always for the similarity search clustering (must be set to False for the LLM use case if faiss index is created with the right dataset)
if not os.path.exists(faiss_index_path) or force_reindexing:
    dialog_data = pd.read_csv(file_path)  # Load the data file into the program
    text_data = dialog_data["dialog"].tolist()  # Get the list of all docs
    metadata = [{"id": idx, "emotion": row["emotion"]} for idx, row in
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
    vector_store.save_local("faiss_index")

# Load the FAISS index later
vector_store = FAISS.load_local("faiss_index", embedding_model, allow_dangerous_deserialization=True)

faiss_retriever = vector_store.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={'score_threshold': 0.65, "k": 4}
)

print("Searchable database on emotions is ready!")
all_dialogs = []
# dialog_cluster_3_idx = ['X06', 'X10', 'X12', 'X14']
# dialog_cluster_2_idx = ['X03', 'X04', 'X13', 'X15', 'X21', 'X23']
# dialog_cluster_1_idx = ['X01', 'X05', 'X07', 'X08', 'X16', 'X19', 'X20']
for folder in os.listdir("./video_transcriptions/text/"):
    # selectively choose the folders by filtering (continue) by folder name (if folder in ['X02','X06','X17'])
    # if folder not in ['X02','X06']:
    #     continue
    nao_user_dialog_data_text = ''
    # if folder not in dialog_cluster_3_idx:
    #     continue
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
# init dict items for bar plot
emotions_count = {}
# semantic chunking per sentence (not per word)

all_dialogs_cluster_2 = []
summarized_dialogs = [summarize_dialog(dialog) for dialog in all_dialogs]
# plot the queries as one point
x_coord_query_all = []
y_coord_query_all = []
dialogs_emotions_count = []
for nao_user_dialog_data_text in summarized_dialogs:
    emotions_count = {}
    print("next dialog processing...")
    sentence_chunked_text = text_splitter_sentences.split_text(nao_user_dialog_data_text)
    nao_user_dialog_data_text_splitted_docs = text_splitter_sentences.create_documents(sentence_chunked_text)

    # semantic sentences chunked (for query)
    query_docs = text_splitter.split_documents(nao_user_dialog_data_text_splitted_docs)
    semantically_grouped_text_content = [(_doc.page_content, _doc.metadata) for _doc in query_docs[:]]
    text_content_semantically_grouped = list(map(lambda x: x[0], semantically_grouped_text_content))
    query_embeddings = embedding_model.embed_documents(text_content_semantically_grouped)
    #  query_embeddings with metadata so that for each id draw the embedding to cluster
    # query_embeddings_with_metadata = list(
    #     zip(query_embeddings, list(map(lambda x: x[1], semantically_grouped_text_content))))

    results = []
    for text_unit_semantic in text_content_semantically_grouped:
        resulting_docs = faiss_retriever.invoke(
            text_unit_semantic)  # returns the docs similar to the passed text to assign to results var
        results.append(resulting_docs)
    #  get the highest number of one emotion and classify the query having such emotion
    similar_docs_embeddings_total = []

    for list_res_doc in results:
        similar_docs_embeddings_parts = []
        for doc_res in list_res_doc:
            similar_docs_embeddings_parts.append(
                [doc for doc in embeddings_with_metadata if doc[1].get("id") == doc_res.metadata.get("id")][0])
            # update emotion count counter for the bars plot
            emotions_count.update({doc_res.metadata.get("emotion"): 1 if emotions_count.get(
                doc_res.metadata.get("emotion")) is None else emotions_count.get(doc_res.metadata.get("emotion")) + 1})
        similar_docs_embeddings_total.append(similar_docs_embeddings_parts)
    dialogs_emotions_count.append(emotions_count)
    embeddings_query_all = np.zeros(np.array(query_embeddings[0]).shape[0])

#     for idx_part_query, similar_doc_embeddings_total in enumerate(similar_docs_embeddings_total):
#         if len(similar_doc_embeddings_total) == 0:
#             continue
#         print("plotting similar docs... " + str(idx_part_query) + " out of " + str(len(similar_docs_embeddings_total)))
#         # combining query embeddings
#         embeddings_query_all = np.add(np.array(query_embeddings[idx_part_query]), embeddings_query_all)
#         embeddings_doc_cluster = np.array(list(map(lambda x: literal_eval(str(x[0])), similar_doc_embeddings_total)))
#         number_of_points_cluster = embeddings_doc_cluster.shape[0]
#
#         vis_dims = tsne.fit_transform(embeddings_doc_cluster.reshape(-1, 1))
#         # plot
#         x = [x for x, y in vis_dims]
#         y = [y for x, y in vis_dims]
#         emotions = [emotion[1]["emotion"] for emotion in similar_doc_embeddings_total]
#         for i in range(0, number_of_points_cluster):
#             plt.scatter(x[i], y[i], marker=plot_markers[emotions_all.index(emotions[i])],
#                         color=colors[emotions_all.index(emotions[i])],
#                         alpha=0.3 if emotions[i] == 'happiness' else 0.6)
#
#     query_dims = tsne.fit_transform(embeddings_query_all.reshape(-1, 1))
#     # query_dims = tsne.fit_transform(Y.reshape(-1, 1))
#     x_query = [x for x, y in query_dims]
#     y_query = [y for x, y in query_dims]
#     x_coord_query = np.median(np.array(x_query))
#     x_coord_query_all.append(x_coord_query)
#     # x_coord_query = np.percentile(np.array(x_query),50)
#     y_coord_query = np.median(np.array(y_query))
#     y_coord_query_all.append(y_coord_query)
#     # y_coord_query = np.percentile(np.array(y_query),50)
#     #plt.scatter(x_coord_query, y_coord_query, marker='x', color="black", alpha=0.8)
# plt.scatter(np.median(np.array(x_coord_query_all)), np.median(np.array(y_coord_query_all)),s=50, marker='x', color="black", alpha=0.8)
# # add legend with class names
# custom = [Line2D([], [], marker='*', color='red', linestyle='None'),
#           Line2D([], [], marker='p', color='darkorange', linestyle='None'),
#           Line2D([], [], marker='2', color='gold', linestyle='None'),
#           Line2D([], [], marker='v', color='turquoise', linestyle='None'),
#           Line2D([], [], marker='+', color='darkgreen', linestyle='None'),
#           Line2D([], [], marker='d', color='purple', linestyle='None'),
#           Line2D([], [], marker='s', color='silver', linestyle='None'),
#           Line2D([], [], marker='x', color='black', linestyle='None')]
#
# plt.legend(handles=custom, labels=emotions_all + ["query"], bbox_to_anchor=(0.0005, 1), loc='upper left')
# # plot the query point
# plt.title("NAO-User Dialog Transcriptions Vs. Emotions")
# plt.xlabel("tSNE_1")
# plt.ylabel("tSNE_2")
# plt.savefig("figs/cluster_dialog_final.png")
# # re-init plot drawing
# plt.close()
# plt.figure().clear()
# draw the bar plot
# plt.bar(list(emotions_count.keys()), list(np.multiply(
#     np.divide(np.array(list(emotions_count.values())), np.full((1, len(emotions_count)), sum(emotions_count.values()))),
#     100))[0])
# plt.title("NAO-User Dialog Overall Emotions (%)")
# plt.legend()
# plt.xlabel("Emotional Labels")
# plt.ylabel("Total %")
# plt.savefig("figs/bars_dialog_final.png")
# draw the stacked bar for all dialogs
print(dialogs_emotions_count)
df = pd.DataFrame(dialogs_emotions_count).fillna(0)
categories = list(range(1, 23))
# Set the dialog indices as the DataFrame index for plotting
# This is crucial for pandas .plot() to use them as x-axis labels
df.index = categories
df.index.name = 'Dialog Index'
df_sum = df.sum(axis=1)

# Divide each emotion count by the row sum and multiply by 100
# Handle cases where df_sum might be 0 to avoid division by zero
df_percentage = df.div(df_sum, axis=0) * 100
df_percentage = df_percentage.fillna(0) # Fill NaN in case a row sum was zero

# 5. Plot the stacked bar chart using pandas .plot()
# The 'kind' parameter is set to 'bar' and 'stacked' to True
colors_for_emotions = [
    '#FA8072',    # Red
    '#4169E1',    # Blue
    '#228B22',    # Green
    '#FFA500',    # Orange
    '#9932CC',    # Purple
    '#00FFFF',    # Cyan
    '#FFD700'
]

ax = df_percentage.plot(kind='bar', stacked=True, figsize=(14, 8),
                         title='NAO-User Dialog Emotion Proportions Per Dialogue',
                        color=colors_for_emotions)

plt.xlabel('Dialogue Index')
plt.ylabel('Emotion Proportion (%)') # Changed label to reflect percentage
plt.xticks(rotation=0) # Keep x-axis labels horizontal for readability
plt.legend(title='Emotion', bbox_to_anchor=(1.05, 1), loc='upper left') # Place legend outside the plot
plt.grid(axis='y', linestyle='--', alpha=0.7) # Add a grid for readability
plt.tight_layout() # Adjust layout to prevent labels from overlapping
plt.savefig("figs/bars_dialog_final_2.png")
plt.show()

# use as custom LLM instead of chatGPT
# from langchain.llms import Ollama
# from langchain.chains import RetrievalQA
# llm = Ollama(model="llama2")
# qa_huggingface = RetrievalQA.from_llm(llm=llm, retriever=faiss_retriever)
# query = "What are apples?"
# result = qa_huggingface({"query": query})
# print(result["result"])
