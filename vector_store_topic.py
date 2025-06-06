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

file_path = "./pre_processed_data/dialog_sum_train.csv"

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
force_reindexing = False  # must be used always for the similarity search clustering (must be set to False for the LLM use case if faiss index is created with the right dataset)
if not os.path.exists(faiss_index_path) or force_reindexing:
    # dialog_data = pd.read_csv(file_path)  # Load the data file into the program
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
    search_kwargs={'score_threshold': 0.75, "k": 10}
)

print("Searchable database on topics is ready!")
# for every dialog text file retrieve the similar text from the index, count the distinct topics associated with these docs and plot per dialog (each x-axis label is id of dialg 1-20)
# we will plot the most distinct and similarity search close topics to the dialog text of the user text (we count those as the count of the topics of the user)
# the count (on y-axis) is the similar topics (from the index) to the dialog text (from the user)
based_dir_path = "C:\\Users\\SelimSoufargi\\Desktop\\wav_files_selected\\"
# group text files by dialog (should obtain around 22 dialogs?)
text_grouped_by_dialog = []
dir_path = "transcriptions_segmented_files"
source_dir_path = based_dir_path + dir_path
import os
import shutil

all_files = [text_file for text_file in os.listdir(source_dir_path)]
# for text_file in all_files:
#     prefix = text_file.split("_")[0]
#     target_folder_name = source_dir_path +"\\"+ prefix
#     if not os.path.exists(target_folder_name):
#         os.makedirs(target_folder_name)
#         shutil.copyfile(source_dir_path +"\\"+ text_file, target_folder_name +"\\"+ text_file)
#     for other_text_file in all_files:
#         if other_text_file.split("_")[0] == prefix and other_text_file!=text_file:
#             shutil.copyfile(source_dir_path +"\\"+ other_text_file, target_folder_name +"\\"+ other_text_file)


all_dialog_texts = []
for dialog_folder in os.listdir(source_dir_path):
    abs_path_dialog_folder = os.path.abspath(source_dir_path + "\\" + dialog_folder)
    if os.path.isdir(abs_path_dialog_folder):
        text_dialog_content = ""
        for dialog_file in os.listdir(abs_path_dialog_folder):
            abs_path_dialog_file = os.path.abspath(source_dir_path + "\\" + dialog_folder) + "\\"
            file_object = open(abs_path_dialog_file + dialog_file, 'r')
            content = file_object.read()
            text_dialog_content += str(content)
            file_object.close()
        all_dialog_texts.append(text_dialog_content)

results = []
for joined_dialog_text in all_dialog_texts:
    resulting_docs = faiss_retriever.invoke(
        joined_dialog_text)  # returns the docs similar to the passed text to assign to results var
    results.append(resulting_docs)

distinct_topics_all_dialogs = []
for dialog_similar_docs in results:
    topics_per_dialog = set()
    for dialog_similar_doc in dialog_similar_docs:
        topics_per_dialog.add(dialog_similar_doc.metadata["topic"])
    distinct_topics_all_dialogs.append(topics_per_dialog)

print(distinct_topics_all_dialogs)

# lollipop chart (highlighting the count)


import matplotlib.pyplot as plt
import numpy as np

numbers = [len(distinct_topics) for distinct_topics in distinct_topics_all_dialogs]
labels = [f'{i + 1}' for i in range(22)]

y_coordinates = list(range(len(labels)))

plt.figure(figsize=(10, 8))

plt.hlines(y=y_coordinates, xmin=0, xmax=numbers, colors='blue', linestyles='-', alpha=0.7, lw=1)

plt.plot(numbers, y_coordinates, "o", color='blue', markersize=8)

plt.yticks(y_coordinates, labels)

plt.xlabel("Count")
plt.ylabel("Dialogues")
plt.title("Count of Human Initiated Distinct Topics")


plt.xlim(0, max(numbers) * 1.1)


plt.ylim(-0.5, len(labels) - 0.5)

plt.grid(axis='x', linestyle='--', alpha=0.7)

plt.show()
