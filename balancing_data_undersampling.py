#@Author: Selim Soufargi
from sklearn.utils import resample
import pandas as pd
import csv
file_path = "./pre_processed_data/pre_processed_train_dialog.csv"
dialog_data = pd.read_csv(file_path)

majority_class = dialog_data["emotion"].value_counts().idxmax()
#try to consider the average class (not the min) emotion freqs:
median_class_index = list(dialog_data["emotion"].value_counts()).index(int(dialog_data["emotion"].value_counts().median())) 
minority_class = dialog_data["emotion"].value_counts().keys()[median_class_index]
# none         14965
# happiness     3617
# surprise       498
# anger          227
# sadness        209
# disgust        148
# fear            45
majority_indices = dialog_data[dialog_data["emotion"] == majority_class].index
undersampled_indices = resample(majority_indices, n_samples=len(dialog_data[dialog_data["emotion"] == minority_class]), random_state=42)
undersampled_dialog_data = dialog_data.loc[undersampled_indices]
# remove from dialog_data the rows of the dominant max class and add the rows from the undersampled_dialog_data dataframe
dialog_data_removed_dominant_class_rows = dialog_data.drop(majority_indices)
#concat by rows dialog_data and undersampled_dialog_data
dialog_data_removed_dominant_class_rows
dialog_data_balanced = pd.concat([dialog_data_removed_dominant_class_rows, undersampled_dialog_data])
print(dialog_data_balanced)
# write the resulting dataset
dialog_data_balanced.to_csv("./pre_processed_data/pre_processed_train_dialog_balanced.csv", sep=',', encoding="utf_8",
                                      index=False,
                                      quoting=csv.QUOTE_NONE)
