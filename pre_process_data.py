#@Author: Selim Soufargi
import pandas as pd  # To work with data files
import re
import csv

# turn emotion col into categorical no emotion (0), anger (1), disgust (2), fear (3), happiness (4), sadness (5) and surprise (6).
subs = {"none":0,"anger":1,"disgust":2,"fear":3,"happiness":4,"sadness":5,"surprise":6}
rev_subs  = {v:k for k, v in subs.items()}
def map_emotion_num_category(element_list):
    return rev_subs.get(element_list)


# Note: removed ' ` ' special quote for creating words such as don't or won't before running this code.
# after running this, words such don't and won't still have space after and before their quote (e.g., don ' t) which should be removed
def replacement_regex(match):
    text = match.group(0)
    text = text.replace("\'", "\"")
    # group_1 = match.group(1)[-1]
    # group_2 = match.group(2)[0]
    return text

regex_space_between_numbers_into_comma = r"\s{1}"
regex_space_into_comma = r'\"\s+\"'
regex_single_quotes_into_double_quotes = r"(\W{1}\')[^']*(\'\W{1})*"
regex_remove_contractions_single_quotes=r"\b\s*\'{1}\s*\b"#r"\b\'{1}\b"
# removed ' ` ' special quote for creating words such as don't or won't before running this code.
file_path = "./raw_data/train_dialog_2.tsv"  # Replace with your file path
dialog_data = pd.read_csv(file_path, sep='\t', encoding='latin')

# select relevant columns
dialog_data = dialog_data[["dialog", "emotion"]]

# list elements are considered as the sentences between quotes (change quoted sentences into list elements)
# change commas with commas points
dialog_data["dialog"] = dialog_data.apply(lambda x: x["dialog"].replace(',', ';'), axis=1)

#remove single quotes and replace them with a whitespace
dialog_data["dialog"] = dialog_data.apply(lambda x: re.sub(regex_remove_contractions_single_quotes, ' ',x["dialog"]),axis=1)
dialog_data["dialog"] = dialog_data.apply(
    lambda x: re.sub(regex_single_quotes_into_double_quotes, replacement_regex, x["dialog"]),
    axis=1)

# turn cell value into list-like value (incorporating comma instead of spaces)
dialog_data["dialog"] = dialog_data.apply(lambda x: re.sub(regex_space_into_comma, '","',x["dialog"]),axis=1)


dialog_data["emotion"] = dialog_data.apply(lambda x: re.sub(regex_space_between_numbers_into_comma, ',',x["emotion"]),axis=1)



# evaluate string, evaluate from string (to get a list)
dialog_data = dialog_data.map(lambda x: eval(x))
# explode list of sentences into a list of rows with the associated emotion rating
exploded_dataframe_dialog_data = dialog_data.explode(list(dialog_data.columns))

# discard same sentences having the different emotion rating
exploded_dataframe_dialog_data=exploded_dataframe_dialog_data.drop_duplicates(subset=['dialog'])

exploded_dataframe_dialog_data['emotion'] = exploded_dataframe_dialog_data['emotion'].apply(map_emotion_num_category)
#, '1':'anger', '2':'disgust','3':'fear','4':'happiness','5':'sadness','6':'surprise'})

# write the resulting dataset
exploded_dataframe_dialog_data.to_csv("./pre_processed_data/pre_processed_train_dialog.csv", sep=',', encoding="utf_8",
                                      index=False,
                                      quoting=csv.QUOTE_NONE)

