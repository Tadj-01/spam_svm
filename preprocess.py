import re

def clean(text):
    text = text.lower()
    text = re.sub(r"(http|www\.)\S+", " urltoken ", text)     # links
    text = re.sub(r"[£$€]", " moneytoken ", text)             # money signs
    text = re.sub(r"\d{5,}", " phonetoken ", text)            # long numbers
    return re.sub(r"\d+", " numtoken ", text)                 # other numbers
