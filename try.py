import pandas as pd

# load file (tab-separated)
df = pd.read_csv("SMSSpamCollection", sep="\t", header=None)

# rename columns
df.columns = ["label", "message"]

# save as CSV
df.to_csv("sms_spam.csv", index=False)

print("Done")