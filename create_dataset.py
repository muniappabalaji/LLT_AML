import pandas as pd

data = [
    ["ham", "Hey, how are you doing today?"],
    ["spam", "Congratulations! You won a free iPhone. Click now!"],
    ["ham", "Let's meet at 6 pm"],
    ["spam", "Win cash prize now!!! Limited offer"],
    ["ham", "Can you send me the report?"],
    ["spam", "Exclusive deal just for you, buy now"],
    ["ham", "Call me when you are free"],
    ["spam", "You have been selected for a lottery prize"],
    ["ham", "Lunch tomorrow?"],
    ["spam", "Get free entry in contest, click link"],
    ["ham", "Please review the document"],
    ["spam", "Urgent! Your account is compromised, verify now"],
    ["ham", "Happy birthday! Have a great day"],
    ["spam", "Earn money from home easily"],
    ["ham", "See you at the meeting"],
    ["spam", "Free coupons available, claim now"],
]

df = pd.DataFrame(data, columns=["v1", "v2"])
df.to_csv("data/spam.csv", index=False, encoding="latin-1")

print("Dataset created at data/spam.csv")