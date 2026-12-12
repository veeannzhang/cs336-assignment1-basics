import pickle

with open("artifacts/tinystories_vocab.pkl", "rb") as f:
    tiny_vocab = pickle.load(f)

tiny_words =tiny_vocab.values()
tiny_longest_token = max(tiny_words, key=len)
print(f"Longest token in the vocabulary in TinyStores is: {tiny_longest_token}")
print(f"The length of the longest token in the vocabulary in TinyStories is: {len(tiny_longest_token)}")

with open("artifacts/owt_vocab.pkl", "rb") as f:
    owt_vocab = pickle.load(f)

owt_words = owt_vocab.values()
owt_longest_token = max(owt_words, key=len)
print(f"Longest token in the vocabulary in OpenWebText is: {owt_longest_token}")
print(f"The length of the longest token in the vocabulary in OpenWebText is: {len(owt_longest_token)}")

with open("artifacts/tinystories_merges.pkl", "rb") as f:
    tiny_merges = pickle.load(f)

print(f"The first 10 merges in TinyStores are: {tiny_merges[:10]}")

with open("artifacts/owt_merges.pkl", "rb") as f:
    owt_merges = pickle.load(f)

print(f"The first 10 merges in OpenWebText are: {owt_merges[:10]}")